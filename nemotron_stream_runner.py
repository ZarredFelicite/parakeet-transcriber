#!/usr/bin/env python3
"""JSONL worker for NVIDIA Nemotron 3.5 ASR true streaming inference.

The worker keeps the Hugging Face Transformers model loaded and accepts one
16 kHz mono PCM16 session at a time on stdin. Protocol events are JSON objects,
one per line; diagnostics go to stderr.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import json
import queue
import socket
import sys
import threading
import time
from typing import Any, Iterator, TextIO

import numpy as np

from nemotron_batch_api import (
    BatchService,
    InferenceBusyError,
    ParakeetProxyBatchService,
    create_app,
)

DEFAULT_MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
DEFAULT_MODEL_REVISION = "f3d333391852ba876df169dcc9ba902d25b6ab0b"
_END = object()


class EventWriter:
    def __init__(self, stream: TextIO = sys.stdout) -> None:
        self._lock = threading.Lock()
        self._stream = stream

    def emit(self, payload: dict[str, Any]) -> None:
        with self._lock:
            print(
                json.dumps(payload, ensure_ascii=False),
                file=self._stream,
                flush=True,
            )


class StreamingAudioSource:
    """Bounded blocking PCM source exposing absolute slices to the processor."""

    def __init__(self, queue_capacity: int = 128) -> None:
        # A bounded queue applies TCP backpressure if inference falls behind.
        self._chunks: queue.Queue[np.ndarray | object] = queue.Queue(
            maxsize=queue_capacity
        )
        self._audio = np.empty(0, dtype=np.float32)
        self._audio_start = 0
        self._received_samples = 0
        self._ended = False
        self._cancelled = threading.Event()

    def add_pcm16(self, pcm: bytes) -> None:
        if len(pcm) % 2:
            raise ValueError("PCM16 audio payload has an odd byte count")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        self._chunks.put(samples)

    def end(self) -> None:
        self._chunks.put(_END)

    def cancel(self) -> None:
        self._cancelled.set()
        self.end()

    def _receive(self) -> None:
        item = self._chunks.get()
        if item is _END:
            self._ended = True
            return
        self._audio = np.concatenate((self._audio, item))
        self._received_samples += int(item.size)

    def _discard_before(self, absolute_index: int) -> None:
        discard_count = min(
            max(0, absolute_index - self._audio_start), self._audio.size
        )
        if discard_count:
            self._audio = self._audio[discard_count:].copy()
            self._audio_start += int(discard_count)

    def slice(self, start: int, end: int, *, pad_final: bool) -> np.ndarray | None:
        """Return an absolute window, padding unavailable edge context with zero."""
        if end <= start:
            raise ValueError(f"Invalid audio slice {start}:{end}")
        required_end = max(0, end)
        while self._audio_start + self._audio.size < required_end and not self._ended:
            self._receive()
        available_end = self._audio_start + int(self._audio.size)
        if available_end < required_end and (not self._ended or not pad_final):
            return None

        source_start = max(0, start, self._audio_start)
        source_end = min(max(0, end), available_end)
        if source_end <= source_start and self._ended and available_end <= source_start:
            return None

        result = np.zeros(end - start, dtype=np.float32)
        if source_end > source_start:
            destination_start = source_start - start
            local_start = source_start - self._audio_start
            local_end = source_end - self._audio_start
            result[destination_start : destination_start + source_end - source_start] = (
                self._audio[local_start:local_end]
            )
        # Requested starts are monotonic; older samples cannot be needed again.
        self._discard_before(max(0, start))
        return result

    @property
    def ended(self) -> bool:
        return self._ended

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def sample_count(self) -> int:
        return self._received_samples


class NemotronWorker:
    def __init__(self, args: argparse.Namespace, writer: EventWriter) -> None:
        try:
            import torch
            import transformers
            from transformers import AutoModelForRNNT, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Nemotron 3.5 requires torch and transformers>=5.13.0"
            ) from exc

        version_parts = tuple(int(part) for part in transformers.__version__.split(".")[:2])
        if version_parts < (5, 13):
            raise RuntimeError(
                f"transformers>=5.13.0 is required; found {transformers.__version__}"
            )

        self.torch = torch
        self.writer = writer
        self.args = args
        load_started = time.monotonic()
        model_revision = args.model_revision
        if model_revision is None and args.model == DEFAULT_MODEL:
            model_revision = DEFAULT_MODEL_REVISION
        pretrained_kwargs = {
            "revision": model_revision,
            "local_files_only": args.local_files_only,
        }
        self.processor = AutoProcessor.from_pretrained(
            args.model, **pretrained_kwargs
        )
        supported = list(self.processor.supported_num_lookahead_tokens)
        if args.lookahead_tokens not in supported:
            raise ValueError(
                f"Unsupported lookahead {args.lookahead_tokens}; model supports {supported}"
            )
        self.processor.set_num_lookahead_tokens(args.lookahead_tokens)
        # Streaming lookahead mutates processor state, so batch inference uses a
        # separate processor while sharing the expensive model weights.
        self.batch_processor = AutoProcessor.from_pretrained(
            args.model, **pretrained_kwargs
        )

        model_kwargs: dict[str, Any] = dict(pretrained_kwargs)
        if args.dtype != "auto":
            model_kwargs["dtype"] = getattr(torch, args.dtype)
        if args.device == "auto":
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["device_map"] = args.device
        self.model = AutoModelForRNNT.from_pretrained(args.model, **model_kwargs)
        self.model.eval()
        self.active_id: str | None = None
        self.source: StreamingAudioSource | None = None
        self.session_thread: threading.Thread | None = None
        self._state_lock = threading.Lock()
        self._inference_lock = threading.Lock()

        self.ready_event = {
            "event": "ready",
            "model": args.model,
            "model_revision": model_revision,
            "device": str(self.model.device),
            "dtype": str(self.model.dtype),
            "sample_rate": int(self.processor.feature_extractor.sampling_rate),
            "lookahead_tokens": args.lookahead_tokens,
            "streaming_latency_ms": int(self.processor.streaming_latency_ms),
            "supported_streaming_latencies_ms": self.processor.supported_streaming_latencies_ms,
            "load_s": time.monotonic() - load_started,
        }
        writer.emit(self.ready_event)

    def attach(self, writer: EventWriter) -> None:
        with self._state_lock:
            if self.session_thread is not None and self.session_thread.is_alive():
                raise RuntimeError("Cannot replace transport during an active session")
            self.writer = writer
        writer.emit(self.ready_event)

    @property
    def inference_busy(self) -> bool:
        return self._inference_lock.locked()

    @contextmanager
    def inference_lease(self, timeout_sec: float) -> Iterator[None]:
        acquired = self._inference_lock.acquire(timeout=max(0.0, timeout_sec))
        if not acquired:
            raise InferenceBusyError(
                f"ASR model remained busy for {timeout_sec:g} seconds"
            )
        try:
            yield
        finally:
            self._inference_lock.release()

    def start(self, session_id: str, language: str, strip_language_tag: bool) -> None:
        with self._state_lock:
            if self.session_thread is not None and self.session_thread.is_alive():
                raise RuntimeError("A streaming session is already active")
            if not self._inference_lock.acquire(blocking=False):
                raise InferenceBusyError("ASR model is serving a batch request")
            self.active_id = session_id
            self.source = StreamingAudioSource()
            self.session_thread = threading.Thread(
                target=self._run_session,
                args=(session_id, language, strip_language_tag, self.source),
                daemon=True,
            )
            try:
                self.session_thread.start()
            except BaseException:
                self.active_id = None
                self.source = None
                self._inference_lock.release()
                raise
        self.writer.emit({"event": "started", "id": session_id, "language": language})

    def _active_source(self, session_id: str) -> StreamingAudioSource:
        with self._state_lock:
            if self.active_id != session_id or self.source is None:
                raise RuntimeError(f"Session {session_id!r} is not active")
            return self.source

    def add_audio(self, session_id: str, pcm_b64: str) -> None:
        source = self._active_source(session_id)
        source.add_pcm16(base64.b64decode(pcm_b64, validate=True))

    def end(self, session_id: str) -> None:
        self._active_source(session_id).end()

    def cancel(self, session_id: str) -> None:
        self._active_source(session_id).cancel()

    def _run_session(
        self,
        session_id: str,
        language: str,
        strip_language_tag: bool,
        source: StreamingAudioSource,
    ) -> None:
        try:
            from transformers import TextIteratorStreamer

            processor = self.processor
            sample_rate = int(processor.feature_extractor.sampling_rate)
            first_count = int(processor.num_samples_first_audio_chunk)
            # The 80 ms profile requests a 200-sample first chunk, shorter than
            # torch.stft's FFT window. Read enough signal for feature extraction;
            # only the processor-declared first mel frames are sent to the model.
            first_input_count = max(first_count, int(processor.feature_extractor.n_fft))
            first_audio = source.slice(0, first_input_count, pad_final=True)
            if first_audio is None:
                first_audio = np.zeros(first_input_count, dtype=np.float32)

            first_inputs = processor(
                first_audio,
                sampling_rate=sample_rate,
                is_streaming=True,
                is_first_audio_chunk=True,
                language=language,
                return_tensors="pt",
            ).to(self.model.device, dtype=self.model.dtype)

            def input_features_generator():
                yield first_inputs.input_features[
                    :, : int(processor.num_mel_frames_first_audio_chunk), :
                ]
                mel_frame_idx = int(processor.num_mel_frames_first_audio_chunk)
                hop_length = int(processor.feature_extractor.hop_length)
                n_fft = int(processor.feature_extractor.n_fft)
                while not source.cancelled:
                    start_idx = mel_frame_idx * hop_length - n_fft // 2
                    end_idx = start_idx + int(processor.num_samples_per_audio_chunk)
                    chunk = source.slice(start_idx, end_idx, pad_final=True)
                    if chunk is None:
                        break
                    inputs = processor(
                        chunk,
                        sampling_rate=sample_rate,
                        is_streaming=True,
                        is_first_audio_chunk=False,
                        language=language,
                        return_tensors="pt",
                    ).to(self.model.device, dtype=self.model.dtype)
                    yield inputs.input_features
                    mel_frame_idx += int(processor.num_mel_frames_per_audio_chunk)
                    if source.ended and end_idx >= source.sample_count:
                        break

            streamer = TextIteratorStreamer(
                processor.tokenizer,
                skip_special_tokens=strip_language_tag,
            )
            generate_kwargs = {
                **first_inputs,
                "input_features": input_features_generator(),
                "streamer": streamer,
            }
            generation_error: list[BaseException] = []

            def generate() -> None:
                try:
                    with self.torch.inference_mode():
                        self.model.generate(**generate_kwargs)
                except BaseException as exc:  # propagated after streamer termination
                    generation_error.append(exc)
                    try:
                        streamer.on_finalized_text("", stream_end=True)
                    except Exception:
                        pass

            generation_thread = threading.Thread(target=generate, daemon=True)
            generation_thread.start()
            transcript = ""
            started = time.monotonic()
            for delta in streamer:
                transcript += delta
                if delta and not source.cancelled:
                    self.writer.emit(
                        {
                            "event": "partial",
                            "id": session_id,
                            "delta": delta,
                            "text": transcript,
                            "wall_s": time.monotonic() - started,
                        }
                    )
            generation_thread.join()
            if generation_error:
                raise generation_error[0]
            if source.cancelled:
                self.writer.emit(
                    {
                        "event": "cancelled",
                        "id": session_id,
                        "wall_s": time.monotonic() - started,
                    }
                )
            else:
                self.writer.emit(
                    {
                        "event": "final",
                        "id": session_id,
                        "text": transcript.strip(),
                        "wall_s": time.monotonic() - started,
                    }
                )
        except BaseException as exc:
            self.writer.emit(
                {
                    "event": "error",
                    "id": session_id,
                    "fatal": False,
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            with self._state_lock:
                self.active_id = None
                self.source = None
            self._inference_lock.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="auto", help="Transformers device map: auto, cuda, cpu, etc.")
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    parser.add_argument("--lookahead-tokens", type=int, default=3)
    parser.add_argument(
        "--listen",
        metavar="HOST:PORT",
        help="Keep the model loaded and serve sequential JSONL TCP clients",
    )
    parser.add_argument(
        "--http-listen",
        metavar="HOST:PORT",
        help="Also expose batch upload, timestamp, and speaker HTTP endpoints",
    )
    parser.add_argument(
        "--segment-length",
        type=float,
        default=60,
        help="Non-overlapping batch core length in seconds (default: 60)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=float,
        default=2,
        help="Context added around each long-file batch boundary (default: 2)",
    )
    parser.add_argument("--batch-language", default="en-US")
    parser.add_argument(
        "--batch-backend-url",
        help=(
            "Route HTTP batch endpoints to an internal Parakeet worker, "
            "for example http://127.0.0.1:5003"
        ),
    )
    parser.add_argument(
        "--batch-wait-timeout",
        type=float,
        default=30,
        help="Seconds an HTTP request waits for the shared ASR/GPU lease",
    )
    parser.add_argument("--media-timeout", type=float, default=3600)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    return parser.parse_args()


def handle_commands(
    worker: NemotronWorker,
    lines: Any,
    *,
    persistent: bool,
) -> bool:
    """Handle one protocol connection. Return true to stop the process."""
    for line in lines:
        try:
            command = json.loads(line)
            op = command.get("op")
            session_id = str(command.get("id", "default"))
            if op == "start":
                worker.start(
                    session_id,
                    str(command.get("language", "en-US")),
                    bool(command.get("strip_language_tag", True)),
                )
            elif op == "audio":
                worker.add_audio(session_id, str(command["pcm_b64"]))
            elif op == "end":
                worker.end(session_id)
            elif op == "cancel":
                worker.cancel(session_id)
            elif op == "shutdown":
                if worker.source is not None:
                    worker.source.end()
                if worker.session_thread is not None:
                    worker.session_thread.join(timeout=30)
                return not persistent
            else:
                raise ValueError(f"Unknown operation: {op!r}")
        except BaseException as exc:
            worker.writer.emit(
                {
                    "event": "error",
                    "id": locals().get("session_id"),
                    "fatal": False,
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
    if worker.source is not None and not worker.source.cancelled:
        worker.source.end()
    if worker.session_thread is not None:
        worker.session_thread.join(timeout=30)
    return False


def parse_listen(value: str) -> tuple[str, int]:
    host, separator, port_text = value.rpartition(":")
    if not separator or not host:
        raise ValueError("--listen must use HOST:PORT")
    return host, int(port_text)


def serve(worker: NemotronWorker, listen: str) -> int:
    host, port = parse_listen(listen)
    with socket.create_server((host, port), reuse_port=False) as server:
        print(f"Nemotron TCP service listening on {host}:{port}", file=sys.stderr, flush=True)
        while True:
            connection, address = server.accept()
            print(f"Client connected: {address[0]}:{address[1]}", file=sys.stderr, flush=True)
            try:
                with connection:
                    reader = connection.makefile("r", encoding="utf-8")
                    writer_stream = connection.makefile("w", encoding="utf-8")
                    try:
                        transport_writer = EventWriter(writer_stream)
                        try:
                            worker.attach(transport_writer)
                        except RuntimeError as exc:
                            transport_writer.emit(
                                {
                                    "event": "error",
                                    "fatal": False,
                                    "message": str(exc),
                                }
                            )
                            continue
                        handle_commands(worker, reader, persistent=True)
                    finally:
                        reader.close()
                        writer_stream.close()
            except (BrokenPipeError, ConnectionError, OSError) as exc:
                print(f"Client disconnected: {exc}", file=sys.stderr, flush=True)


def main() -> int:
    args = parse_args()
    writer = EventWriter()
    try:
        worker = NemotronWorker(args, writer)
    except BaseException as exc:
        writer.emit(
            {
                "event": "error",
                "fatal": True,
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
        return 1

    if args.http_listen:
        import uvicorn

        if args.batch_backend_url:
            service = ParakeetProxyBatchService(
                worker,
                args.batch_backend_url,
                lock_timeout_sec=args.batch_wait_timeout,
                request_timeout_sec=args.media_timeout,
            )
        else:
            service = BatchService(
                worker,
                segment_length_sec=args.segment_length,
                chunk_overlap_sec=args.chunk_overlap,
                language=args.batch_language,
                lock_timeout_sec=args.batch_wait_timeout,
                media_timeout_sec=args.media_timeout,
                max_new_tokens=args.max_new_tokens,
            )
        app = create_app(service)
        if args.listen:
            tcp_thread = threading.Thread(
                target=serve,
                args=(worker, args.listen),
                name="nemotron-tcp",
                daemon=True,
            )
            tcp_thread.start()
        http_host, http_port = parse_listen(args.http_listen)
        print(
            f"Nemotron HTTP service listening on {http_host}:{http_port}",
            file=sys.stderr,
            flush=True,
        )
        uvicorn.run(app, host=http_host, port=http_port, workers=1)
        return 0
    if args.listen:
        return serve(worker, args.listen)
    handle_commands(worker, sys.stdin, persistent=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
