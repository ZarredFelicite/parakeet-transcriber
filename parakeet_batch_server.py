#!/usr/bin/env python3
"""Internal Parakeet TDT batch worker for the hybrid ASR service."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import shutil
import tempfile
import threading
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Iterator

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
import numpy as np

from nemotron_batch_api import (
    MediaProcessingError,
    _load_diarization_pipeline,
    annotate_segments_with_speakers,
    assign_cluster_labels,
    cluster_embeddings,
    compute_segment_embeddings,
    convert_media_to_wav,
    iter_wav_windows,
    join_consecutive_segments_by_speaker,
    knn_fill_noise_labels,
    replace_speaker_ids_with_names,
    save_embedding_projection_plot,
)

DEFAULT_MODEL = "nvidia/parakeet-tdt-0.6b-v2"


class ParakeetBusyError(RuntimeError):
    """Raised when the internal worker is already serving another request."""


class ParakeetBatchWorker:
    """Own one Parakeet model and serialize every GPU operation."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        segment_length_sec: float = 60,
        chunk_overlap_sec: float = 2,
        lock_timeout_sec: float = 30,
        media_timeout_sec: float = 3600,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.segment_length_sec = segment_length_sec
        self.chunk_overlap_sec = chunk_overlap_sec
        self.lock_timeout_sec = lock_timeout_sec
        self.media_timeout_sec = media_timeout_sec
        self._inference_lock = threading.Lock()
        self.model = model if model is not None else self._load_model()
        self.torch_device = self._model_device()
        self.device = str(self.torch_device)

    def _load_model(self) -> Any:
        import torch
        import nemo.collections.asr as nemo_asr

        print(f"Loading Parakeet batch model: {self.model_name}", flush=True)
        model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_name)
        if torch.cuda.is_available():
            model = model.cuda()
        model.eval()
        print(f"Parakeet batch model ready on {next(model.parameters()).device}", flush=True)
        return model

    def _model_device(self) -> Any:
        import torch

        try:
            return torch.device(next(self.model.parameters()).device)
        except (AttributeError, StopIteration, TypeError):
            return torch.device("cuda" if _cuda_available() else "cpu")

    @property
    def inference_busy(self) -> bool:
        acquired = self._inference_lock.acquire(blocking=False)
        if acquired:
            self._inference_lock.release()
            return False
        return True

    @contextmanager
    def inference_lease(self) -> Iterator[None]:
        if not self._inference_lock.acquire(timeout=self.lock_timeout_sec):
            raise ParakeetBusyError("Parakeet batch worker is busy")
        try:
            yield
        finally:
            self._inference_lock.release()

    def _write_window(self, path: Path, audio: np.ndarray) -> None:
        pcm = np.clip(audio * 32768.0, -32768, 32767).astype("<i2")
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(pcm.tobytes())

    def _transcribe_wav_locked(
        self,
        wav_path: str | Path,
        *,
        segment_length_sec: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        transcripts: list[str] = []
        segments: list[dict[str, Any]] = []
        overlap = min(self.chunk_overlap_sec, segment_length_sec / 2.0)

        with tempfile.TemporaryDirectory() as chunk_directory:
            chunk_path = Path(chunk_directory) / "chunk.wav"
            for window in iter_wav_windows(wav_path, segment_length_sec, overlap):
                self._write_window(chunk_path, window.audio)
                result = self.model.transcribe([str(chunk_path)], timestamps=True)
                if not result:
                    continue
                sample = result[0]
                timestamp_data = getattr(sample, "timestamp", {}) or {}
                raw_segments = timestamp_data.get("segment", [])
                selected: list[dict[str, Any]] = []
                for item in raw_segments:
                    start = float(item.get("start", 0.0))
                    end = float(item.get("end", start))
                    midpoint = (start + end) / 2.0
                    if midpoint < window.core_start:
                        continue
                    if not window.is_last and midpoint >= window.core_end:
                        continue
                    text = str(item.get("segment", item.get("text", ""))).strip()
                    if not text:
                        continue
                    absolute_start = min(
                        window.input_offset + max(0.0, start),
                        window.input_offset + window.input_duration,
                    )
                    absolute_end = min(
                        window.input_offset + max(start, end),
                        window.input_offset + window.input_duration,
                    )
                    selected.append(
                        {
                            "start": absolute_start,
                            "end": max(absolute_start, absolute_end),
                            "text": text,
                        }
                    )

                if selected:
                    segments.extend(selected)
                    transcripts.append(" ".join(item["text"] for item in selected))
                else:
                    text = str(getattr(sample, "text", "") or "").strip()
                    if text:
                        transcripts.append(text)
                        segments.append(
                            {
                                "start": window.input_offset + window.core_start,
                                "end": window.input_offset + window.core_end,
                                "text": text,
                            }
                        )

        return " ".join(transcripts).strip(), segments

    def _normalized_media(self, input_path: str | Path, directory: str | Path) -> Path:
        return convert_media_to_wav(
            input_path,
            Path(directory) / "normalized.wav",
            sample_rate=16000,
            timeout_seconds=self.media_timeout_sec,
        )

    def transcribe(
        self,
        input_path: str | Path,
        *,
        segment_length_sec: float | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        selected_length = segment_length_sec or self.segment_length_sec
        with tempfile.TemporaryDirectory() as directory:
            wav_path = self._normalized_media(input_path, directory)
            with self.inference_lease():
                return self._transcribe_wav_locked(
                    wav_path,
                    segment_length_sec=selected_length,
                )

    def transcribe_diarize(
        self,
        input_path: str | Path,
        *,
        segment_length_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        selected_length = segment_length_sec or self.segment_length_sec
        with tempfile.TemporaryDirectory() as directory:
            wav_path = self._normalized_media(input_path, directory)
            with self.inference_lease():
                _, asr_segments = self._transcribe_wav_locked(
                    wav_path,
                    segment_length_sec=selected_length,
                )
                diarization = _load_diarization_pipeline(self.torch_device)(str(wav_path))
                annotated = annotate_segments_with_speakers(asr_segments, diarization)
                return join_consecutive_segments_by_speaker(annotated)

    def transcribe_cluster(
        self,
        input_path: str | Path,
        *,
        model_type: str = "ecapa",
        name_labels: bool = False,
        plot_embeddings: bool = False,
        segment_length_sec: float | None = None,
    ) -> dict[str, Any]:
        model_type = model_type.lower()
        if model_type not in {"ecapa", "titanet"}:
            raise ValueError("model must be 'ecapa' or 'titanet'")
        selected_length = segment_length_sec or self.segment_length_sec
        with tempfile.TemporaryDirectory() as directory:
            wav_path = self._normalized_media(input_path, directory)
            with self.inference_lease():
                _, asr_segments = self._transcribe_wav_locked(
                    wav_path,
                    segment_length_sec=selected_length,
                )
                embeddings = compute_segment_embeddings(
                    wav_path,
                    asr_segments,
                    model_type=model_type,
                    device=self.torch_device,
                )
                labels = knn_fill_noise_labels(
                    embeddings,
                    cluster_embeddings(embeddings),
                )
                joined = join_consecutive_segments_by_speaker(
                    assign_cluster_labels(asr_segments, labels)
                )
                if name_labels and joined:
                    joined = replace_speaker_ids_with_names(joined)

                payload: dict[str, Any] = {"segments": joined}
                if plot_embeddings and embeddings:
                    plot_path = Path("/tmp") / (
                        f"parakeet_embedding_projection_{uuid.uuid4().hex[:8]}.png"
                    )
                    payload["embedding_plot"] = save_embedding_projection_plot(
                        embeddings,
                        labels,
                        plot_path,
                    )
                return payload


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def create_app(worker: ParakeetBatchWorker) -> FastAPI:
    app = FastAPI(title="Parakeet TDT Internal Batch Worker", version="1.0")

    async def protected_to_thread(callback: Callable[..., Any], *args: Any) -> Any:
        task = asyncio.create_task(asyncio.to_thread(callback, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def run_upload(
        audio_file: UploadFile,
        operation: Callable[[Path], Any],
    ) -> Any:
        suffix = Path(audio_file.filename or "upload").suffix[:32]
        try:
            with tempfile.TemporaryDirectory() as directory:
                input_path = Path(directory) / f"upload{suffix}"

                def save_upload() -> None:
                    with input_path.open("wb") as destination:
                        shutil.copyfileobj(audio_file.file, destination)

                await protected_to_thread(save_upload)
                return await protected_to_thread(operation, input_path)
        except ParakeetBusyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, MediaProcessingError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            await audio_file.close()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": worker.model_name,
            "device": worker.device,
            "inference_busy": worker.inference_busy,
        }

    @app.post("/transcribe")
    async def transcribe_endpoint(
        audio_file: UploadFile = File(...),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, str]:
        text, _ = await run_upload(
            audio_file,
            lambda path: worker.transcribe(
                path,
                segment_length_sec=segment_length_sec,
            ),
        )
        return {"transcription": text}

    @app.post("/transcribe_timestamps")
    async def timestamps_endpoint(
        audio_file: UploadFile = File(...),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, Any]:
        text, segments = await run_upload(
            audio_file,
            lambda path: worker.transcribe(
                path,
                segment_length_sec=segment_length_sec,
            ),
        )
        return {"transcription": text, "segments": segments}

    @app.post("/transcribe_diarize")
    async def diarize_endpoint(
        audio_file: UploadFile = File(...),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, Any]:
        segments = await run_upload(
            audio_file,
            lambda path: worker.transcribe_diarize(
                path,
                segment_length_sec=segment_length_sec,
            ),
        )
        return {"segments": segments}

    @app.post("/transcribe_cluster")
    async def cluster_endpoint(
        audio_file: UploadFile = File(...),
        model: str = Query("ecapa"),
        name_labels: bool = Query(False),
        plot_embeddings: bool = Query(False),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, Any]:
        return await run_upload(
            audio_file,
            lambda path: worker.transcribe_cluster(
                path,
                model_type=model,
                name_labels=name_labels,
                plot_embeddings=plot_embeddings,
                segment_length_sec=segment_length_sec,
            ),
        )

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--listen", default="127.0.0.1:5003")
    parser.add_argument("--segment-length", type=float, default=60)
    parser.add_argument("--chunk-overlap", type=float, default=2)
    parser.add_argument("--wait-timeout", type=float, default=30)
    parser.add_argument("--media-timeout", type=float, default=3600)
    return parser.parse_args()


def parse_listen(value: str) -> tuple[str, int]:
    host, separator, port_text = value.rpartition(":")
    if not separator or not host:
        raise ValueError("--listen must use HOST:PORT")
    return host, int(port_text)


def main() -> int:
    import uvicorn

    args = parse_args()
    worker = ParakeetBatchWorker(
        model_name=args.model,
        segment_length_sec=args.segment_length,
        chunk_overlap_sec=args.chunk_overlap,
        lock_timeout_sec=args.wait_timeout,
        media_timeout_sec=args.media_timeout,
    )
    host, port = parse_listen(args.listen)
    uvicorn.run(create_app(worker), host=host, port=port, workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
