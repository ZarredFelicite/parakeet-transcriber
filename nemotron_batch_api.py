"""Batch media, timestamp, diarization, and speaker-clustering API for Nemotron."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Iterator

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
import numpy as np


class InferenceBusyError(RuntimeError):
    """Raised when the shared ASR/GPU lease cannot be acquired in time."""


class MediaProcessingError(RuntimeError):
    """Raised when uploaded media cannot be converted to normalized WAV."""


_DIARIZATION_PIPELINE: Any = None
_EMBEDDING_MODELS: dict[str, Any] = {}
_SPEAKER_MODEL_LOCK = threading.Lock()


def convert_media_to_wav(
    input_path: str | Path,
    output_path: str | Path,
    *,
    sample_rate: int = 16000,
    timeout_seconds: float = 3600,
) -> Path:
    """Use ffmpeg to extract/convert the first audio stream to PCM16 mono WAV."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise MediaProcessingError("ffmpeg is required for audio/video conversion")

    output = Path(output_path)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError(
            f"Media conversion exceeded {timeout_seconds:g} seconds"
        ) from exc
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or str(exc)).strip()
        raise MediaProcessingError(f"ffmpeg conversion failed: {details}") from exc

    if not output.is_file() or output.stat().st_size <= 44:
        raise MediaProcessingError("Converted media contains no usable audio")
    return output


def iter_wav_chunks(
    wav_path: str | Path,
    segment_length_sec: float,
) -> Iterator[tuple[np.ndarray, float, float]]:
    """Yield normalized float32 audio, absolute start, and duration from a WAV."""
    if segment_length_sec <= 0:
        raise ValueError("segment_length_sec must be greater than zero")

    with wave.open(str(wav_path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        if channels != 1 or sample_width != 2:
            raise MediaProcessingError("Expected mono PCM16 WAV after conversion")

        frames_per_chunk = max(1, int(round(sample_rate * segment_length_sec)))
        frame_offset = 0
        while True:
            pcm = source.readframes(frames_per_chunk)
            if not pcm:
                break
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            start = frame_offset / float(sample_rate)
            duration = samples.size / float(sample_rate)
            yield samples, start, duration
            frame_offset += samples.size


def token_timestamps_to_segments(
    timestamps: list[dict[str, Any]],
    *,
    absolute_offset: float = 0.0,
    audio_duration: float | None = None,
    silence_gap_sec: float = 0.8,
    max_segment_sec: float = 10.0,
) -> list[dict[str, Any]]:
    """Group RNNT token timestamps into phrase-sized timestamp segments."""
    segments: list[dict[str, Any]] = []
    parts: list[str] = []
    segment_start: float | None = None
    segment_end: float | None = None

    def clamp(value: float) -> float:
        value = max(0.0, value)
        if audio_duration is not None:
            value = min(value, audio_duration)
        return value

    def flush() -> None:
        nonlocal parts, segment_start, segment_end
        text = "".join(parts).strip()
        if text and segment_start is not None and segment_end is not None:
            start = clamp(segment_start)
            end = max(start, clamp(segment_end))
            segments.append(
                {
                    "start": absolute_offset + start,
                    "end": absolute_offset + end,
                    "text": text,
                }
            )
        parts = []
        segment_start = None
        segment_end = None

    for item in timestamps:
        token = str(item.get("token", ""))
        if not token:
            continue
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        begins_word = token[0].isspace()
        gap = 0.0 if segment_end is None else start - segment_end
        elapsed = 0.0 if segment_start is None else end - segment_start

        if parts and begins_word and (
            gap >= silence_gap_sec or elapsed >= max_segment_sec
        ):
            flush()

        if segment_start is None:
            segment_start = start
        segment_end = max(end, segment_end if segment_end is not None else end)
        parts.append(token)

        if token.rstrip().endswith((".", "?", "!")):
            flush()

    flush()
    return segments


def annotate_segments_with_speakers(
    asr_segments: list[dict[str, Any]], diarization_result: Any
) -> list[dict[str, Any]]:
    diarization_segments = [
        {
            "start": float(turn.start),
            "end": float(turn.end),
            "speaker": str(label),
        }
        for turn, _, label in diarization_result.itertracks(yield_label=True)
    ]

    annotated: list[dict[str, Any]] = []
    for segment in asr_segments:
        overlap_by_speaker: dict[str, float] = {}
        for diarized in diarization_segments:
            overlap = min(segment["end"], diarized["end"]) - max(
                segment["start"], diarized["start"]
            )
            if overlap > 0:
                speaker = diarized["speaker"]
                overlap_by_speaker[speaker] = overlap_by_speaker.get(speaker, 0.0) + overlap
        speaker = (
            max(overlap_by_speaker, key=overlap_by_speaker.get)
            if overlap_by_speaker
            else "unknown"
        )
        annotated.append({**segment, "speaker": speaker})
    return annotated


def join_consecutive_segments_by_speaker(
    annotated_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not annotated_segments:
        return []

    first = annotated_segments[0].copy()
    first["segments"] = [annotated_segments[0].copy()]
    joined = [first]
    for segment in annotated_segments[1:]:
        previous = joined[-1]
        if segment["speaker"] == previous["speaker"]:
            previous["end"] = segment["end"]
            previous["text"] = (
                previous["text"].rstrip() + " " + segment["text"].lstrip()
            ).strip()
            previous["segments"].append(segment.copy())
        else:
            entry = segment.copy()
            entry["segments"] = [segment.copy()]
            joined.append(entry)
    return joined


def _load_diarization_pipeline(device: Any) -> Any:
    global _DIARIZATION_PIPELINE
    with _SPEAKER_MODEL_LOCK:
        if _DIARIZATION_PIPELINE is not None:
            return _DIARIZATION_PIPELINE

        from dotenv import load_dotenv
        from pyannote.audio import Pipeline

        load_dotenv()
        token = os.getenv("HUGGINGFACE_ACCESS_TOKEN") or os.getenv("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "HUGGINGFACE_ACCESS_TOKEN or HF_TOKEN is required for diarization"
            )
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=token,
        )
        if pipeline is None:
            raise RuntimeError("Unable to load the pyannote diarization pipeline")
        pipeline.to(device)
        _DIARIZATION_PIPELINE = pipeline
        return pipeline


def _load_embedding_model(model_type: str, device: Any) -> Any:
    model_type = model_type.lower()
    if model_type not in {"ecapa", "titanet"}:
        raise ValueError("model must be 'ecapa' or 'titanet'")

    with _SPEAKER_MODEL_LOCK:
        if model_type in _EMBEDDING_MODELS:
            return _EMBEDDING_MODELS[model_type]
        if model_type == "ecapa":
            from pyannote.audio.pipelines.speaker_verification import (
                PretrainedSpeakerEmbedding,
            )

            model = PretrainedSpeakerEmbedding(
                "speechbrain/spkrec-ecapa-voxceleb", device=device
            )
        else:
            import nemo.collections.asr as nemo_asr

            model = (
                nemo_asr.models.EncDecSpeakerLabelModel.from_pretrained(
                    model_name="titanet_large"
                )
                .to(device)
                .eval()
            )
        _EMBEDDING_MODELS[model_type] = model
        return model


def compute_segment_embeddings(
    audio_path: str | Path,
    segments: list[dict[str, Any]],
    *,
    model_type: str,
    device: Any,
) -> list[np.ndarray]:
    if not segments:
        return []

    from pyannote.audio import Audio
    from pyannote.core import Segment

    audio = Audio(sample_rate=16000, mono="downmix")
    model = _load_embedding_model(model_type, device)
    embeddings: list[np.ndarray] = []

    for segment in segments:
        start = float(segment["start"])
        end = max(start + 0.05, float(segment["end"]))
        waveform, _ = audio.crop(str(audio_path), Segment(start, end))
        if model_type == "titanet":
            import soundfile as sf

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
                temporary_path = Path(temporary.name)
            try:
                sf.write(temporary_path, waveform.squeeze().numpy(), 16000)
                embedding = model.get_embedding(str(temporary_path))
            finally:
                temporary_path.unlink(missing_ok=True)
        else:
            embedding = model(waveform[None])

        if hasattr(embedding, "detach"):
            array = embedding.detach().cpu().numpy().squeeze()
        else:
            array = np.asarray(embedding).squeeze()
        norm = np.linalg.norm(array)
        embeddings.append(array / norm if norm > 0 else array)
    return embeddings


def cluster_embeddings(embeddings: list[np.ndarray]) -> list[int]:
    if len(embeddings) <= 1:
        return [0] * len(embeddings)

    import hdbscan

    labels = hdbscan.HDBSCAN(
        min_cluster_size=min(5, len(embeddings)),
        min_samples=min(2, len(embeddings) - 1),
        metric="euclidean",
        cluster_selection_method="eom",
    ).fit_predict(np.vstack(embeddings))
    return labels.tolist()


def knn_fill_noise_labels(
    embeddings: list[np.ndarray],
    labels: list[int],
    *,
    k: int = 5,
    distance_threshold: float = 2.0,
) -> list[int]:
    if not embeddings:
        return []

    from sklearn.neighbors import NearestNeighbors

    embedding_array = np.vstack(embeddings)
    label_array = np.asarray(labels)
    core_mask = label_array != -1
    noise_mask = label_array == -1
    if core_mask.sum() == 0 or noise_mask.sum() == 0:
        return label_array.tolist()

    core_embeddings = embedding_array[core_mask]
    core_labels = label_array[core_mask]
    neighbors = NearestNeighbors(
        n_neighbors=min(k, core_embeddings.shape[0]), metric="euclidean"
    ).fit(core_embeddings)
    distances, indices = neighbors.kneighbors(embedding_array[noise_mask])

    result = label_array.copy()
    noise_indices = np.where(noise_mask)[0]
    for target, distance_row, index_row in zip(noise_indices, distances, indices):
        if distance_row.mean() <= distance_threshold:
            votes = core_labels[index_row]
            values, counts = np.unique(votes, return_counts=True)
            result[target] = values[counts.argmax()]
    return result.tolist()


def assign_cluster_labels(
    segments: list[dict[str, Any]], labels: list[int]
) -> list[dict[str, Any]]:
    speaker_names: dict[int, str] = {}
    annotated: list[dict[str, Any]] = []
    for segment, label in zip(segments, labels):
        entry = segment.copy()
        if label == -1:
            entry["speaker"] = "unknown"
        else:
            if label not in speaker_names:
                speaker_names[label] = f"speaker_{len(speaker_names) + 1}"
            entry["speaker"] = speaker_names[label]
        annotated.append(entry)
    return annotated


def save_embedding_projection_plot(
    embeddings: list[np.ndarray], labels: list[int], output_path: str | Path
) -> str | None:
    if len(embeddings) < 2:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    embedding_array = np.vstack(embeddings)
    if len(embeddings) >= 4:
        coordinates = TSNE(
            n_components=2,
            perplexity=min(30, len(embeddings) - 1),
            random_state=0,
        ).fit_transform(embedding_array)
    else:
        coordinates = PCA(n_components=2).fit_transform(embedding_array)

    figure = plt.figure(figsize=(6, 6))
    color_map = plt.get_cmap("tab10")
    for label in sorted(set(labels)):
        indexes = [index for index, value in enumerate(labels) if value == label]
        color = "#888888" if label == -1 else color_map(label % 10)
        name = "unknown" if label == -1 else f"cluster {label}"
        plt.scatter(
            coordinates[indexes, 0],
            coordinates[indexes, 1],
            c=[color],
            label=name,
            alpha=0.7,
            edgecolors="none",
        )
    plt.legend(loc="best", fontsize=8)
    plt.title("Speaker embedding clusters")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(figure)
    return str(output_path)


def replace_speaker_ids_with_names(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    from dotenv import load_dotenv
    import requests

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required when name_labels=true")

    dialogue = "\n".join(
        f"{segment['speaker']}: {segment['text']}" for segment in segments
    )
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "gpt-o4-mini",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Map speaker IDs only to names explicitly stated in the dialogue. "
                        "Return only a JSON object. Keep an ID unchanged when no name is known. "
                        "Use lower-case dash-separated names."
                    ),
                },
                {"role": "user", "content": dialogue},
            ],
            "temperature": 0.2,
        },
        timeout=30,
    )
    response.raise_for_status()
    mapping = json.loads(response.json()["choices"][0]["message"]["content"])
    for segment in segments:
        segment["speaker"] = mapping.get(segment["speaker"], segment["speaker"])
        for child in segment.get("segments", []):
            child["speaker"] = mapping.get(child["speaker"], child["speaker"])
    return segments


class BatchService:
    """Model-sharing batch operations used by the FastAPI routes."""

    def __init__(
        self,
        worker: Any,
        *,
        segment_length_sec: float = 60,
        language: str = "en-US",
        lock_timeout_sec: float = 30,
        media_timeout_sec: float = 3600,
        max_new_tokens: int = 4096,
    ) -> None:
        self.worker = worker
        self.segment_length_sec = segment_length_sec
        self.language = language
        self.lock_timeout_sec = lock_timeout_sec
        self.media_timeout_sec = media_timeout_sec
        self.max_new_tokens = max_new_tokens

    def _normalized_media(self, input_path: str | Path, directory: str | Path) -> Path:
        return convert_media_to_wav(
            input_path,
            Path(directory) / "normalized.wav",
            sample_rate=int(self.worker.batch_processor.feature_extractor.sampling_rate),
            timeout_seconds=self.media_timeout_sec,
        )

    def _transcribe_wav_locked(
        self,
        wav_path: str | Path,
        *,
        language: str,
        segment_length_sec: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        processor = self.worker.batch_processor
        model = self.worker.model
        torch = self.worker.torch
        sample_rate = int(processor.feature_extractor.sampling_rate)
        transcripts: list[str] = []
        segments: list[dict[str, Any]] = []

        for audio, offset, duration in iter_wav_chunks(wav_path, segment_length_sec):
            inputs = processor(
                audio,
                sampling_rate=sample_rate,
                language=language,
                return_tensors="pt",
            ).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    return_dict_in_generate=True,
                    max_new_tokens=self.max_new_tokens,
                )

            decoded = processor.decode(output.sequences, skip_special_tokens=True)
            text = decoded[0] if isinstance(decoded, list) else str(decoded)
            text = text.strip()
            if text:
                transcripts.append(text)

            durations = getattr(output, "durations", None)
            if durations is not None:
                _, timestamp_batches = processor.decode(
                    output.sequences,
                    durations=durations,
                    skip_special_tokens=True,
                )
                token_timestamps = timestamp_batches[0] if timestamp_batches else []
                chunk_segments = token_timestamps_to_segments(
                    token_timestamps,
                    absolute_offset=offset,
                    audio_duration=duration,
                )
            else:
                chunk_segments = []
            if not chunk_segments and text:
                chunk_segments = [
                    {"start": offset, "end": offset + duration, "text": text}
                ]
            segments.extend(chunk_segments)

        return " ".join(transcripts).strip(), segments

    def transcribe(
        self,
        input_path: str | Path,
        *,
        language: str | None = None,
        segment_length_sec: float | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        selected_language = language or self.language
        selected_length = segment_length_sec or self.segment_length_sec
        with tempfile.TemporaryDirectory() as directory:
            wav_path = self._normalized_media(input_path, directory)
            with self.worker.inference_lease(self.lock_timeout_sec):
                return self._transcribe_wav_locked(
                    wav_path,
                    language=selected_language,
                    segment_length_sec=selected_length,
                )

    def transcribe_diarize(
        self,
        input_path: str | Path,
        *,
        language: str | None = None,
        segment_length_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        selected_language = language or self.language
        selected_length = segment_length_sec or self.segment_length_sec
        with tempfile.TemporaryDirectory() as directory:
            wav_path = self._normalized_media(input_path, directory)
            with self.worker.inference_lease(self.lock_timeout_sec):
                _, asr_segments = self._transcribe_wav_locked(
                    wav_path,
                    language=selected_language,
                    segment_length_sec=selected_length,
                )
                pipeline = _load_diarization_pipeline(self.worker.model.device)
                diarization = pipeline(str(wav_path))
                annotated = annotate_segments_with_speakers(asr_segments, diarization)
                return join_consecutive_segments_by_speaker(annotated)

    def transcribe_cluster(
        self,
        input_path: str | Path,
        *,
        model_type: str = "ecapa",
        name_labels: bool = False,
        language: str | None = None,
        segment_length_sec: float | None = None,
    ) -> dict[str, Any]:
        model_type = model_type.lower()
        if model_type not in {"ecapa", "titanet"}:
            raise ValueError("model must be 'ecapa' or 'titanet'")
        selected_language = language or self.language
        selected_length = segment_length_sec or self.segment_length_sec

        with tempfile.TemporaryDirectory() as directory:
            wav_path = self._normalized_media(input_path, directory)
            with self.worker.inference_lease(self.lock_timeout_sec):
                _, asr_segments = self._transcribe_wav_locked(
                    wav_path,
                    language=selected_language,
                    segment_length_sec=selected_length,
                )
                embeddings = compute_segment_embeddings(
                    wav_path,
                    asr_segments,
                    model_type=model_type,
                    device=self.worker.model.device,
                )
                labels = knn_fill_noise_labels(
                    embeddings, cluster_embeddings(embeddings)
                )
                annotated = assign_cluster_labels(asr_segments, labels)
                joined = join_consecutive_segments_by_speaker(annotated)
                if name_labels and joined:
                    joined = replace_speaker_ids_with_names(joined)

                plot_path: str | None = None
                if embeddings:
                    candidate = Path("/tmp") / (
                        f"embedding_projection_{uuid.uuid4().hex[:8]}.png"
                    )
                    try:
                        plot_path = save_embedding_projection_plot(
                            embeddings, labels, candidate
                        )
                    except Exception as exc:
                        print(
                            f"Unable to generate embedding projection: {exc}",
                            flush=True,
                        )

                payload: dict[str, Any] = {"segments": joined}
                if plot_path:
                    payload["embedding_plot"] = plot_path
                return payload


def create_app(service: BatchService) -> Any:
    """Create the HTTP API around a model-sharing batch service."""
    app = FastAPI(title="Nemotron 3.5 ASR", version="1.0")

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

                await asyncio.to_thread(save_upload)
                return await asyncio.to_thread(operation, input_path)
        except InferenceBusyError as exc:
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
            "model": service.worker.args.model,
            "device": str(service.worker.model.device),
            "stream_active": service.worker.active_id is not None,
        }

    @app.post("/transcribe")
    async def transcribe_endpoint(
        audio_file: UploadFile = File(...),
        language: str | None = Query(None),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, str]:
        text, _ = await run_upload(
            audio_file,
            lambda path: service.transcribe(
                path,
                language=language,
                segment_length_sec=segment_length_sec,
            ),
        )
        return {"transcription": text}

    @app.post("/transcribe_timestamps")
    async def transcribe_timestamps_endpoint(
        audio_file: UploadFile = File(...),
        language: str | None = Query(None),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, Any]:
        text, segments = await run_upload(
            audio_file,
            lambda path: service.transcribe(
                path,
                language=language,
                segment_length_sec=segment_length_sec,
            ),
        )
        return {"transcription": text, "segments": segments}

    @app.post("/transcribe_diarize")
    async def transcribe_diarize_endpoint(
        audio_file: UploadFile = File(...),
        language: str | None = Query(None),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, Any]:
        segments = await run_upload(
            audio_file,
            lambda path: service.transcribe_diarize(
                path,
                language=language,
                segment_length_sec=segment_length_sec,
            ),
        )
        return {"segments": segments}

    @app.post("/transcribe_cluster")
    async def transcribe_cluster_endpoint(
        audio_file: UploadFile = File(...),
        model: str = Query("ecapa", pattern="^(ecapa|titanet)$"),
        name_labels: bool = Query(False),
        language: str | None = Query(None),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, Any]:
        return await run_upload(
            audio_file,
            lambda path: service.transcribe_cluster(
                path,
                model_type=model,
                name_labels=name_labels,
                language=language,
                segment_length_sec=segment_length_sec,
            ),
        )

    return app
