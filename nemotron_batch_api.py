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
from typing import Any, Callable, Iterator, NamedTuple

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
import numpy as np


class InferenceBusyError(RuntimeError):
    """Raised when the shared ASR/GPU lease cannot be acquired in time."""


class MediaProcessingError(RuntimeError):
    """Raised when uploaded media cannot be converted to normalized WAV."""


_DIARIZATION_PIPELINE: Any = None
_EMBEDDING_MODELS: dict[str, Any] = {}
_SPEAKER_MODEL_LOCK = threading.Lock()


def _patch_pyannote_huggingface_hub() -> None:
    """Translate pyannote 3.x's legacy Hub authentication keyword."""
    import importlib
    import inspect
    import huggingface_hub

    hf_hub_download = huggingface_hub.hf_hub_download
    if "use_auth_token" in inspect.signature(hf_hub_download).parameters:
        return
    if getattr(hf_hub_download, "_nemotron_legacy_auth_compat", False):
        return

    def compatible_download(*args: Any, **kwargs: Any) -> Any:
        from huggingface_hub.errors import RemoteEntryNotFoundError

        legacy_token = kwargs.pop("use_auth_token", None)
        if legacy_token is not None and "token" not in kwargs:
            kwargs["token"] = legacy_token
        try:
            return hf_hub_download(*args, **kwargs)
        except RemoteEntryNotFoundError as exc:
            filename = kwargs.get("filename")
            if filename is None and len(args) > 1:
                filename = args[1]
            # SpeechBrain treats its default custom.py as optional, but 1.x Hub
            # raises a typed 404 where SpeechBrain 1.0 expects ValueError.
            if filename == "custom.py":
                raise ValueError("Optional SpeechBrain custom.py not found") from exc
            raise

    compatible_download._nemotron_legacy_auth_compat = True  # type: ignore[attr-defined]
    # SpeechBrain looks up this module attribute at call time, unlike pyannote's
    # direct imports patched below.
    huggingface_hub.hf_hub_download = compatible_download
    for module_name in (
        "pyannote.audio.core.model",
        "pyannote.audio.core.pipeline",
        "pyannote.audio.pipelines.speaker_verification",
    ):
        module = importlib.import_module(module_name)
        module.hf_hub_download = compatible_download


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


class WavWindow(NamedTuple):
    audio: np.ndarray
    input_offset: float
    input_duration: float
    core_start: float
    core_end: float
    is_last: bool


def iter_wav_windows(
    wav_path: str | Path,
    segment_length_sec: float,
    overlap_sec: float = 0.0,
) -> Iterator[WavWindow]:
    """Yield overlapping input windows with non-overlapping local core regions."""
    if segment_length_sec <= 0:
        raise ValueError("segment_length_sec must be greater than zero")
    if overlap_sec < 0:
        raise ValueError("overlap_sec cannot be negative")

    with wave.open(str(wav_path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        total_frames = source.getnframes()
        if channels != 1 or sample_width != 2:
            raise MediaProcessingError("Expected mono PCM16 WAV after conversion")

        core_frames = max(1, int(round(sample_rate * segment_length_sec)))
        overlap_frames = int(round(sample_rate * overlap_sec))
        for core_start_frame in range(0, total_frames, core_frames):
            core_end_frame = min(total_frames, core_start_frame + core_frames)
            input_start_frame = max(0, core_start_frame - overlap_frames)
            input_end_frame = min(total_frames, core_end_frame + overlap_frames)
            source.setpos(input_start_frame)
            pcm = source.readframes(input_end_frame - input_start_frame)
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            yield WavWindow(
                audio=audio,
                input_offset=input_start_frame / float(sample_rate),
                input_duration=audio.size / float(sample_rate),
                core_start=(core_start_frame - input_start_frame) / float(sample_rate),
                core_end=(core_end_frame - input_start_frame) / float(sample_rate),
                is_last=core_end_frame == total_frames,
            )


def iter_wav_chunks(
    wav_path: str | Path,
    segment_length_sec: float,
) -> Iterator[tuple[np.ndarray, float, float]]:
    """Yield non-overlapping audio chunks (compatibility wrapper)."""
    for window in iter_wav_windows(wav_path, segment_length_sec):
        yield window.audio, window.input_offset, window.input_duration


def select_core_token_timestamps(
    timestamps: list[dict[str, Any]],
    *,
    core_start: float,
    core_end: float,
    is_last: bool,
) -> list[dict[str, Any]]:
    """Keep whole decoded words whose emission midpoint belongs to this core."""
    words: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for item in timestamps:
        token = str(item.get("token", ""))
        if current and token[:1].isspace():
            words.append(current)
            current = []
        if token:
            current.append(item)
    if current:
        words.append(current)

    selected: list[dict[str, Any]] = []
    for word in words:
        start = min(float(item.get("start", 0.0)) for item in word)
        end = max(float(item.get("end", start)) for item in word)
        midpoint = (start + end) / 2.0
        # Final RNNT emissions can extend slightly beyond physical audio due to
        # decoder lookahead; retain every final-window word after its core start.
        in_core = midpoint >= core_start and (is_last or midpoint < core_end)
        if in_core:
            selected.extend(word)
    return selected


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

        _patch_pyannote_huggingface_hub()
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
        _patch_pyannote_huggingface_hub()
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

    embedding_array = np.vstack(embeddings)
    if len(embeddings) < 5:
        from sklearn.cluster import AgglomerativeClustering

        return AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=0.35,
            metric="cosine",
            linkage="average",
        ).fit_predict(embedding_array).tolist()

    import hdbscan

    min_cluster_size = max(2, min(5, len(embeddings) // 3))
    labels = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min(2, min_cluster_size - 1),
        metric="euclidean",
        cluster_selection_method="eom",
    ).fit_predict(embedding_array)
    return labels.tolist()


def knn_fill_noise_labels(
    embeddings: list[np.ndarray],
    labels: list[int],
    *,
    min_cosine_similarity: float = 0.65,
) -> list[int]:
    """Assign HDBSCAN noise only when it is close to a cluster centroid."""
    if not embeddings:
        return []

    embedding_array = np.vstack(embeddings)
    label_array = np.asarray(labels)
    cluster_ids = sorted(set(label_array.tolist()) - {-1})
    noise_indices = np.where(label_array == -1)[0]
    if not cluster_ids or noise_indices.size == 0:
        return label_array.tolist()

    centroids: dict[int, np.ndarray] = {}
    for cluster_id in cluster_ids:
        centroid = embedding_array[label_array == cluster_id].mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroids[cluster_id] = centroid / norm if norm > 0 else centroid

    result = label_array.copy()
    for index in noise_indices:
        vector = embedding_array[index]
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        similarities = {
            cluster_id: float(np.dot(vector, centroid))
            for cluster_id, centroid in centroids.items()
        }
        best_cluster = max(similarities, key=similarities.get)
        if similarities[best_cluster] >= min_cosine_similarity:
            result[index] = best_cluster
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

    embedding_array = np.vstack(embeddings)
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
            "model": "o4-mini",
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
        chunk_overlap_sec: float = 2,
        language: str = "en-US",
        lock_timeout_sec: float = 30,
        media_timeout_sec: float = 3600,
        max_new_tokens: int = 4096,
    ) -> None:
        self.worker = worker
        self.segment_length_sec = segment_length_sec
        self.chunk_overlap_sec = chunk_overlap_sec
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

        overlap = min(self.chunk_overlap_sec, segment_length_sec / 2.0)
        for window in iter_wav_windows(wav_path, segment_length_sec, overlap):
            inputs = processor(
                window.audio,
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

            durations = getattr(output, "durations", None)
            if durations is not None:
                _, timestamp_batches = processor.decode(
                    output.sequences,
                    durations=durations,
                    skip_special_tokens=True,
                )
                all_timestamps = timestamp_batches[0] if timestamp_batches else []
                token_timestamps = select_core_token_timestamps(
                    all_timestamps,
                    core_start=window.core_start,
                    core_end=window.core_end,
                    is_last=window.is_last,
                )
                text = "".join(
                    str(item.get("token", "")) for item in token_timestamps
                ).strip()
                chunk_segments = token_timestamps_to_segments(
                    token_timestamps,
                    absolute_offset=window.input_offset,
                    audio_duration=window.input_duration,
                )
            else:
                decoded = processor.decode(
                    output.sequences, skip_special_tokens=True
                )
                text = decoded[0] if isinstance(decoded, list) else str(decoded)
                text = text.strip()
                chunk_segments = [
                    {
                        "start": window.input_offset + window.core_start,
                        "end": window.input_offset + window.core_end,
                        "text": text,
                    }
                ] if text else []

            if text:
                transcripts.append(text)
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
        plot_embeddings: bool = False,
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
                if plot_embeddings and embeddings:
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


class ParakeetProxyBatchService:
    """Route batch work to an internal Parakeet worker under the GPU lease."""

    model_name = "nvidia/parakeet-tdt-0.6b-v2"

    def __init__(
        self,
        worker: Any,
        backend_url: str,
        *,
        lock_timeout_sec: float = 30,
        request_timeout_sec: float = 3600,
    ) -> None:
        self.worker = worker
        self.backend_url = backend_url.rstrip("/")
        self.lock_timeout_sec = lock_timeout_sec
        self.request_timeout_sec = request_timeout_sec

    @staticmethod
    def _validate_language(language: str | None) -> None:
        if language and language.lower() not in {
            "en",
            "en-us",
            "en-gb",
            "english",
        }:
            raise ValueError("The Parakeet batch model supports English only")

    def _post(
        self,
        endpoint: str,
        input_path: str | Path,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import requests

        path = Path(input_path)
        try:
            with self.worker.inference_lease(self.lock_timeout_sec):
                with path.open("rb") as source:
                    response = requests.post(
                        f"{self.backend_url}{endpoint}",
                        params=params,
                        files={"audio_file": (path.name, source)},
                        timeout=self.request_timeout_sec,
                    )
        except requests.RequestException as exc:
            raise RuntimeError(f"Parakeet batch backend unavailable: {exc}") from exc

        try:
            payload = response.json()
        except ValueError:
            payload = {"detail": response.text.strip() or "invalid backend response"}
        if response.status_code == 503:
            raise InferenceBusyError(str(payload.get("detail", "Parakeet worker is busy")))
        if response.status_code == 400:
            raise ValueError(str(payload.get("detail", "Invalid batch request")))
        if not response.ok:
            raise RuntimeError(
                f"Parakeet batch backend returned HTTP {response.status_code}: "
                f"{payload.get('detail', payload)}"
            )
        if not isinstance(payload, dict):
            raise RuntimeError("Parakeet batch backend returned invalid JSON")
        return payload

    def backend_health(self) -> dict[str, Any]:
        import requests

        try:
            response = requests.get(f"{self.backend_url}/health", timeout=1)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                return payload
        except (requests.RequestException, ValueError):
            pass
        return {"status": "unavailable", "model": self.model_name}

    @staticmethod
    def _common_params(segment_length_sec: float | None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if segment_length_sec is not None:
            params["segment_length_sec"] = segment_length_sec
        return params

    def transcribe(
        self,
        input_path: str | Path,
        *,
        language: str | None = None,
        segment_length_sec: float | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        self._validate_language(language)
        payload = self._post(
            "/transcribe_timestamps",
            input_path,
            params=self._common_params(segment_length_sec),
        )
        return str(payload.get("transcription", "")), list(payload.get("segments", []))

    def transcribe_diarize(
        self,
        input_path: str | Path,
        *,
        language: str | None = None,
        segment_length_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_language(language)
        payload = self._post(
            "/transcribe_diarize",
            input_path,
            params=self._common_params(segment_length_sec),
        )
        return list(payload.get("segments", []))

    def transcribe_cluster(
        self,
        input_path: str | Path,
        *,
        model_type: str = "ecapa",
        name_labels: bool = False,
        plot_embeddings: bool = False,
        language: str | None = None,
        segment_length_sec: float | None = None,
    ) -> dict[str, Any]:
        self._validate_language(language)
        params = self._common_params(segment_length_sec)
        params.update(
            {
                "model": model_type,
                "name_labels": str(name_labels).lower(),
                "plot_embeddings": str(plot_embeddings).lower(),
            }
        )
        return self._post("/transcribe_cluster", input_path, params=params)


def create_app(service: Any) -> Any:
    """Create the public HTTP API around a local or proxied batch service."""
    app = FastAPI(title="Hybrid Nemotron and Parakeet ASR", version="1.0")

    async def protected_to_thread(callback: Callable[..., Any], *args: Any) -> Any:
        task = asyncio.create_task(asyncio.to_thread(callback, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Keep upload/temp-file lifetime valid until non-cancellable native
            # work (ffmpeg, CUDA, pyannote) actually finishes.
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
        batch_health = (
            await protected_to_thread(service.backend_health)
            if hasattr(service, "backend_health")
            else {
                "status": "ok",
                "model": getattr(service, "model_name", service.worker.args.model),
            }
        )
        return {
            "status": "ok" if batch_health.get("status") == "ok" else "degraded",
            "model": service.worker.args.model,
            "stream_model": service.worker.args.model,
            "batch_model": batch_health.get(
                "model", getattr(service, "model_name", service.worker.args.model)
            ),
            "batch_backend": batch_health.get("status", "unknown"),
            "device": str(service.worker.model.device),
            "stream_active": service.worker.active_id is not None,
            "inference_busy": service.worker.inference_busy,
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
        plot_embeddings: bool = Query(False),
        language: str | None = Query(None),
        segment_length_sec: float | None = Query(None, gt=0, le=600),
    ) -> dict[str, Any]:
        return await run_upload(
            audio_file,
            lambda path: service.transcribe_cluster(
                path,
                model_type=model,
                name_labels=name_labels,
                plot_embeddings=plot_embeddings,
                language=language,
                segment_length_sec=segment_length_sec,
            ),
        )

    return app
