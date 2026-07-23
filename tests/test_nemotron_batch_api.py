import contextlib
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from nemotron_batch_api import (
    BatchService,
    ParakeetProxyBatchService,
    annotate_segments_with_speakers,
    cluster_embeddings,
    convert_media_to_wav,
    create_app,
    iter_wav_chunks,
    iter_wav_windows,
    join_consecutive_segments_by_speaker,
    knn_fill_noise_labels,
    select_core_token_timestamps,
    token_timestamps_to_segments,
)
from nemotron_stream_runner import StreamingAudioSource
from parakeet_batch_server import ParakeetBatchWorker


def write_wav(
    path: Path,
    *,
    seconds: float = 2.0,
    sample_rate: int = 8000,
    channels: int = 2,
) -> None:
    frame_count = int(seconds * sample_rate)
    time = np.arange(frame_count, dtype=np.float32) / sample_rate
    signal = (np.sin(2 * np.pi * 220 * time) * 12000).astype("<i2")
    samples = (
        np.column_stack([signal, signal // 2]).reshape(-1)
        if channels == 2
        else signal
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(samples.tobytes())


class FakeTurn:
    def __init__(self, start: float, end: float) -> None:
        self.start = start
        self.end = end


class FakeDiarization:
    def itertracks(self, *, yield_label: bool):
        assert yield_label
        yield FakeTurn(0.0, 1.4), None, "SPEAKER_00"
        yield FakeTurn(1.4, 3.0), None, "SPEAKER_01"


class FakeBatch(dict):
    def to(self, *_args, **_kwargs):
        return self


class FakeProcessor:
    feature_extractor = SimpleNamespace(sampling_rate=16000)

    def __call__(self, *_args, **_kwargs):
        return FakeBatch()

    def decode(self, _sequences, *, durations=None, **_kwargs):
        if durations is None:
            return ["hello world"]
        return ["hello world"], [
            [
                {"token": "hello", "start": 0.1, "end": 0.4},
                {"token": " world", "start": 0.5, "end": 0.9},
            ]
        ]


class FakeModel:
    device = "cpu"
    dtype = "float32"

    def generate(self, **_kwargs):
        return SimpleNamespace(sequences=[1], durations=[1])


class FakeWorker:
    def __init__(self) -> None:
        self.batch_processor = FakeProcessor()
        self.model = FakeModel()
        self.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        self.args = SimpleNamespace(model="fake-nemotron")
        self.active_id = None
        self.inference_busy = False
        self.lease_count = 0

    @contextlib.contextmanager
    def inference_lease(self, _timeout):
        self.lease_count += 1
        yield


class MediaTests(unittest.TestCase):
    def test_ffmpeg_normalizes_and_chunks_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "stereo-8k.wav"
            normalized = Path(directory) / "normalized.wav"
            write_wav(source)
            convert_media_to_wav(source, normalized)

            with wave.open(str(normalized), "rb") as result:
                self.assertEqual(result.getnchannels(), 1)
                self.assertEqual(result.getsampwidth(), 2)
                self.assertEqual(result.getframerate(), 16000)

            chunks = list(iter_wav_chunks(normalized, 0.75))
            self.assertEqual(len(chunks), 3)
            self.assertAlmostEqual(chunks[0][1], 0.0)
            self.assertAlmostEqual(chunks[1][1], 0.75)
            self.assertAlmostEqual(chunks[2][2], 0.5, places=2)

            windows = list(iter_wav_windows(normalized, 1.0, 0.25))
            self.assertEqual(len(windows), 2)
            self.assertAlmostEqual(windows[0].input_duration, 1.25)
            self.assertAlmostEqual(windows[1].input_offset, 0.75)
            self.assertAlmostEqual(windows[1].core_start, 0.25)

    def test_overlap_core_keeps_whole_boundary_words(self):
        timestamps = [
            {"token": "before", "start": 0.1, "end": 0.2},
            {"token": " crossing", "start": 0.4, "end": 0.8},
            {"token": " after", "start": 1.6, "end": 1.8},
        ]
        selected = select_core_token_timestamps(
            timestamps,
            core_start=0.5,
            core_end=1.5,
            is_last=False,
        )
        self.assertEqual("".join(item["token"] for item in selected).strip(), "crossing")
        final_selected = select_core_token_timestamps(
            timestamps,
            core_start=0.5,
            core_end=1.5,
            is_last=True,
        )
        self.assertEqual(
            "".join(item["token"] for item in final_selected).strip(),
            "crossing after",
        )

    def test_token_timestamps_group_on_silence_and_punctuation(self):
        timestamps = [
            {"token": "Hello", "start": 0.2, "end": 0.3},
            {"token": " world.", "start": 0.4, "end": 0.5},
            {"token": " Again", "start": 1.5, "end": 1.7},
            {"token": " now", "start": 1.8, "end": 2.2},
        ]
        segments = token_timestamps_to_segments(
            timestamps,
            absolute_offset=10,
            audio_duration=2.0,
        )
        self.assertEqual([item["text"] for item in segments], ["Hello world.", "Again now"])
        self.assertEqual(segments[0]["start"], 10.2)
        self.assertEqual(segments[-1]["end"], 12.0)


class SpeakerTests(unittest.TestCase):
    def test_diarization_annotation_and_join(self):
        asr = [
            {"start": 0.1, "end": 1.0, "text": "one"},
            {"start": 1.0, "end": 1.3, "text": "two"},
            {"start": 1.5, "end": 2.0, "text": "three"},
        ]
        annotated = annotate_segments_with_speakers(asr, FakeDiarization())
        joined = join_consecutive_segments_by_speaker(annotated)
        self.assertEqual([item["speaker"] for item in joined], ["SPEAKER_00", "SPEAKER_01"])
        self.assertEqual(joined[0]["text"], "one two")
        self.assertEqual(len(joined[0]["segments"]), 2)

    def test_cluster_empty_single_and_small_input(self):
        self.assertEqual(cluster_embeddings([]), [])
        self.assertEqual(cluster_embeddings([np.ones(3)]), [0])
        labels = cluster_embeddings(
            [np.array([1.0, 0.0]), np.array([0.99, 0.01]), np.array([-1.0, 0.0])]
        )
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])

    def test_distant_hdbscan_noise_remains_unknown(self):
        embeddings = [np.array([1.0, 0.0]), np.array([-1.0, 0.0])]
        self.assertEqual(knn_fill_noise_labels(embeddings, [0, -1]), [0, -1])
        close = [np.array([1.0, 0.0]), np.array([0.9, 0.1])]
        self.assertEqual(knn_fill_noise_labels(close, [0, -1]), [0, 0])


class StreamingSourceTests(unittest.TestCase):
    def test_consumed_audio_is_discarded_and_cancel_is_distinct(self):
        source = StreamingAudioSource(queue_capacity=4)
        maximum_buffer = 0
        chunk_samples = 320
        for index in range(100):
            pcm = np.full(chunk_samples, index, dtype="<i2").tobytes()
            source.add_pcm16(pcm)
            result = source.slice(
                index * chunk_samples,
                (index + 1) * chunk_samples,
                pad_final=False,
            )
            self.assertEqual(result.size, chunk_samples)
            maximum_buffer = max(maximum_buffer, source._audio.size)
        source.end()
        self.assertIsNone(
            source.slice(100 * chunk_samples, 101 * chunk_samples, pad_final=True)
        )
        self.assertLessEqual(maximum_buffer, chunk_samples * 2)
        self.assertEqual(source.sample_count, 100 * chunk_samples)

        cancelled = StreamingAudioSource()
        cancelled.cancel()
        self.assertTrue(cancelled.cancelled)


class BatchServiceTests(unittest.TestCase):
    def test_long_wav_is_transcribed_in_chunks_with_absolute_timestamps(self):
        worker = FakeWorker()
        service = BatchService(worker, segment_length_sec=1, chunk_overlap_sec=0)
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "normalized.wav"
            write_wav(wav_path, seconds=2.2, sample_rate=16000, channels=1)
            text, segments = service._transcribe_wav_locked(
                wav_path,
                language="en-US",
                segment_length_sec=1,
            )
        self.assertEqual(text, "hello world hello world hello world")
        self.assertEqual(len(segments), 3)
        self.assertAlmostEqual(segments[1]["start"], 1.1)
        self.assertAlmostEqual(segments[2]["end"], 2.2)


class FakeParakeetModel:
    def __init__(self):
        self.calls = 0

    def parameters(self):
        yield SimpleNamespace(device="cpu")

    def transcribe(self, _paths, *, timestamps):
        self.calls += 1
        self.last_timestamps = timestamps
        return [
            SimpleNamespace(
                text="hello world",
                timestamp={
                    "segment": [
                        {"start": 0.1, "end": 0.9, "segment": "hello world"}
                    ]
                },
            )
        ]


class ParakeetWorkerTests(unittest.TestCase):
    def test_disk_backed_chunks_have_absolute_timestamps(self):
        model = FakeParakeetModel()
        worker = ParakeetBatchWorker(
            model=model,
            segment_length_sec=1,
            chunk_overlap_sec=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "audio.wav"
            write_wav(wav_path, seconds=2.2, sample_rate=16000, channels=1)
            text, segments = worker._transcribe_wav_locked(
                wav_path,
                segment_length_sec=1,
            )
        self.assertEqual(model.calls, 3)
        self.assertTrue(model.last_timestamps)
        self.assertEqual(text, "hello world hello world hello world")
        self.assertAlmostEqual(segments[1]["start"], 1.1)
        self.assertAlmostEqual(segments[-1]["end"], 2.2)


class ProxyResponse:
    ok = True
    status_code = 200
    text = ""

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class ProxyServiceTests(unittest.TestCase):
    def test_parakeet_proxy_holds_nemotron_gpu_lease(self):
        worker = FakeWorker()
        service = ParakeetProxyBatchService(worker, "http://127.0.0.1:5003")
        with tempfile.TemporaryDirectory() as directory:
            media = Path(directory) / "sample.wav"
            media.write_bytes(b"media")
            response = ProxyResponse(
                {
                    "transcription": "from parakeet",
                    "segments": [{"start": 0, "end": 1, "text": "from parakeet"}],
                }
            )
            with patch("requests.post", return_value=response) as request:
                text, segments = service.transcribe(media, language="en-US")
        self.assertEqual(text, "from parakeet")
        self.assertEqual(segments[0]["text"], "from parakeet")
        self.assertEqual(worker.lease_count, 1)
        self.assertTrue(request.call_args.args[0].endswith("/transcribe_timestamps"))

    def test_parakeet_proxy_rejects_non_english_language(self):
        service = ParakeetProxyBatchService(FakeWorker(), "http://127.0.0.1:5003")
        with self.assertRaisesRegex(ValueError, "English only"):
            service.transcribe("unused.wav", language="fr-FR")


class HttpContractTests(unittest.TestCase):
    def test_upload_contracts(self):
        worker = FakeWorker()

        class FakeService:
            def __init__(self):
                self.worker = worker

            def transcribe(self, path, **_kwargs):
                self.saved = Path(path).read_bytes()
                return "test transcript", [
                    {"start": 0.0, "end": 1.0, "text": "test transcript"}
                ]

            def transcribe_diarize(self, _path, **_kwargs):
                return [{"speaker": "SPEAKER_00", "text": "test"}]

            def transcribe_cluster(self, _path, **_kwargs):
                return {"segments": [{"speaker": "speaker_1", "text": "test"}]}

        service = FakeService()
        client = TestClient(create_app(service))
        files = {"audio_file": ("sample.mp3", b"media", "audio/mpeg")}

        response = client.post("/transcribe", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"transcription": "test transcript"})
        self.assertEqual(service.saved, b"media")

        response = client.post("/transcribe_timestamps", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertIn("segments", response.json())

        response = client.post("/transcribe_diarize", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["segments"][0]["speaker"], "SPEAKER_00")

        response = client.post("/transcribe_cluster?model=ecapa", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["segments"][0]["speaker"], "speaker_1")

        self.assertEqual(client.post("/transcribe").status_code, 422)
        self.assertEqual(
            client.post("/transcribe_cluster?model=invalid", files=files).status_code,
            422,
        )


if __name__ == "__main__":
    unittest.main()
