# Nemotron and Parakeet Audio Transcription

This project combines two specialized NVIDIA ASR models behind one service:

* **Nemotron 3.5 ASR 0.6B** provides low-latency, cache-aware TCP streaming.
* **Parakeet TDT 0.6B v2** provides higher-recall English batch transcription.

The models run in separate processes so their Python dependencies remain isolated. The public Nemotron process proxies HTTP uploads to an internal Parakeet worker while holding one exclusive cross-model GPU lease.

## Features

* Native Nemotron streaming over JSONL TCP (`5002` by default).
* One public HTTP API (`5001`) backed by Parakeet for `/transcribe`, `/transcribe_timestamps`, `/transcribe_diarize`, and `/transcribe_cluster`.
* Automatic ffmpeg extraction, mono conversion, and 16 kHz resampling.
* Disk-backed, overlapping long-file chunks with absolute Parakeet timestamps.
* Pyannote diarization and ECAPA or Titanet speaker clustering.
* Bounded concurrency: streaming and batch inference never execute on the GPU simultaneously.

## Getting Started

### Prerequisites

This project uses Nix for environment management. This simplifies the setup process by handling all dependencies, including CUDA, which is required for the NeMo model.

* **Nix:** Ensure you have Nix installed on your system. Refer to the [official Nix installation guide](https://nixos.org/download/) for instructions.
* **FFmpeg:** The Nix shell provides the necessary libraries, but if you encounter audio processing issues, ensure `ffmpeg` is available in your environment. The script includes a check to verify that `ffmpeg` is in your system's PATH.

### Installation & Setup

1. Clone the repository:

   ```bash
   git clone <repository_url>
   cd <repository_directory>
   ```

2. Enter the Nix development environment:

   ```bash
   nix develop
   ```

   This command sets up all required dependencies, including CUDA and Python. A Python virtual environment will be automatically created and activated using `uv`, and the project's dependencies from `pyproject.toml` will be installed.

## Usage

### Hybrid server

Start the internal Parakeet worker from its NeMo-capable environment:

```bash
<parakeet-venv>/bin/python parakeet_batch_server.py \
  --listen 127.0.0.1:5003 \
  --segment-length 60 \
  --chunk-overlap 2
```

Then start the public Nemotron service:

```bash
python nemotron_stream_runner.py \
  --listen 0.0.0.0:5002 \
  --http-listen 0.0.0.0:5001 \
  --batch-backend-url http://127.0.0.1:5003 \
  --lookahead-tokens 0
```

Do not use multiple Uvicorn workers: each worker would load another model. The public service holds the Nemotron inference lease for the complete proxied Parakeet request. Waiting jobs return `503` after `--batch-wait-timeout`.

HTTP uploads use multipart field `audio_file`:

```bash
curl -F 'audio_file=@recording.mp4' http://localhost:5001/transcribe
curl -F 'audio_file=@recording.wav' http://localhost:5001/transcribe_timestamps
curl -F 'audio_file=@meeting.mkv' http://localhost:5001/transcribe_diarize
curl -F 'audio_file=@meeting.wav' 'http://localhost:5001/transcribe_cluster?model=ecapa'
```

Optional query parameters are `language` and `segment_length_sec`; Parakeet accepts English language values only. Long-file chunks include overlap and retain only timestamp segments emitted inside each non-overlapping core. `/transcribe_cluster` also accepts `model=ecapa|titanet`, `name_labels=true`, and `plot_embeddings=true`. Diarization requires `HUGGINGFACE_ACCESS_TOKEN` or `HF_TOKEN`; label naming requires `OPENAI_API_KEY`.

The TCP protocol accepts JSONL `start`, base64 PCM16 `audio`, `end`, and `cancel` operations and emits `ready`, `started`, `partial`, `final`, and `error` events. Audio must be mono PCM16 at 16 kHz.

### Model environments

`parakeet.py` and `client.py` remain for reference. NeMo 2.3 requires Transformers 4.51–4.52, while Nemotron requires Transformers 5.13 or newer. The resolvable project environment therefore contains Nemotron dependencies; run `parakeet_batch_server.py` from a separately prepared NeMo environment.

## Project Structure

* `nemotron_stream_runner.py`: Persistent Nemotron model, native TCP streaming, and public HTTP gateway.
* `nemotron_batch_api.py`: Shared media/speaker utilities, local Nemotron batch fallback, and Parakeet proxy.
* `parakeet_batch_server.py`: Internal disk-backed Parakeet batch worker.
* `parakeet.py`: Legacy Parakeet CLI and FastAPI server.
* `client.py`: Legacy Parakeet WebSocket example client.
* `tests/`: Batch media, timestamp, speaker, and HTTP contract tests.
* `flake.nix`: Nix development environment and server apps.

## Dependencies

The main Python dependencies are managed via `pyproject.toml` and installed by `uv` within the Nix development shell:

* `torch` and the tested `transformers==5.14.1` for Nemotron
* `fastapi`, `uvicorn[standard]`, and `python-multipart` for HTTP uploads
* `pyannote.audio` for diarization and ECAPA embeddings
* `hdbscan` and `scikit-learn` for speaker clustering
* NeMo is intentionally installed in the separate Parakeet worker environment
* `numpy`, `soundfile`, `pydub`, `websockets`, and `pyaudio`

System-level dependencies, including CUDA and FFmpeg, are handled by the Nix environment defined in `flake.nix`.

## Error Handling

The script includes basic error handling for cases like the audio file not being found or issues during audio processing. Error messages will be printed to the console in CLI mode or returned in the JSON response in Server mode.

## Cleanup

Temporary audio segment files created during processing are automatically removed.
