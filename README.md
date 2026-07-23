# Nemotron and Parakeet Audio Transcription

This project provides NVIDIA Nemotron 3.5 true-streaming ASR and a legacy NeMo Parakeet server. The Nemotron process keeps one Hugging Face RNNT model loaded and shares it between a low-latency TCP stream and a FastAPI batch API.

## Nemotron features

* Native cache-aware streaming over JSONL TCP (`5002` by default).
* HTTP uploads for audio or video through `/transcribe`.
* Automatic ffmpeg extraction, mono conversion, and 16 kHz resampling.
* Disk-backed chunk processing for long media; the default chunk length is 60 seconds.
* RNNT token-derived absolute timestamps through `/transcribe_timestamps`.
* Pyannote diarization through `/transcribe_diarize`.
* ECAPA or Titanet speaker clustering through `/transcribe_cluster`.
* One exclusive GPU lease shared by streaming and batch work, preventing concurrent model corruption or GPU overcommit.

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

### Combined Nemotron server

```bash
python nemotron_stream_runner.py \
  --listen 0.0.0.0:5002 \
  --http-listen 0.0.0.0:5001 \
  --lookahead-tokens 0 \
  --segment-length 60 \
  --chunk-overlap 2
```

Inside `nix develop`, `start-nemotron` runs the same defaults and forwards additional arguments. Do not use multiple Uvicorn workers: each worker would load another model. One streaming or HTTP GPU job runs at a time; waiting HTTP jobs return `503` after `--batch-wait-timeout`.

HTTP uploads use multipart field `audio_file`:

```bash
curl -F 'audio_file=@recording.mp4' http://localhost:5001/transcribe
curl -F 'audio_file=@recording.wav' http://localhost:5001/transcribe_timestamps
curl -F 'audio_file=@meeting.mkv' http://localhost:5001/transcribe_diarize
curl -F 'audio_file=@meeting.wav' 'http://localhost:5001/transcribe_cluster?model=ecapa'
```

Optional query parameters are `language` and `segment_length_sec`. Long-file chunks include overlap and retain only whole words emitted inside each non-overlapping core, avoiding duplicated or cut boundary words. `/transcribe_cluster` also accepts `model=ecapa|titanet`, `name_labels=true`, and `plot_embeddings=true`. Diarization requires `HUGGINGFACE_ACCESS_TOKEN` or `HF_TOKEN`; label naming requires `OPENAI_API_KEY`.

The TCP protocol accepts JSONL `start`, base64 PCM16 `audio`, `end`, and `cancel` operations and emits `ready`, `started`, `partial`, `final`, and `error` events. Audio must be mono PCM16 at 16 kHz.

### Legacy Parakeet CLI

To transcribe a single audio or video file from the command line:

```bash
python parakeet.py [input_file_path]
```

Replace `[input_file_path]` with the path to your audio (WAV, MP3) or video (MP4, MKV, AVI, MOV, WMV, FLV) file.

You can also specify the segment length for processing using the `--segment_length` argument (default is 60 seconds), and enable verbose logging with `--verbose`:

```bash
python parakeet.py my_audio.mp3 --segment_length 30 --verbose
```

### Legacy Parakeet server

To run the transcription as a FastAPI web server, you can use the `start` script defined in `flake.nix`, which is the recommended method:

```bash
nix run .#parakeet
```

This will start the server on `http://0.0.0.0:5001` by default.

Alternatively, you can run the script directly:

```bash
python parakeet.py --server
```

By default, the server will run on `http://0.0.0.0:5000`. You can customize the host, port, segment length for POST requests, and verbosity:

```bash
python parakeet.py --server --host 127.0.0.1 --port 8000 --segment_length 45 --verbose
```

The server exposes two main endpoints:

#### 1. POST `/transcribe`

Accepts POST requests with an audio or video file in the `audio_file` form data field for batch transcription.

Example using `curl`:

```bash
curl -X POST -F "audio_file=@/path/to/your/input_file.mp4" http://127.0.0.1:5000/transcribe
```

Replace `.mp4` with the actual file extension of your audio or video file.

The server will return a JSON response containing the transcription:

```json
{
  "transcription": "Your transcribed text here."
}
```

If an error occurs, the response will contain an "error" field.

#### 2. WebSocket `/ws/transcribe`

Provides a WebSocket endpoint for real-time streaming transcription. This is ideal for applications that need to process audio as it is being recorded or streamed.

**How it Works:**

The client establishes a WebSocket connection to `ws://<host>:<port>/ws/transcribe`. It can pass `chunk_duration_ms` and `verbose` as query parameters. The client then streams audio chunks (16-bit, 16kHz, mono PCM). The server transcribes the audio, applying word stabilization and contextual punctuation, and sends back confirmed words in real-time.

### Client Script for Streaming (`client.py`)

A client script, `client.py`, is provided to demonstrate how to stream audio from a microphone to the WebSocket endpoint (`/ws/transcribe`).

**Prerequisites:**

The Nix environment provides all necessary dependencies. However, if you run the client outside of the managed environment, you may need to install `portaudio`:

* On Debian/Ubuntu: `sudo apt-get install portaudio19-dev`
* On macOS (using Homebrew): `brew install portaudio`

**Usage:**

1. Make sure the server is running (`nix run .#parakeet` or `python parakeet.py --server`).

2. Run the client script:

   ```bash
   python client.py
   ```

   The script will start recording from your default microphone and stream the audio to the server. It will print the transcribed words as they are received. The client automatically stops after 5 seconds of silence. The WebSocket URI is configurable and defaults to `ws://localhost:5000/ws/transcribe?chunk_duration_ms=250`.

## Project Structure

* `nemotron_stream_runner.py`: Persistent Nemotron model and native TCP streaming transport.
* `nemotron_batch_api.py`: Media conversion, chunked inference, timestamps, diarization, clustering, and HTTP routes.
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
* `nemo_toolkit['asr']` for legacy Parakeet and Titanet support
* `numpy`, `soundfile`, `pydub`, `websockets`, and `pyaudio`

System-level dependencies, including CUDA and FFmpeg, are handled by the Nix environment defined in `flake.nix`.

## Error Handling

The script includes basic error handling for cases like the audio file not being found or issues during audio processing. Error messages will be printed to the console in CLI mode or returned in the JSON response in Server mode.

## Cleanup

Temporary audio segment files created during processing are automatically removed.
