# StudyCompanion

Local tools for capturing system audio, transcribing it with Whisper, and optionally translating or cleaning subtitle output in real time.

The codebase currently contains three main workflows:

- `live_translate.py`: segment system audio with `ffmpeg`, run Whisper locally or via HTTP/CLI, and optionally post-process with LM Studio.
- `app.py`: a small Streamlit UI that records from a selected input device and shows live Whisper transcription.
- `whisper_http_server.py`: a local OpenAI-style audio API backed by `openai-whisper`.

This project is oriented around macOS loopback audio setups such as BlackHole or Loopback.

## Repository layout

- `app.py`: Streamlit interface for live transcription from an input device.
- `live_translate.py`: terminal-oriented live subtitle pipeline.
- `run_live.sh`: bootstrap script that creates `.venv`, installs dependencies, and runs `live_translate.py`.
- `whisper_http_server.py`: FastAPI server exposing `/v1/audio/transcriptions` and `/v1/audio/translations`.
- `whisper_blackhole_cli.py`: continuous device transcription loop using `faster-whisper`.
- `debug_audio_cli.py`: list devices and test a single recording/transcription.
- `download_whisper_model.py`: pre-download a `faster-whisper` model for local use.
- `record_chunks.sh`: raw `ffmpeg` segment recorder without Whisper.

## Requirements

System dependencies:

- Python 3.10+
- `ffmpeg`
- A virtual audio input device if you want system-audio capture on macOS, for example BlackHole

Python dependencies are listed in `requirements.txt`.

## Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you plan to use the Streamlit UI or the `faster-whisper` scripts heavily, you can pre-download a model:

```bash
python download_whisper_model.py --model tiny
```

## Find your audio device

For `sounddevice`-based scripts:

```bash
python debug_audio_cli.py --list
```

For `ffmpeg` avfoundation device strings on macOS:

```bash
ffmpeg -f avfoundation -list_devices true -i ""
```

Typical BlackHole capture values look like `:0` or `:1`, depending on your machine.

## Usage

### 1. Live terminal subtitles

Fastest way to start the main pipeline:

```bash
./run_live.sh
```

Useful environment variables:

```bash
DEVICE=:1
SEGMENT_SECONDS=3
FFMPEG_VOLUME_GAIN=3.0
WHISPER_LOCAL_MODEL=small
USE_LMSTUDIO=1
LMSTUDIO_URL=http://localhost:1234/v1
LMSTUDIO_MODEL=mistralai/ministral-3-3b
```

You can also run the script directly:

```bash
python live_translate.py --device :1 --segment-seconds 3
```

Examples:

```bash
# Whisper translates directly to English, no LM Studio
python live_translate.py --device :1 --segment-seconds 3 --no-lmstudio

# Whisper transcribes source language only, LM Studio does the translation
python live_translate.py --device :1 --segment-seconds 3 --no-whisper-translate
```

Output is printed to stdout one subtitle line at a time. Latency logs are written under `logs/`.

### 2. Streamlit UI

```bash
streamlit run app.py
```

Then:

1. Select your loopback or microphone input device.
2. Click `Start Listening`.
3. Watch the transcription stream in the browser.

Notes:

- `app.py` currently uses `faster-whisper` locally on CPU with the `tiny` model.
- The UI text mentions French, but the active transcription call is currently forced to `language="en"` in code.

### 3. Debug one-shot recording

```bash
python debug_audio_cli.py --device 3 --seconds 5 --lang en
```

### 4. Continuous device transcription

```bash
python whisper_blackhole_cli.py --device 3 --chunk-seconds 10 --lang auto
```

Press `q` then Enter to stop.

### 5. Local Whisper HTTP server

Start the server:

```bash
python whisper_http_server.py
```

Default endpoint:

- `http://localhost:9000/v1/audio/transcriptions`

Switch `live_translate.py` to HTTP mode:

```bash
WHISPER_MODE=http WHISPER_URL=http://localhost:9000/v1/audio/transcriptions python live_translate.py --device :1
```

## Notes and caveats

- `live_translate.py` uses `openai-whisper`.
- `app.py`, `debug_audio_cli.py`, `whisper_blackhole_cli.py`, and `download_whisper_model.py` use `faster-whisper`.
- `run_live.sh` removes old `segments/chunk_*.wav` files before starting.
- The project assumes local, on-device audio processing rather than cloud APIs.

## Next cleanup worth doing

- Split dependencies for the Streamlit app vs. the terminal pipeline if you want lighter installs.
- Normalize language defaults and naming in `app.py` so the UI matches actual behavior.
- Add a small `.env.example` if LM Studio or custom Whisper endpoints are part of the regular workflow.
