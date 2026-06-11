# StudyCompanion

Local tools for extracting course audio, capturing system audio, transcribing it with Whisper, and optionally summarizing, translating, or cleaning subtitle output.

![StudyCompanion Interface](screenshot_streamlit.png)
*Screenshot: StudyCompanion Streamlit interface running on localhost*

## Features

- 🎥 **Course Audio Extraction**: Capture protected course audio from video platforms (e.g., Xiaoeknow)
- 🎙️ **Live Audio Transcription**: Real-time transcription from system audio or microphone
- 🤖 **AI-Powered Summarization**: Generate detailed study notes using local LM Studio
- 📚 **Batch Processing**: Process multiple courses from an Excel workbook
- 🔍 **Further Reading**: Automatically search and append relevant online references
- 🔒 **Privacy First**: All processing happens locally - no cloud APIs needed

## Overview

The codebase currently contains three main workflows:

- **`app.py`**: A Streamlit UI with two modes: course URL audio extraction/transcription/summary, and live input-device transcription.
- **`live_translate.py`**: Segment system audio with `ffmpeg`, run Whisper locally or via HTTP/CLI, and optionally post-process with LM Studio.
- **`whisper_http_server.py`**: A local OpenAI-style audio API backed by `openai-whisper`.

This project is oriented around macOS loopback audio setups such as BlackHole or Loopback.

## Repository Layout

### Main Scripts

- **`app.py`**: Streamlit interface for course URL summaries and live transcription from an input device.
- **`live_translate.py`**: Terminal-oriented live subtitle pipeline.
- **`run_live.sh`**: Bootstrap script that creates `.venv`, installs dependencies, and runs `live_translate.py`.
- **`whisper_http_server.py`**: FastAPI server exposing `/v1/audio/transcriptions` and `/v1/audio/translations`.

### Helper Scripts

- **`extract_xiaoeknow_audio.py`**: Standalone script for manually extracting one Xiaoeknow HLS stream.
  
  **Usage**:
  ```bash
  # Using environment variable from .env
  python extract_xiaoeknow_audio.py
  
  # Or pass URL as command line argument
  python extract_xiaoeknow_audio.py "https://your-video-url" output_audio.wav
  ```

- **`auto_process_workbook.py`**: Automatic workbook processor with timeout handling and retry logic.
- **`resume_workbook.py`**: Resume workbook processing from where it failed.
- **`whisper_blackhole_cli.py`**: Continuous device transcription loop using `faster-whisper`.
- **`debug_audio_cli.py`**: List devices and test a single recording/transcription.
- **`download_whisper_model.py`**: Pre-download a `faster-whisper` model for local use.
- **`record_chunks.sh`**: Raw `ffmpeg` segment recorder without Whisper.

## Requirements

### System Dependencies

- Python 3.10+
- `ffmpeg` (for audio processing)
- A virtual audio input device if you want system-audio capture on macOS (e.g., BlackHole)
- Playwright browser binaries for course page capture
- LM Studio (for AI summarization features)

### Python Dependencies

All Python dependencies are listed in `requirements.txt`.

## Setup

### 1. Environment Configuration

Copy the example environment file and configure your credentials:

```bash
cp .env.example .env
```

Edit `.env` and add your credentials:

- **HF_TOKEN**: Your Hugging Face token (get it from https://huggingface.co/settings/tokens)
- **XIAOEKNOW_VIDEO_URL**: Your course video URL (optional, can be passed as command line argument)
- **LMSTUDIO_URL**: LM Studio server URL (defaults to http://localhost:1234/v1)

**⚠️ Important**: Never commit the `.env` file to git - it's already in `.gitignore`.

### 2. Install Dependencies

**Recommended: Conda setup**

```bash
conda activate agentenv
pip install -r requirements.txt
playwright install
```

**Alternative: Virtualenv setup**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
playwright install
```

### 3. Pre-download Whisper Model (Optional)

If you plan to use the Streamlit UI or the `faster-whisper` scripts heavily:

```bash
python download_whisper_model.py --model tiny
```

## Find Your Audio Device

### For `sounddevice`-based scripts:

```bash
python debug_audio_cli.py --list
```

### For `ffmpeg` avfoundation device strings on macOS:

```bash
ffmpeg -f avfoundation -list_devices true -i ""
```

Typical BlackHole capture values look like `:0` or `:1`, depending on your machine.

## Usage

### 1. Streamlit UI (Recommended)

Start the web interface:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

#### Course Workspace Tab

The main interface for processing course videos:

1. **Workbook Mode** (Recommended for batch processing):
   - Keep `dba_study.xlsx` in the project root with columns: `topic_name`, `video_url`, `course_name`, `viewed`, and `download`.
   - The workbook queue processes rows where `viewed=Y` and `download` is empty, one row at a time.
   - Start LM Studio locally with your selected chat model.
   - Click `Run Workbook Queue`.
   - For each fresh row, use the Chromium window to log in if needed and play the video.
   - Watch the progress bar and log while the runner captures media, extracts audio, transcribes, summarizes, and appends further-reading references.

2. **Manual URL Capture**:
   - Paste course URLs directly (one per line)
   - Configure number of pages and parallel workers
   - Useful for one-off captures or testing

3. **Resume from Existing Audio**:
   - Continue processing from previously captured audio files
   - Regenerate summaries with different prompts
   - Skip the browser capture step

#### Key Features:

- **Progress Persistence**: Progress is saved to `outputs/course_progress.json`, so browser refreshes show the latest status
- **Safe Stopping**: Use `Stop After Current Step` to stop safely at the next checkpoint
- **Resume Support**: Re-run the queue to resume incomplete rows from existing audio/transcript files
- **Automatic Reference Search**: Appends relevant online resources via DuckDuckGo search
- **Model Selection**: Choose between MLX Whisper (Apple Silicon) or faster-whisper backends
- **Custom Prompts**: Customize the summarization prompt with `{transcript}` placeholder

#### Live Transcription Tab

Real-time audio transcription:

1. Select your loopback or microphone input device
2. Click `Start Listening`
3. Watch the transcription stream in the browser

**Note**: Uses `faster-whisper` locally on CPU with the `tiny` model for quick response.

### 2. Live Terminal Subtitles

Fastest way to start the main pipeline:

```bash
./run_live.sh
```

**Useful environment variables:**

```bash
DEVICE=:1
SEGMENT_SECONDS=3
FFMPEG_VOLUME_GAIN=3.0
WHISPER_LOCAL_MODEL=small
USE_LMSTUDIO=1
LMSTUDIO_URL=http://localhost:1234/v1
LMSTUDIO_MODEL=mistralai/ministral-3-3b
```

**Direct execution:**

```bash
python live_translate.py --device :1 --segment-seconds 3
```

**Examples:**

```bash
# Whisper translates directly to English, no LM Studio
python live_translate.py --device :1 --segment-seconds 3 --no-lmstudio

# Whisper transcribes source language only, LM Studio does the translation
python live_translate.py --device :1 --segment-seconds 3 --no-whisper-translate
```

Output is printed to stdout one subtitle line at a time. Latency logs are written under `logs/`.

### 3. Debug One-Shot Recording

```bash
python debug_audio_cli.py --device 3 --seconds 5 --lang en
```

### 4. Continuous Device Transcription

```bash
python whisper_blackhole_cli.py --device 3 --chunk-seconds 10 --lang auto
```

Press `q` then Enter to stop.

### 5. Local Whisper HTTP Server

**Start the server:**

```bash
python whisper_http_server.py
```

Default endpoint: `http://localhost:9000/v1/audio/transcriptions`

**Switch `live_translate.py` to HTTP mode:**

```bash
WHISPER_MODE=http WHISPER_URL=http://localhost:9000/v1/audio/transcriptions python live_translate.py --device :1
```

## Configuration

### Transcription Backends

- **MLX Whisper** (Default for Course Workspace): Optimized for Apple Silicon Macs
  - Model: `mlx-community/whisper-large-v3-turbo`
  - Fast and efficient on M1/M2/M3 chips
  
- **faster-whisper**: CPU/GPU compatible, used for Live Capture
  - Available models: `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`

### LM Studio Setup

1. Download and install [LM Studio](https://lmstudio.ai/)
2. Load a chat model (recommended: 7B-13B parameter models)
3. Start the local server (default: `http://localhost:1234`)
4. The app will auto-detect the loaded model

### Summary Prompt Customization

The default prompt generates:
- Big Picture Summary (5-8 bullets)
- Detailed section notes with examples
- Key terms and definitions
- Self-quiz questions
- Key Takeaways
- Further Reading topics

You can customize this in the Streamlit UI under the "Summary Prompt" tab.

## Output Files

All generated files are saved to the `outputs/` directory:

- **`.wav`**: Extracted audio (16kHz mono, Whisper-friendly format)
- **`.txt`**: Transcribed text
- **`.summary.md`**: Detailed study notes in Markdown format
- **`.ffmpeg.attempt*.log`**: FFmpeg extraction logs for debugging

**Note**: The `outputs/` folder is ignored by git to protect your data.

## Notes and Caveats

- `live_translate.py` uses `openai-whisper`
- `app.py` uses MLX Whisper by default for course summaries
- `debug_audio_cli.py`, `whisper_blackhole_cli.py`, `download_whisper_model.py`, and the Streamlit Live Capture tab use `faster-whisper`
- `run_live.sh` removes old `segments/chunk_*.wav` files before starting
- The project assumes local, on-device audio processing rather than cloud APIs
- **Security**: All credentials are stored in `.env` file which is ignored by git. Never commit this file or share it publicly.

## Environment Variables Reference

All sensitive configuration should be stored in `.env` file:

| Variable | Description | Required | Default |
|----------|-------------|----------|---------|
| `HF_TOKEN` | Hugging Face API token | Yes | - |
| `HUGGINGFACE_HUB_TOKEN` | Alternative HF token variable | Yes | - |
| `XIAOEKNOW_VIDEO_URL` | Default video URL for extraction | No | - |
| `LMSTUDIO_URL` | LM Studio server URL | No | `http://localhost:1234/v1` |
| `LMSTUDIO_MODEL` | Specific LM Studio model to use | No | (uses loaded model) |
| `MLX_WHISPER_MODEL` | MLX Whisper model identifier | No | `mlx-community/whisper-large-v3-turbo` |

## Troubleshooting

### "No .m3u8 stream was captured"
- Ensure you're logged into the course platform
- Click play on the video before the timeout
- Check that video playback actually starts

### "LM Studio is not reachable"
- Verify LM Studio is running
- Check that the local server is enabled in LM Studio settings
- Confirm the URL matches (default: `http://localhost:1234/v1`)
- Ensure a model is loaded in LM Studio

### "FFmpeg extraction failed"
- Check the FFmpeg log file path shown in the UI
- Verify `ffmpeg` is installed: `ffmpeg -version`
- Some streams may require active login cookies

### "Whisper model download fails"
- Set `HF_TOKEN` in your `.env` file
- Check internet connection for first-time model download
- Verify disk space for model storage

## Security Best Practices

1. ✅ Always use `.env` for credentials
2. ✅ Never commit `.env` to git
3. ✅ Don't share `.env` files via chat/email
4. ✅ Use `.env.example` as a template for team members
5. ✅ Keep `outputs/` directory local (already in `.gitignore`)

## License

This project is for personal educational use. Respect course platform terms of service and only capture content you have legal access to.

## Contributing

1. Fork the repository
2. Create your feature branch
3. Ensure `.env` is not committed
4. Submit a pull request

---

**Made with ❤️ for learners who want to study more effectively**
