#!/usr/bin/env python3
"""
Live translator using:
- BlackHole as the macOS audio input (via ffmpeg)
- Local Whisper by default, with optional HTTP or CLI execution modes
- An LM Studio server (OpenAI-compatible) for optional cleanup or translation

This script is intentionally simple and configurable via environment variables
so you can adapt it to your exact local endpoints.

Requirements:
- ffmpeg installed and BlackHole configured as an input device
- Python 3 with the `requests` library installed

Environment variables (all optional):
- WHISPER_MODE: one of "local" (default), "http", or "cli"
- WHISPER_URL: full URL for the Whisper endpoint that accepts file uploads.
  Example:
    http://localhost:9000/v1/audio/transcriptions
- WHISPER_MODEL: model name to send to an HTTP or CLI Whisper backend
- WHISPER_LOCAL_MODEL: local Python Whisper model name (default: "small")
- LMSTUDIO_URL: LM Studio base URL or full chat completions endpoint.
  Default: http://localhost:1234/v1
- LMSTUDIO_MODEL: model name as exposed by LM Studio
"""

import argparse
from collections import deque
from datetime import datetime
import os
import pathlib
import signal
import subprocess
import sys
import time
import warnings
from typing import Optional

import requests
import whisper


WHISPER_MODEL_INSTANCE = None
DEBUG = os.environ.get("LIVE_TRANSLATE_DEBUG", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
RECENT_TEXTS: deque[str] = deque()
RESULT_LOG_PATH: Optional[pathlib.Path] = None


def log(msg: str) -> None:
    """Debug logger. Kept off by default so stdout stays readable."""
    if DEBUG:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()


def err(msg: str) -> None:
    """Always-on stderr logger for real errors."""
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def get_context_line_count() -> int:
    raw = os.environ.get("TRANSLATION_CONTEXT_LINES", "2").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 2


def build_translation_prompt() -> Optional[str]:
    context_lines = [line for line in RECENT_TEXTS if line]
    parts = ["Translate into natural, concise English subtitles."]
    if context_lines:
        parts.append("Recent subtitle context:")
        parts.extend(context_lines)
    return "\n".join(parts)


def init_result_log(log_dir: pathlib.Path) -> pathlib.Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"live_translate_{timestamp}.log"
    log_path.write_text(
        "# timestamp | latency_ms | segment | text\n",
        encoding="utf-8",
    )
    return log_path


def append_result_log(segment_name: str, elapsed_seconds: float, text: str) -> None:
    if RESULT_LOG_PATH is None:
        return

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    latency_ms = int(elapsed_seconds * 1000)
    line = f"{timestamp} | {latency_ms} | {segment_name} | {text}\n"
    with RESULT_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line)


def start_ffmpeg(device: str, out_dir: pathlib.Path, segment_seconds: int) -> subprocess.Popen:
    """
    Start ffmpeg to capture audio from the given device into rolling WAV segments.

    On macOS with avfoundation, devices are indexed. From:
      ffmpeg -f avfoundation -list_devices true -i ""
    you might see:
      [0] BlackHole 2ch
    In that case, use the device string ":0" to capture audio from BlackHole 2ch.
    You can list devices with:
      ffmpeg -f avfoundation -list_devices true -i ""
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "chunk_%03d.wav")

    # Optional software gain for low input levels.
    # Set FFMPEG_VOLUME_GAIN (e.g. "2.0" for 2x, "3.0" for 3x). Default is 1.0 (no change).
    volume_gain = os.environ.get("FFMPEG_VOLUME_GAIN", "1.0")

    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-f",
        "avfoundation",
        "-i",
        device,
        "-ac",
        "1",
        "-ar",
        "16000",
    ]

    if volume_gain not in ("1", "1.0"):
        cmd.extend(["-filter:a", f"volume={volume_gain}"])

    cmd.extend(
        [
            "-f",
            "segment",
            "-segment_time",
            str(segment_seconds),
            "-reset_timestamps",
            "1",
            pattern,
        ]
    )

    log(f"Starting ffmpeg: {' '.join(cmd)}")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except FileNotFoundError:
        err("ERROR: ffmpeg not found. Please install ffmpeg and ensure it is on your PATH.")
        sys.exit(1)

    return proc


def get_whisper_model():
    """Load the local Whisper model once and reuse it across segments."""
    global WHISPER_MODEL_INSTANCE

    if WHISPER_MODEL_INSTANCE is None:
        model_name = os.environ.get("WHISPER_LOCAL_MODEL", "small")
        log(f"[whisper-local] Loading model once: {model_name}")
        WHISPER_MODEL_INSTANCE = whisper.load_model(model_name)

    return WHISPER_MODEL_INSTANCE


def call_whisper(
    audio_path: pathlib.Path,
    translate: bool = True,
    prompt: Optional[str] = None,
) -> Optional[str]:
    """
    Transcribe/translate a WAV file using either:
    - an HTTP Whisper service (default), OR
    - a local CLI (e.g. the `whisper` command from openai-whisper).

    Mode is selected via WHISPER_MODE:
    - "local" (default): call the local python library.
    - "http": call HTTP API.
    - "cli": call a local executable.
    """
    mode = os.environ.get("WHISPER_MODE", "local").lower()

    # Local in-process Whisper using the python library.
    if mode == "local":
        try:
            model = get_whisper_model()
        except Exception as e:
            model_name = os.environ.get("WHISPER_LOCAL_MODEL", "small")
            err(f"[whisper-local] ERROR loading model '{model_name}': {e}")
            return None

        task = "translate" if translate else "transcribe"
        log(f"[whisper-local] Processing {audio_path.name} task={task}")
        try:
            kwargs = {
                "task": task,
                "language": None,
            }
            if prompt:
                kwargs["initial_prompt"] = prompt
            result = model.transcribe(str(audio_path), **kwargs)
        except Exception as e:
            err(f"[whisper-local] ERROR during transcribe: {e}")
            return None

        text = (result.get("text") or "").strip()
        log(f"[whisper-local] text length={len(text)} text={text[:120]!r}")
        return text or None

    if mode == "cli":
        # Generic CLI mode, tuned for the openai-whisper `whisper` command.
        # You can override the executable via WHISPER_CLI_CMD.
        cli = os.environ.get("WHISPER_CLI_CMD", "whisper")
        model = os.environ.get("WHISPER_MODEL", "small")
        task = "translate" if translate else "transcribe"

        # We ask the CLI to write a .txt file next to the audio, then read it.
        out_dir = audio_path.parent
        base = audio_path.stem
        txt_path = out_dir / f"{base}.txt"

        # Remove any previous output file to avoid reading stale content.
        if txt_path.exists():
            txt_path.unlink()

        cmd = [
            cli,
            str(audio_path),
            "--model",
            model,
            "--task",
            task,
            "--output_format",
            "txt",
            "--output_dir",
            str(out_dir),
        ]
        language = os.environ.get("WHISPER_LANGUAGE", "").strip()
        if language:
            cmd.extend(["--language", language])
        if prompt:
            cmd.extend(["--initial_prompt", prompt])
        log(f"[whisper-cli] Running: {' '.join(cmd)}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            err(f"[whisper-cli] ERROR: executable '{cli}' not found on PATH.")
            return None

        if result.returncode != 0:
            err(f"[whisper-cli] Non-zero exit {result.returncode}: {result.stderr[:200]}")
            return None

        if not txt_path.exists():
            err(f"[whisper-cli] Expected output file not found: {txt_path}")
            return None

        text = txt_path.read_text(encoding="utf-8").strip()
        log(f"[whisper-cli] Read text length={len(text)} from {txt_path.name}")
        return text or None

    # HTTP mode: assume an OpenAI-compatible API that supports Whisper-style
    # multipart/form-data uploads at /v1/audio/translations or /transcriptions.
    # Default port 9000 expects you to run a local Whisper server there
    # (for example, a whisper.cpp or faster-whisper HTTP server).
    default_url = "http://localhost:9000/v1/audio/transcriptions"
    url = os.environ.get("WHISPER_URL", default_url)
    model = os.environ.get("WHISPER_MODEL", "whisper-1")

    log(f"[whisper-http] POST {url} file={audio_path.name} translate={translate}")
    try:
        with audio_path.open("rb") as f:
            files = {"file": (audio_path.name, f, "audio/wav")}
            data = {
                "model": model,
                "task": "translate" if translate else "transcribe",
                "response_format": "json",
            }
            if prompt:
                data["prompt"] = prompt
            resp = requests.post(url, files=files, data=data, timeout=120)
    except Exception as e:
        err(f"[whisper-http] ERROR calling service: {e}")
        return None

    if not resp.ok:
        err(f"[whisper-http] Non-OK status {resp.status_code}: {resp.text[:200]}")
        return None

    try:
        payload = resp.json()
    except ValueError:
        text = resp.text.strip()
        log(f"[whisper-http] Raw text response length={len(text)}")
        return text or None

    text = payload.get("text")
    if isinstance(text, str):
        log(f"[whisper-http] Got JSON text length={len(text)}")
        return text

    log(f"[whisper-http] Unexpected JSON shape: {payload}")
    return None


def get_lmstudio_chat_url() -> str:
    """Accept either an LM Studio base URL or a full chat completions URL."""
    raw_url = os.environ.get("LMSTUDIO_URL", "http://localhost:1234/v1").rstrip("/")
    if raw_url.endswith("/chat/completions"):
        return raw_url
    if raw_url.endswith("/v1"):
        return f"{raw_url}/chat/completions"
    return f"{raw_url}/v1/chat/completions"


def call_lmstudio(text: str, task: str = "translate") -> Optional[str]:
    """
    Send text to LM Studio via the OpenAI-compatible /v1/chat/completions API.

    LMSTUDIO_URL may be either:
      http://localhost:1234/v1
    or:
      http://localhost:1234/v1/chat/completions
    """
    url = get_lmstudio_chat_url()
    model = os.environ.get("LMSTUDIO_MODEL", "mistralai/ministral-3-3b")

    if task == "translate":
        system_prompt = (
            "You are a live translation assistant. "
            "Given partial subtitles from an audio stream, output a natural, fluent English version. "
            "Fix obvious transcription errors but keep the original meaning. "
            "Output only the translated text without additional commentary."
        )
        user_content = text
    elif task == "cleanup":
        system_prompt = (
            "You clean up live English subtitles. "
            "Fix obvious transcription errors, punctuation, and casing while preserving meaning. "
            "Keep the text concise and output only the cleaned subtitle line."
        )
        user_content = text
    else:
        system_prompt = "You are a helpful assistant."
        user_content = text

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.2,
        "stream": False,
    }

    log(f"[lmstudio] POST {url} model={model}")
    try:
        resp = requests.post(url, json=payload, timeout=60)
    except Exception as e:
        err(f"[lmstudio] ERROR calling service: {e}")
        return None

    if not resp.ok:
        err(f"[lmstudio] Non-OK status {resp.status_code}: {resp.text[:200]}")
        return None

    try:
        data = resp.json()
    except ValueError:
        err(f"[lmstudio] Non-JSON response: {resp.text[:200]}")
        return None

    try:
        choice = data["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
    except Exception as e:
        err(f"[lmstudio] ERROR parsing response JSON: {e}, raw={data}")

    return None


def process_segment(
    wav_path: pathlib.Path,
    use_lmstudio: bool,
    translate_in_whisper: bool,
) -> bool:
    """Transcribe/translate a single audio segment and print the English line."""
    started_at = time.perf_counter()
    if not wav_path.exists() or wav_path.stat().st_size == 0:
        return False

    log(f"[segment] Processing {wav_path.name}")
    log(
        f"[segment] translate_in_whisper={translate_in_whisper} "
        f"use_lmstudio={use_lmstudio}"
    )
    whisper_prompt = build_translation_prompt() if translate_in_whisper else None
    if whisper_prompt:
        log(f"[segment] prompt={whisper_prompt[:200]!r}")
    base_text = call_whisper(
        wav_path,
        translate=translate_in_whisper,
        prompt=whisper_prompt,
    )
    if base_text is None:
        log("[segment] No text from Whisper (None)")
        return True
    base_text = base_text.strip()
    if not base_text:
        log("[segment] Empty text from Whisper")
        return True

    log(f"[segment] base_text={base_text[:200]!r}")

    final_text = base_text

    if use_lmstudio:
        lmstudio_task = "cleanup" if translate_in_whisper else "translate"
        improved = call_lmstudio(base_text, task=lmstudio_task)
        if improved:
            final_text = improved
            log(f"[segment] lmstudio_text={improved[:200]!r}")
        else:
            log("[segment] LM Studio returned nothing, keeping Whisper text")

    # Print the final English line to stdout so it can be piped/consumed.
    print(final_text, flush=True)
    RECENT_TEXTS.append(final_text)
    append_result_log(
        segment_name=wav_path.name,
        elapsed_seconds=time.perf_counter() - started_at,
        text=final_text,
    )
    return True


def run_loop(
    device: str,
    out_dir: pathlib.Path,
    segment_seconds: int,
    use_lmstudio: bool,
    translate_in_whisper: bool,
) -> None:
    """
    Main loop:
    - Spawn ffmpeg to write chunk_XXX.wav files.
    - Watch the directory and process new segments as they appear.
    """
    ffmpeg_proc = start_ffmpeg(device, out_dir, segment_seconds)

    processed: set[pathlib.Path] = set()

    def handle_sigint(signum, frame):
        log("Received interrupt, terminating ffmpeg...")
        with contextlib.suppress(ProcessLookupError):
            ffmpeg_proc.terminate()
        sys.exit(0)

    import contextlib  # imported late to keep the global namespace small
    signal.signal(signal.SIGINT, handle_sigint)

    try:
        while True:
            any_seen = False
            for wav_path in sorted(out_dir.glob("chunk_*.wav")):
                any_seen = True
                if wav_path in processed:
                    continue
                size = wav_path.stat().st_size
                age = time.time() - wav_path.stat().st_mtime
                log(f"[loop] found {wav_path.name} size={size} age={age:.2f}s")

                # Heuristic: ensure ffmpeg has finished writing the file.
                # We wait until the mtime is at least 1 second old.
                if age < 1.0:
                    log(f"[loop] skipping {wav_path.name} (too new)")
                    continue

                processed_ok = process_segment(
                    wav_path=wav_path,
                    use_lmstudio=use_lmstudio,
                    translate_in_whisper=translate_in_whisper,
                )
                if processed_ok:
                    processed.add(wav_path)

            if not any_seen:
                log("[loop] no chunks yet")

            # If ffmpeg died unexpectedly, exit.
            if ffmpeg_proc.poll() is not None:
                err(f"ffmpeg exited with code {ffmpeg_proc.returncode}, stopping.")
                break

            time.sleep(0.5)
    finally:
        if ffmpeg_proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                ffmpeg_proc.terminate()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Live-translate the current audio routed to BlackHole using local Whisper "
            "by default and optional LM Studio cleanup."
        )
    )
    parser.add_argument(
        "--device",
        default=":0",
        help='ffmpeg avfoundation audio device string (default: ":0"; check with `ffmpeg -f avfoundation -list_devices true -i ""`)',
    )
    parser.add_argument(
        "--segment-seconds",
        type=int,
        default=3,
        help="Segment length in seconds for each Whisper request (default: 3)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="segments",
        help="Directory to store temporary WAV segments (default: segments)",
    )
    parser.add_argument(
        "--no-lmstudio",
        action="store_true",
        help="Skip LMStudio post-processing and use Whisper output directly",
    )
    parser.add_argument(
        "--no-whisper-translate",
        action="store_true",
        help=(
            "If set, assume Whisper does transcription in the source language only; "
            "LMStudio will be asked to do the translation to English."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show verbose internal logs on stderr for troubleshooting",
    )

    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    global DEBUG
    global RESULT_LOG_PATH
    global RECENT_TEXTS

    args = parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    DEBUG = DEBUG or args.debug
    RECENT_TEXTS = deque(maxlen=get_context_line_count())

    if not DEBUG:
        warnings.filterwarnings(
            "ignore",
            message="FP16 is not supported on CPU; using FP32 instead",
            category=UserWarning,
        )

    # If we're not asking Whisper to translate, we still call it for transcription,
    # and then LMStudio will be responsible for producing English.
    translate_in_whisper = not args.no_whisper_translate

    use_lmstudio = not args.no_lmstudio
    result_log_dir = pathlib.Path(os.environ.get("RESULT_LOG_DIR", "logs"))
    RESULT_LOG_PATH = init_result_log(result_log_dir)

    log(
        f"Starting live translation:\n"
        f"  device           = {args.device}\n"
        f"  segment_seconds  = {args.segment_seconds}\n"
        f"  out_dir          = {out_dir}\n"
        f"  use_lmstudio     = {use_lmstudio}\n"
        f"  whisper_translate= {translate_in_whisper}\n"
        f"  context_lines    = {RECENT_TEXTS.maxlen}\n"
        f"  result_log       = {RESULT_LOG_PATH}\n"
        f"  WHISPER_MODE     = {os.environ.get('WHISPER_MODE', 'local')}\n"
        f"  WHISPER_URL      = {os.environ.get('WHISPER_URL', '(default)')}\n"
        f"  LMSTUDIO_URL     = {get_lmstudio_chat_url()}\n"
        f"  LMSTUDIO_MODEL   = {os.environ.get('LMSTUDIO_MODEL', 'mistralai/ministral-3-3b')}"
    )

    run_loop(
        device=args.device,
        out_dir=out_dir,
        segment_seconds=args.segment_seconds,
        use_lmstudio=use_lmstudio,
        translate_in_whisper=translate_in_whisper,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
