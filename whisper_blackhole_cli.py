#!/usr/bin/env python3
"""
Continuous Whisper CLI that listens to an input device (e.g. BlackHole)
and prints a transcription every N seconds until you press 'q' + Enter.

Usage (from repo root):

    cd /Volumes/Orico/code/pythoncode/studycompanion

    # List devices and find BlackHole index
    python debug_audio_cli.py --list

    # Then run continuous transcription from that device (default 0)
    python whisper_blackhole_cli.py --device 0 --chunk-seconds 10 --lang en
"""

import argparse
import sys
import threading
import time

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from faster_whisper import WhisperModel


SAMPLE_RATE = 16_000
CHANNELS = 1


def record_chunk(device_index: int, seconds: float) -> np.ndarray:
    """Record a single audio chunk from the given input device."""
    sd.default.samplerate = SAMPLE_RATE
    sd.default.channels = CHANNELS

    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=device_index,
    )
    sd.wait()
    return audio


def preprocess(audio: np.ndarray) -> np.ndarray:
    """Convert float32 audio [-1, 1] to int16 PCM, handling NaNs/Infs."""
    samples = audio.flatten()
    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    samples = np.clip(samples, -1.0, 1.0)
    print(
        f"[whisper-loop] Audio stats: shape={audio.shape}, "
        f"min={samples.min():.4f}, max={samples.max():.4f}, mean={samples.mean():.4f}",
        flush=True,
    )
    return (samples * 32767.0).astype(np.int16)


def keyboard_listener(stop_event: threading.Event) -> None:
    """Listen on stdin; set stop_event when user types 'q' + Enter."""
    print("[whisper-loop] Press 'q' then Enter to stop.\n", flush=True)
    for line in sys.stdin:
        if line.strip().lower() == "q":
            stop_event.set()
            break


def run_loop(device_index: int, chunk_seconds: float, model_size: str, lang: str) -> None:
    load_dotenv()

    print(
        f"[whisper-loop] Starting continuous transcription on device {device_index} "
        f"(chunk={chunk_seconds}s, model={model_size}, lang={lang})"
    )

    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    lang_arg = None if lang == "auto" else lang
    stop_event = threading.Event()

    # Start background keyboard listener
    t = threading.Thread(target=keyboard_listener, args=(stop_event,), daemon=True)
    t.start()

    chunk_idx = 0
    try:
        while not stop_event.is_set():
            start_t = time.time()
            audio = record_chunk(device_index=device_index, seconds=chunk_seconds)
            pcm16 = preprocess(audio)

            segments, info = model.transcribe(
                pcm16,
                language=lang_arg,
                beam_size=5,
                vad_filter=False,
                no_speech_threshold=0.2,  # be less aggressive about treating chunks as silence
                condition_on_previous_text=False,
            )
            seg_list = list(segments)
            text = " ".join(seg.text for seg in seg_list).strip()

            elapsed = time.time() - start_t
            print(
                f"\n=== CHUNK {chunk_idx} (len={chunk_seconds:.1f}s, elapsed={elapsed:.2f}s, "
                f"segments={len(seg_list)}) ===",
                flush=True,
            )
            if text:
                print(text, flush=True)
            else:
                print("[empty]", flush=True)

            chunk_idx += 1

    except KeyboardInterrupt:
        print("\n[whisper-loop] Interrupted by Ctrl+C.", flush=True)
    finally:
        stop_event.set()
        print("[whisper-loop] Stopped.", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuous Whisper transcription from an input device (e.g. BlackHole)."
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Input device index (default: 0, often BlackHole).",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=10.0,
        help="Chunk length in seconds for each transcription (default: 10.0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="tiny",
        help="Whisper model size (tiny, base, small, ...). Default: tiny.",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="auto",
        help="Language code to force (e.g. en, fr) or 'auto' to auto-detect. Default: auto.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_loop(
        device_index=args.device,
        chunk_seconds=args.chunk_seconds,
        model_size=args.model,
        lang=args.lang,
    )


if __name__ == "__main__":
    main()
