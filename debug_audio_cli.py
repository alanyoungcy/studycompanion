#!/usr/bin/env python3
"""
Simple CLI to record from an input device and transcribe with faster-whisper.

Typical usage:

    cd /Volumes/Orico/code/pythoncode/studycompanion

    # 1) List input devices
    python debug_audio_cli.py --list

    # 2) Record 5 seconds of English from device index 3 and transcribe
    python debug_audio_cli.py --device 3 --seconds 5 --lang en

    # 3) Same but for French
    python debug_audio_cli.py --device 3 --seconds 5 --lang fr
"""

import argparse

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from faster_whisper import WhisperModel


SAMPLE_RATE = 16_000
CHANNELS = 1


def list_devices() -> None:
    devices = sd.query_devices()
    print("Available audio devices (input-capable only):")
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            print(f"{idx}: {dev['name']} (inputs={dev['max_input_channels']})")


def record_and_transcribe(
    device_index: int,
    *,
    seconds: float,
    model_size: str,
    lang: str,
) -> None:
    load_dotenv()

    print(f"[whisper-cli] Loading Whisper model '{model_size}' on CPU...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print(f"[whisper-cli] Recording {seconds} seconds from device index {device_index}...")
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

    samples = audio.flatten()
    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    samples = np.clip(samples, -1.0, 1.0)
    print(
        f"[whisper-cli] Audio stats: shape={audio.shape}, "
        f"min={samples.min():.4f}, max={samples.max():.4f}, mean={samples.mean():.4f}"
    )
    pcm16 = (samples * 32767.0).astype(np.int16)

    lang_arg = None if lang == "auto" else lang
    print(f"[whisper-cli] Running Whisper transcription (lang={lang_arg or 'auto'})...")
    segments, _ = model.transcribe(
        pcm16,
        language=lang_arg,  # None => auto-detect
        beam_size=5,
        vad_filter=False,
    )
    text = " ".join(seg.text for seg in segments).strip()
    print("\n=== TRANSCRIPTION RESULT ===")
    print(text or "[empty]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record from a device and transcribe with Whisper.")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List input-capable audio devices and exit.",
    )
    parser.add_argument(
        "--device",
        type=int,
        help="Device index to use for recording (from --list).",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=5.0,
        help="Number of seconds to record (default: 5.0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="tiny",
        help="Whisper model size to use (e.g. tiny, base, small). Default: tiny.",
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

    if args.list:
        list_devices()
        return

    if args.device is None:
        print("Error: --device is required unless --list is used.")
        return

    try:
        record_and_transcribe(
            device_index=args.device,
            seconds=args.seconds,
            model_size=args.model,
            lang=args.lang,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[whisper-cli] ERROR: {exc}")


if __name__ == "__main__":
    main()
