#!/usr/bin/env python3
"""
Pre-download a faster-whisper model so the Streamlit app can start quickly.

Usage:
    # 1) Make sure your Hugging Face token is set (if needed):
    #    export HUGGINGFACE_HUB_TOKEN="hf_...your_token_here..."
    #
    # 2) From the repo root, run:
    #    python download_whisper_model.py --model tiny
    #
    # This will download and cache the model weights. The Streamlit app
    # (app.py) can then load the same model size without any extra delay.
"""

import argparse
from typing import Literal

from faster_whisper import WhisperModel


ModelSize = Literal["tiny", "base", "small", "medium", "large-v2"]


def download_model(model_size: ModelSize, device: str) -> None:
    """
    Instantiate a WhisperModel once to trigger a download from Hugging Face.

    The model will be cached in the standard faster-whisper / HF cache
    directory, so subsequent runs (including Streamlit) reuse it.
    """
    # Use int8 on CPU by default for smallest footprint.
    compute_type = "int8" if device == "cpu" else "float16"

    print(f"Downloading faster-whisper model '{model_size}' on device '{device}'...")
    _ = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
    )
    print("Download complete. Model is now cached locally.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-download a faster-whisper model.")
    parser.add_argument(
        "--model",
        type=str,
        default="tiny",
        choices=["tiny", "base", "small", "medium", "large-v2"],
        help="Model size to download (default: tiny).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device used for the initial load (default: cpu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    download_model(model_size=args.model, device=args.device)


if __name__ == "__main__":
    main()

