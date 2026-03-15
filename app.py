import queue
import threading
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import sounddevice as sd
import streamlit as st
from dotenv import load_dotenv
from faster_whisper import WhisperModel


# Audio & transcription settings
SAMPLE_RATE = 16_000
CHANNELS = 1
CHUNK_SECONDS = 5  # how long each captured segment is


@dataclass
class TranslationChunk:
    french_text: str
    english_text: str


def _log(msg: str) -> None:
    """Lightweight logger to Streamlit sidebar."""
    st.sidebar.text(msg)


@st.cache_resource(show_spinner="Loading environment from .env...")
def _load_env() -> None:
    """
    Load environment variables from a local .env file if present.

    This lets you keep secrets (HF token, etc.) out of source code.
    """
    load_dotenv()


@st.cache_resource(show_spinner="Loading Whisper speech-to-text model...")
def load_asr_model() -> WhisperModel:
    """
    Load a local Whisper model for French speech recognition.

    This uses faster-whisper for on-device transcription.

    Environment handling:
    - If a .env file exists, it is loaded via python-dotenv.
    - Hugging Face reads HF_TOKEN / HUGGINGFACE_HUB_TOKEN from the environment.

    By default we use the smallest model ("tiny") for speed and low resource
    usage. You can change the model size string if you want higher quality:
    e.g. "base", "small", "medium" or "large-v2" (will be slower & use more
    RAM/VRAM).

    Model weights are downloaded from Hugging Face on first run. If you have
    a private access token, create a local .env file (not committed to git)
    with one of:

        HF_TOKEN=\"<your-hf-token>\"
        HUGGINGFACE_HUB_TOKEN=\"<your-hf-token>\"

    python-dotenv will load these into the environment and faster-whisper
    will pick them up when talking to the hub.
    """
    # Ensure .env is loaded exactly once per process.
    _load_env()

    # For portability use CPU int8 by default.
    model = WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8",
    )
    return model


def translate_with_ollama(
    french_text: str, model_name: str = "minicpm-o2.5"
) -> str:
    """
    Deprecated: previously called a local Ollama model for translation.

    The app now uses Whisper only and displays the transcribed text directly,
    so this function is kept only for backward compatibility if referenced.
    """
    return french_text


def build_device_list() -> List[str]:
    """Return a list of human-readable audio input device names."""
    devices = sd.query_devices()
    inputs = []
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            label = f"{idx}: {dev['name']} (inputs={dev['max_input_channels']})"
            inputs.append(label)
    return inputs


def parse_device_index(label: str) -> Optional[int]:
    """Extract the numeric index from a device label like '3: MacBook Mic (inputs=2)'."""
    try:
        idx_str = label.split(":", 1)[0].strip()
        return int(idx_str)
    except Exception:  # noqa: BLE001
        return None


def capture_and_translate_loop(
    stop_event: threading.Event,
    device_index: int,
    asr_model: WhisperModel,
    out_queue: "queue.Queue[TranslationChunk]",
    model_name: str,
) -> None:
    """
    Background worker:
    - captures fixed-length audio segments from the selected device
    - transcribes French speech using Whisper
    - translates to English via Ollama
    - pushes TranslationChunk objects into out_queue
    """
    sd.default.samplerate = SAMPLE_RATE
    sd.default.channels = CHANNELS

    while not stop_event.is_set():
        # Record one chunk
        try:
            audio = sd.rec(
                int(CHUNK_SECONDS * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                device=device_index,
            )
            sd.wait()
        except Exception as exc:  # noqa: BLE001
            out_queue.put(
                TranslationChunk(
                    french_text="[audio capture error]",
                    english_text=f"[audio capture error: {exc}]",
                )
            )
            break

        # Convert float32 [-1, 1] to int16 PCM expected by faster-whisper
        # Be robust to driver glitches: clip to [-1, 1] and replace NaNs/Infs.
        samples = audio.flatten()
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        samples = np.clip(samples, -1.0, 1.0)
        pcm16 = (samples * 32767.0).astype(np.int16)

        # Transcribe speech (forced language='en' for stable English output)
        try:
            segments, _ = asr_model.transcribe(
                pcm16,
                language="en",  # change to "fr" if you're primarily transcribing French
                beam_size=5,
                vad_filter=False,
            )
            french_text = " ".join(seg.text for seg in segments).strip()
        except Exception as exc:  # noqa: BLE001
            out_queue.put(
                TranslationChunk(
                    french_text="[transcription error]",
                    english_text=f"[transcription error: {exc}]",
                )
            )
            continue

        if not french_text:
            # No speech detected in this chunk; skip quietly.
            continue

        # For now we only display the Whisper transcription text in the UI.
        out_queue.put(TranslationChunk(french_text=french_text, english_text=""))


def capture_once(
    device_index: int,
    asr_model: WhisperModel,
) -> str:
    """
    Synchronous helper to record a short chunk and transcribe it.
    Used for debugging when started from the main Streamlit thread.
    """
    sd.default.samplerate = SAMPLE_RATE
    sd.default.channels = CHANNELS

    audio = sd.rec(
        int(CHUNK_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=device_index,
    )
    sd.wait()

    samples = audio.flatten()
    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    samples = np.clip(samples, -1.0, 1.0)
    pcm16 = (samples * 32767.0).astype(np.int16)

    segments, _ = asr_model.transcribe(
        pcm16,
        language="en",  # change to "fr" if you're primarily transcribing French
        beam_size=5,
        vad_filter=False,
    )
    return " ".join(seg.text for seg in segments).strip()


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages: List[Tuple[str, str]] = []  # list of (fr, en)
    if "listening" not in st.session_state:
        st.session_state.listening = False
    if "stop_event" not in st.session_state:
        st.session_state.stop_event = threading.Event()
    if "worker_thread" not in st.session_state:
        st.session_state.worker_thread = None
    if "model_name" not in st.session_state:
        st.session_state.model_name = "minicpm-o2.5"


def main() -> None:
    st.set_page_config(
        page_title="Live French Speech Transcription (Whisper)",
        page_icon="💬",
        layout="wide",
    )

    init_session_state()

    st.title("🎧 Live French Speech Transcription")
    st.write(
        "This app listens to your system audio (e.g. a French video in your browser) "
        "and transcribes the French speech locally with Whisper."
    )

    with st.sidebar:
        st.header("Configuration")
        st.markdown(
            """
1. Route your **system audio** into a capture device (for example, macOS + BlackHole / Loopback).
2. Select that device below.
3. Click **Start Listening**.
"""
        )

        # Audio device selection
        device_options = build_device_list()
        if not device_options:
            st.error("No audio input devices found. Configure a loopback/virtual device and restart.")
            return

        default_index = 0
        device_label = st.selectbox("Input device (loopback / virtual)", device_options, index=default_index)
        device_index = parse_device_index(device_label)

        if device_index is None:
            st.error("Could not parse selected device index.")
            return

        st.caption(f"Using device index: {device_index}")

        # Control buttons
        start_disabled = st.session_state.listening
        stop_disabled = not st.session_state.listening

        col_start, col_stop = st.columns(2)
        with col_start:
            if st.button("▶ Start Listening", disabled=start_disabled, use_container_width=True):
                # Start background worker
                st.session_state.stop_event.clear()
                asr_model = load_asr_model()

                worker = threading.Thread(
                    target=capture_and_translate_loop,
                    args=(
                        st.session_state.stop_event,
                        device_index,
                        asr_model,
                        translation_queue,
                        st.session_state.model_name,
                    ),
                    daemon=True,
                )
                st.session_state.worker_thread = worker
                st.session_state.listening = True
                worker.start()

        with col_stop:
            if st.button("⏸ Stop Listening", disabled=stop_disabled, use_container_width=True):
                st.session_state.listening = False
                st.session_state.stop_event.set()

        # One-shot debug capture button
        if st.button("🎙 Test 1 chunk now", use_container_width=True):
            try:
                asr_model = load_asr_model()
                text = capture_once(device_index=device_index, asr_model=asr_model)
                if text:
                    st.session_state.messages.append((text, ""))
                    _log("Captured one chunk successfully.")
                else:
                    _log("Captured one chunk but transcription was empty.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"One-shot capture failed: {exc}")

        st.markdown("---")
        st.subheader("Notes")
        st.markdown(
            """
- For best results, send a clean mono mix of the video audio into the chosen input device.
- If translations lag, try a smaller Whisper model (e.g. `tiny` or `base`) in the source code.
- This app writes nothing to disk; everything runs in-memory.
"""
        )

    # Process any newly available translation chunks from the background worker
    processed_any = False
    while not translation_queue.empty():
        chunk = translation_queue.get()
        st.session_state.messages.append((chunk.french_text, chunk.english_text))
        processed_any = True

    # Display chat-style history
    st.subheader("Live Transcription")
    if not st.session_state.messages and not processed_any:
        st.info("When you start listening and play a French video, translations will appear here in real time.")
    else:
        for fr, en in st.session_state.messages:
            with st.chat_message("user"):
                st.markdown(f"**Whisper (French):** {fr}")

    st.markdown("---")
    st.caption(
        "Tip: On macOS, tools like BlackHole or Loopback can route browser audio into a virtual input "
        "device that you select in the sidebar."
    )


# Global queue shared between worker thread and Streamlit app
translation_queue: "queue.Queue[TranslationChunk]" = queue.Queue()


if __name__ == "__main__":
    main()
