#!/usr/bin/env bash
set -euo pipefail

# One-shot launcher:
# - ensures venv + deps are installed
# - runs live_translate.py against the chosen audio device
# - uses local Whisper python library for translation (no HTTP/CLI)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=".venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "[run_live] Creating virtualenv in ${VENV_DIR}..."
  python3 -m venv "$VENV_DIR"
  "${VENV_DIR}/bin/pip" install --upgrade pip
  "${VENV_DIR}/bin/pip" install -r requirements.txt
fi

source "${VENV_DIR}/bin/activate"

# Configurable via environment variables, with sensible defaults.
DEVICE="${DEVICE:-:1}"              # ffmpeg avfoundation device (:1 = BlackHole 2ch from ffmpeg -list_devices)
SEGMENT_SECONDS="${SEGMENT_SECONDS:-3}"
FFMPEG_VOLUME_GAIN="${FFMPEG_VOLUME_GAIN:-3.0}"
WHISPER_LOCAL_MODEL="${WHISPER_LOCAL_MODEL:-small}"
LIVE_TRANSLATE_DEBUG="${LIVE_TRANSLATE_DEBUG:-0}"
TRANSLATION_CONTEXT_LINES="${TRANSLATION_CONTEXT_LINES:-2}"
RESULT_LOG_DIR="${RESULT_LOG_DIR:-logs}"
USE_LMSTUDIO="${USE_LMSTUDIO:-1}"
LMSTUDIO_URL="${LMSTUDIO_URL:-http://localhost:1234/v1}"
LMSTUDIO_MODEL="${LMSTUDIO_MODEL:-mistralai/ministral-3-3b}"

echo "[run_live] Using config:"
echo "  DEVICE            = ${DEVICE}"
echo "  SEGMENT_SECONDS   = ${SEGMENT_SECONDS}"
echo "  FFMPEG_VOLUME_GAIN= ${FFMPEG_VOLUME_GAIN}"
echo "  WHISPER_LOCAL_MODEL = ${WHISPER_LOCAL_MODEL}"
echo "  LIVE_TRANSLATE_DEBUG = ${LIVE_TRANSLATE_DEBUG}"
echo "  TRANSLATION_CONTEXT_LINES = ${TRANSLATION_CONTEXT_LINES}"
echo "  RESULT_LOG_DIR = ${RESULT_LOG_DIR}"
echo "  USE_LMSTUDIO = ${USE_LMSTUDIO}"
echo "  LMSTUDIO_URL = ${LMSTUDIO_URL}"
echo "  LMSTUDIO_MODEL = ${LMSTUDIO_MODEL}"

echo "[run_live] Clearing old audio segments..."
mkdir -p "${SCRIPT_DIR}/segments"
rm -f "${SCRIPT_DIR}/segments/chunk_"*.wav 2>/dev/null || true

echo "[run_live] Starting live translation (Whisper local python)..."
ARGS=(--device "${DEVICE}" --segment-seconds "${SEGMENT_SECONDS}")
if [ "${LIVE_TRANSLATE_DEBUG}" = "1" ]; then
  ARGS+=(--debug)
fi
if [ "${USE_LMSTUDIO}" = "0" ]; then
  ARGS+=(--no-lmstudio)
fi

FFMPEG_VOLUME_GAIN="${FFMPEG_VOLUME_GAIN}" \
LIVE_TRANSLATE_DEBUG="${LIVE_TRANSLATE_DEBUG}" \
TRANSLATION_CONTEXT_LINES="${TRANSLATION_CONTEXT_LINES}" \
RESULT_LOG_DIR="${RESULT_LOG_DIR}" \
USE_LMSTUDIO="${USE_LMSTUDIO}" \
LMSTUDIO_URL="${LMSTUDIO_URL}" \
LMSTUDIO_MODEL="${LMSTUDIO_MODEL}" \
WHISPER_MODE=local \
WHISPER_LOCAL_MODEL="${WHISPER_LOCAL_MODEL}" \
python3 live_translate.py "${ARGS[@]}"
