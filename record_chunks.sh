#!/usr/bin/env bash
set -euo pipefail

# Minimal script: record audio from BlackHole into rolling WAV chunks.
# No HTTP, no Whisper, just ffmpeg.
#
# Env vars you can tweak:
#   DEVICE        - avfoundation device string (default ":0" -> device index 0, e.g. BlackHole 2ch)
#   SEGMENT_SECS  - length of each chunk in seconds (default 10)
#   OUT_DIR       - output directory (default "segments")
#   VOLUME_GAIN   - optional gain (e.g. "2.0" for 2x, "3.0" for 3x). Default "1.0" (no change).
#   CHANNELS      - number of audio channels to capture (1=mono, 2=stereo). Default 1.

DEVICE="${DEVICE:-:0}"
SEGMENT_SECS="${SEGMENT_SECS:-10}"
OUT_DIR="${OUT_DIR:-segments}"
VOLUME_GAIN="${VOLUME_GAIN:-1.0}"
CHANNELS="${CHANNELS:-1}"

mkdir -p "${OUT_DIR}"
PATTERN="${OUT_DIR}/chunk_%03d.wav"

cmd=(ffmpeg -loglevel error -f avfoundation -i "${DEVICE}" -ac "${CHANNELS}" -ar 16000)

if [ "${VOLUME_GAIN}" != "1.0" ] && [ "${VOLUME_GAIN}" != "1" ]; then
  cmd+=(-filter:a "volume=${VOLUME_GAIN}")
fi

cmd+=(-f segment -segment_time "${SEGMENT_SECS}" -reset_timestamps 1 "${PATTERN}")

echo "[record_chunks] Running: ${cmd[*]}"
"${cmd[@]}"
