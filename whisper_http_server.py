#!/usr/bin/env python3
"""
Simple local Whisper HTTP server implementing a minimal OpenAI-style
audio API for this project:

  POST /v1/audio/translations
  POST /v1/audio/transcriptions

Both endpoints accept multipart/form-data with:
  - file: audio file (we use the WAV chunks from live_translate.py)
  - model: optional string (ignored, kept for compatibility)
  - task: optional string ("transcribe" or "translate")
  - response_format: optional string ("json" or "text")

This uses the openai-whisper Python package under the hood and is
intended to run on localhost:9000 so live_translate.py can talk to it.
"""

import os
import tempfile
from pathlib import Path

import whisper
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
import uvicorn


app = FastAPI(title="Local Whisper HTTP Server")


def load_model():
    """
    Load the Whisper model once at startup.

    You can override the model via the WHISPER_HTTP_MODEL env var,
    e.g. "small", "medium", "large-v3".
    """
    model_name = os.environ.get("WHISPER_HTTP_MODEL", "large-v3")
    print(f"[whisper-http-server] Loading model: {model_name}")
    return whisper.load_model(model_name)


model = load_model()


def run_whisper_on_bytes(data: bytes, task: str) -> str:
    """
    Save the incoming audio bytes to a temp file and run Whisper.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        # language=None lets Whisper auto-detect the source language.
        result = model.transcribe(
            str(tmp_path),
            task=task,
            language=None,
        )
        text = (result.get("text") or "").strip()
        return text
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass


def format_response(text: str, response_format: str):
    """Match the minimal response shapes expected by OpenAI-style clients."""
    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text}


@app.post("/v1/audio/translations")
async def audio_translations(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),  # kept for API compatibility
    task: str = Form("translate"),
    response_format: str = Form("json"),
):
    """
    Translate audio into English, OpenAI-style endpoint.
    """
    data = await file.read()
    if not data:
        return JSONResponse(status_code=400, content={"error": {"message": "empty file"}})

    _ = model
    _ = task
    text = run_whisper_on_bytes(data, task="translate")
    return format_response(text, response_format)


@app.post("/v1/audio/transcriptions")
async def audio_transcriptions(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),  # kept for API compatibility
    task: str = Form("transcribe"),
    response_format: str = Form("json"),
):
    """
    Transcribe audio in the original language, OpenAI-style endpoint.
    """
    data = await file.read()
    if not data:
        return JSONResponse(status_code=400, content={"error": {"message": "empty file"}})

    _ = model
    whisper_task = "translate" if task == "translate" else "transcribe"
    text = run_whisper_on_bytes(data, task=whisper_task)
    return format_response(text, response_format)


def main():
    port = int(os.environ.get("PORT", "9000"))
    uvicorn.run(
        "whisper_http_server:app",
        host="0.0.0.0",
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()
