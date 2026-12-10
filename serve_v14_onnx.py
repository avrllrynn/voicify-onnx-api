"""Slim API for free hosting (512 MB): ONNX voice check plus the Beta text check, no PyTorch."""
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile

import audio_features as af
import text_cues_onnx
from inference_v14_onnx import EnsembleONNX, InvalidAudioError, decode

MAX_BYTES = 10 * 1024 * 1024
EXTENSIONS = {".wav", ".mp3", ".mpeg", ".ogg", ".opus", ".m4a", ".aac", ".flac", ".webm"}
state = {}
text_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state["ensemble"] = EnsembleONNX.load()
    yield
    state.clear()


app = FastAPI(title="Voicify v14 detector (ONNX)", lifespan=lifespan)


def read_upload(audio: UploadFile) -> tuple[bytes, str]:
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in EXTENSIONS:
        raise HTTPException(415, "Unsupported audio format. Use WAV, MP3, OGG, OPUS, M4A, FLAC or WEBM.")
    data = audio.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded audio file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Audio file exceeds the 10 MB limit.")
    return data, suffix


@app.get("/health")
def health():
    cfg = state["ensemble"].config
    return {"status": "ok", "model_version": cfg["model_version"], "models": len(cfg["folds"]),
            "threshold": cfg["threshold"], "uncertain_band": cfg["uncertain_band"],
            "min_seconds": cfg["min_seconds"], "max_seconds": cfg["max_seconds"],
            "text_cues_available": True}


@app.post("/analyze")
def analyze(audio: UploadFile = File(...)):
    data, suffix = read_upload(audio)
    with tempfile.TemporaryDirectory(prefix="voicify-") as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            return state["ensemble"].analyze_path(path)
        except InvalidAudioError as exc:
            raise HTTPException(400, str(exc)) from exc


@app.post("/analyze-text")
def analyze_text(audio: UploadFile = File(...)):
    """Transcript and scam-script similarity. Advisory only, it never changes the voice result."""
    data, suffix = read_upload(audio)
    cfg = state["ensemble"].config
    with tempfile.TemporaryDirectory(prefix="voicify-") as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            waveform = decode(path)
        except InvalidAudioError as exc:
            raise HTTPException(400, str(exc)) from exc
    duration = len(waveform) / af.SR
    if duration < cfg["min_seconds"]:
        raise HTTPException(400, f"Audio is too short ({duration:.1f} s). Please use at least 1 second of speech.")
    if duration > cfg["max_seconds"] + 0.5:
        raise HTTPException(400, f"Audio is too long ({duration:.1f} s). Please trim it to 30 seconds or less.")
    # One text check at a time; each step runs in its own process to stay under 512 MB.
    with text_lock, tempfile.TemporaryDirectory(prefix="voicify-") as tmp:
        audio_npy = Path(tmp) / "audio.npy"
        np.save(audio_npy, waveform)
        try:
            return text_cues_onnx.analyze(audio_npy)
        except Exception as exc:
            raise HTTPException(503, "The text check could not run. Please try again.") from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
