"""Slim API for free hosting: voice check only, using ONNX models (no PyTorch, no text check)."""
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile

from inference_v14_onnx import EnsembleONNX, InvalidAudioError

MAX_BYTES = 10 * 1024 * 1024
EXTENSIONS = {".wav", ".mp3", ".mpeg", ".ogg", ".opus", ".m4a", ".aac", ".flac", ".webm"}
state = {}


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
            "text_cues_available": False}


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
    raise HTTPException(404, "The text check is not available on the free online version.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
