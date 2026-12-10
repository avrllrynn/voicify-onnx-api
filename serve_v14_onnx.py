"""Slim FastAPI server using ONNX models only. No PyTorch or Whisper required."""
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

from inference_v14_onnx import EnsembleONNX, InvalidAudioError

app = FastAPI(title="Voicify Audio Analysis", version="v14-onnx")
ensemble = None


@app.on_event("startup")
async def load_model():
    global ensemble
    try:
        ensemble = EnsembleONNX.load()
    except Exception as e:
        raise RuntimeError(f"Failed to load ONNX models: {e}") from e


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    """Analyze uploaded audio file."""
    if not ensemble:
        raise HTTPException(status_code=500, detail="Models not loaded")

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp.flush()
            result = ensemble.analyze_path(tmp.name)
            Path(tmp.name).unlink()

        return JSONResponse(result)
    except InvalidAudioError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/api/health")
async def health():
    """Health check."""
    return {"status": "ok", "version": "v14-onnx"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
