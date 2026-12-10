FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve-onnx.txt .
RUN pip install --no-cache-dir -r requirements-serve-onnx.txt

COPY audio_features.py inference_v14_onnx.py models.py serve_v14_onnx.py ./
COPY handoff_v14_onnx/ handoff_v14_onnx/
COPY handoff_v14/config.json handoff_v14/

EXPOSE 8000
CMD ["python", "serve_v14_onnx.py"]
