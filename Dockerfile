FROM python:3.11-slim
WORKDIR /app
ENV MALLOC_ARENA_MAX=2

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve-onnx.txt .
RUN pip install --no-cache-dir -r requirements-serve-onnx.txt

# Text-check models are downloaded once at build time: Whisper base.en and the bge-small ONNX file.
RUN python -c "from faster_whisper import download_model; download_model('base.en', output_dir='/app/text_models/whisper')" \
 && python -c "from huggingface_hub import hf_hub_download as d; [d('BAAI/bge-small-en-v1.5', f, local_dir='/app/text_models/bge') for f in ('onnx/model.onnx', 'tokenizer.json')]" \
 && mv /app/text_models/bge/onnx/model.onnx /app/text_models/bge/model.onnx \
 && rm -rf /app/text_models/bge/onnx /app/text_models/bge/.cache /app/text_models/whisper/.cache

COPY audio_features.py inference_v14_onnx.py logmel_np.py models.py serve_v14_onnx.py text_cues.py text_cues_onnx.py ./
COPY handoff_v14_onnx/ handoff_v14_onnx/
COPY handoff_v14/config.json handoff_v14/
COPY handoff_beta/classifier.json handoff_beta/

EXPOSE 8000
CMD ["python", "serve_v14_onnx.py"]
