FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg sox libsox-dev build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip && \
    pip install \
        f5-tts \
        bitsandbytes \
        accelerate \
        soundfile \
        librosa \
        fastapi \
        uvicorn[standard] \
        python-multipart

# Patch f5-tts loader: load safetensors on CPU first to avoid OOM on small GPUs.
# RTX 3060 12GB shared with whisperx leaves ~1.9GB free; the fp16 model fits but
# the loader unnecessarily reads the safetensors directly to GPU at fp32 first.
RUN sed -i 's|checkpoint = load_file(ckpt_path, device=device)|checkpoint = load_file(ckpt_path, device="cpu")|' \
        /opt/conda/lib/python3.11/site-packages/f5_tts/infer/utils_infer.py && \
    sed -i 's|checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)|checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)|' \
        /opt/conda/lib/python3.11/site-packages/f5_tts/infer/utils_infer.py

COPY server.py /app/server.py
WORKDIR /app
EXPOSE 8770

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8770"]
