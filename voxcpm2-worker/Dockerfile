FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    AWS_EC2_METADATA_DISABLED=true \
    HF_HOME=/tmp/huggingface

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.8.0 torchaudio==2.8.0 \
    && pip install --no-cache-dir -r requirements.txt \
    && pip check \
    && python -c 'import flash_attn, torch, torchcodec; from nanovllm_voxcpm import VoxCPM; assert torch.version.cuda == "12.6" and torch.compiled_with_cxx11_abi()'

# Triton and TorchInductor compile native launchers when the GPU model warms up.
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ ninja-build \
    && rm -rf /var/lib/apt/lists/*
ENV CC=gcc CXX=g++

COPY service.py handler.py ./
CMD ["python", "-u", "handler.py"]
