FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    CHECKPOINT_DIR=/opt/kimodo-models \
    TEXT_ENCODER_MODE=local \
    TEXT_ENCODER_DEVICE=cuda:0

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        blender build-essential ca-certificates cmake git libeigen3-dev \
    && rm -f /opt/conda/bin/cmake \
    && /usr/bin/cmake --version \
    && rm -rf /var/lib/apt/lists/*

ARG KIMODO_REF=e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954
# The worker uses the local encoder and does not run Kimodo's Gradio server.
RUN git init /tmp/kimodo \
    && git -C /tmp/kimodo fetch --depth=1 https://github.com/nv-tlabs/kimodo.git "$KIMODO_REF" \
    && git -C /tmp/kimodo checkout --detach FETCH_HEAD \
    && sed -i '/^[[:space:]]*"gradio>=/d' /tmp/kimodo/pyproject.toml \
    && python -m pip install --no-cache-dir /tmp/kimodo boto3==1.44.17 runpod==2.4.1 \
    && python -m pip check \
    && rm -rf /tmp/kimodo

ARG MODEL_REVISION=0e3c89024d896064b6851201373f7834784a386b
RUN python - <<'PY'
import os
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download

model = "Kimodo-SOMA-RP-v1.2"
destination = Path(os.environ["CHECKPOINT_DIR"]) / model
snapshot_download(
    repo_id=f"nvidia/{model}",
    revision=os.environ["MODEL_REVISION"],
    allow_patterns=["LICENSE", "config.yaml", "model.safetensors", "stats/*"],
    local_dir=destination,
)
shutil.rmtree(destination / ".cache", ignore_errors=True)
shutil.rmtree(Path(os.environ["HF_HOME"]) / "xet", ignore_errors=True)
PY

WORKDIR /opt/worker
COPY kimodo-motion-worker/handler.py kimodo-motion-worker/export_fbx.py kimodo-motion-worker/motion_constraints.py ./
RUN python - <<'PY'
from pathlib import Path

import kimodo
import motion_correction
import runpod
from handler import export_fbx
from kimodo.model.registry import resolve_model_name

assert resolve_model_name("Kimodo-SOMA-RP-v1.2", "Kimodo") == "kimodo-soma-rp-v1.2"
source = Path(kimodo.__file__).parent / "assets/skeletons/somaskel77/somaskel77_standard_tpose.bvh"
destination = Path("/tmp/kimodo-export.fbx")
export_fbx(source, destination, 30, 1)
destination.unlink()
PY

CMD ["python", "-u", "handler.py"]
