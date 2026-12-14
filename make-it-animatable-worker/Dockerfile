# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git libegl1 libgl1 libglib2.0-0 libgomp1 libsm6 libx11-6 libxfixes3 libxi6 libxkbcommon0 libxrender1 libxxf86vm1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/mia-requirements.txt
RUN python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.1.2+cu121 torchvision==0.16.2+cu121 \
    && python -m pip install --only-binary=torch-cluster --find-links https://data.pyg.org/whl/torch-2.1.2+cu121.html torch-cluster==1.6.3+pt21cu121 \
    && python -m pip install --only-binary=pytorch3d --extra-index-url https://miropsota.github.io/torch_packages_builder pytorch3d==0.7.7+pt2.1.2cu121 \
    && python -m pip install -r /tmp/mia-requirements.txt && python -m pip check

WORKDIR /opt/mia
RUN git init . \
    && git fetch --depth=1 https://github.com/jasongzy/Make-It-Animatable.git edbe5b8ddda1cc4b45e54b8ccf383a264591de29 \
    && git checkout --detach FETCH_HEAD \
    && rm -rf .git

# Only the public, pinned model weights are bundled. Mixamo FBX assets
# require authorization and are fetched by the worker during runtime.
RUN python - <<'PY'
import shutil
from huggingface_hub import hf_hub_download
for name in ("bw", "bw_normal", "joints", "joints_coarse", "pose"):
    hf_hub_download(
        "jasongzy/Make-It-Animatable",
        filename=f"output/best/new/{name}.pth",
        revision="ca0daf6cb164f939e77bf32667513fc7558d5f98",
        local_dir=".",
        token=False,
    )
shutil.rmtree(".cache", ignore_errors=True)
PY

RUN python - <<'PY'
import bpy
import boto3
import gradio
import runpod
import spaces
import torch
from pytorch3d.transforms import Transform3d
from torch_cluster import fps
assert torch.version.cuda == "12.1"
assert bpy.app.version[:2] == (4, 3)
assert hasattr(gradio, "CheckboxGroup") and hasattr(spaces, "GPU")
assert "export_rest_position_armature" in bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
PY

WORKDIR /opt/worker
COPY handler.py run_mia.py ./
CMD ["python", "handler.py"]
