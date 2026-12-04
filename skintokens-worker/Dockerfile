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

RUN python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install -r /tmp/requirements.txt && python -m pip check

WORKDIR /opt/skintokens
RUN git init . \
    && git fetch --depth=1 https://github.com/VAST-AI-Research/SkinTokens.git 273b691d35989d71cd17ff2895fdc735097b92d1 \
    && git checkout --detach FETCH_HEAD \
    && rm -rf .git assets
COPY inference.patch /tmp/inference.patch
RUN git apply --unidiff-zero /tmp/inference.patch

RUN python - <<'PY'
import shutil
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download(
    "VAST-AI/SkinTokens", revision="79736cad0fd84de384d5eede659b4ebd24effe33",
    allow_patterns=[
        "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt",
        "experiments/skin_vae_2_10_32768/last.ckpt",
    ],
    local_dir=".",
)
hf_hub_download(
    "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
    filename="config.json", local_dir="models/Qwen3-0.6B",
)
shutil.rmtree(".cache", ignore_errors=True)
shutil.rmtree("models/Qwen3-0.6B/.cache", ignore_errors=True)
PY

ENV HF_HUB_OFFLINE=1
COPY export.patch /tmp/export.patch
RUN git apply --unidiff-zero /tmp/export.patch
COPY handler.py runtime.py blender_io.py verify_blender.py ./
RUN python - <<'PY'
import boto3
import bpy
import runpod
import torch

from handler import CHECKPOINT
from src.model.tokenrig import TokenRig
from src.rig_package.parser.bpy import BpyParser

assert torch.version.cuda == "12.8"
assert bpy.app.version[:2] == (4, 3)
assert "import_pack_images" in bpy.ops.import_scene.gltf.get_rna_type().properties.keys()
model = TokenRig.load_from_system_checkpoint(CHECKPOINT)
assert model.transformer.config._attn_implementation == "sdpa"
PY

RUN python verify_blender.py

CMD ["python", "-c", "from handler import start; start()"]
