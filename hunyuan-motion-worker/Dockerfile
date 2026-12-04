FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    USE_HF_MODELS=0

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git git-lfs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/hy-motion
COPY hunyuan-motion-worker/requirements.txt /tmp/hy-motion-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/hy-motion-requirements.txt \
    && python -m pip check

ARG HY_MOTION_REF=c71ea6c694d8f221c742ff435d9447fa88f91707
RUN git init . \
    && git lfs install --local \
    && git remote add origin https://github.com/Tencent-Hunyuan/HY-Motion-1.0.git \
    && git fetch --depth=1 origin "$HY_MOTION_REF" \
    && GIT_LFS_SKIP_SMUDGE=1 git checkout --detach FETCH_HEAD \
    && git lfs pull --include='stats/*.npy,scripts/gradio/static/assets/dump_wooden/*.bin' origin \
    && rm -rf .git

COPY hunyuan-motion-worker/no-embedded-textures.patch /tmp/no-embedded-textures.patch
RUN git apply /tmp/no-embedded-textures.patch
COPY hunyuan-motion-worker/handler.py hunyuan-motion-worker/check_fbx.py ./
RUN python check_fbx.py

CMD ["python", "-u", "handler.py"]
