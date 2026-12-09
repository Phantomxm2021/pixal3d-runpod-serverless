# syntax=docker/dockerfile:1
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    YOLO_CONFIG_DIR=/tmp/flowhmr-yolo \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    FLOWHMR_VIDEO_DEMUXERS=mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi \
    TORCHINDUCTOR_CACHE_DIR=/tmp/flowhmr-inductor \
    TORCHINDUCTOR_COMPILE_THREADS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates ffmpeg git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG FLOWHMR_REF=269e76caad020bd0c02ac6f4eec82ea7a5f3f985
ARG DINOV3_REF=6876159a11b4df116f30f667f8c9888617df0751
WORKDIR /opt/flowhmr
RUN git init . \
    && git fetch --depth=1 https://github.com/flowhmr/flowhmr.git "${FLOWHMR_REF}" \
    && git checkout --detach FETCH_HEAD \
    && git submodule update --init --depth=1 -- third_party/sam-3d-body \
    && git init /opt/dinov3 \
    && git -C /opt/dinov3 fetch --depth=1 https://github.com/facebookresearch/dinov3.git "${DINOV3_REF}" \
    && git -C /opt/dinov3 checkout --detach FETCH_HEAD \
    && sed -i 's#"facebookresearch/dinov3"#"/opt/dinov3"#; s#source="github"#source="local"#' \
       third_party/sam-3d-body/sam_3d_body/models/backbones/dinov3.py \
    && rm -rf /opt/dinov3/.git \
    && python tools/setup_pi4_camera.py \
    && mkdir -p assets/body_models \
    && python -c "from urllib.request import urlretrieve; urlretrieve('https://raw.githubusercontent.com/zju3dv/GVHMR/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt', 'assets/body_models/smpl_neutral_J_regressor.pt')"

# Use the upstream CUDA stack and retain NumPy 1.x compatibility with OpenCV.
RUN printf '%s\n' 'numpy==1.26.4' 'opencv-python==4.11.0.86' 'opencv-python-headless==4.11.0.86' >/tmp/flowhmr-constraints.txt \
    && pip install --no-cache-dir -c /tmp/flowhmr-constraints.txt \
        -r requirements.txt -r tools/web/requirements.txt \
        boto3==1.44.17 runpod==2.4.1 pycolmap==3.12.6 \
    && pip install --no-cache-dir --index-url https://gitlab.inria.fr/api/v4/projects/18692/packages/pypi/simple fbxsdkpy==2020.1.post2 \
    && pip check

COPY inference.patch /tmp/flowhmr-inference.patch
RUN git apply /tmp/flowhmr-inference.patch && rm -rf .git /tmp/flowhmr-inference.patch
COPY handler.py ./
RUN python -c 'import fbx, runpod, pycolmap; import flowhmr.pipeline.v2m_inference; from flowhmr.utils.runtime_sam_features import Sam3DTokenExtractor; import handler'

CMD ["python", "-u", "handler.py"]
