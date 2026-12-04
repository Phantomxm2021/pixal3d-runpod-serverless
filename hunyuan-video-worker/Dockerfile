FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/matting \
    && curl --fail --silent --show-error --location --retry 3 \
        https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx \
        -o /opt/matting/isnet-general-use.onnx \
    && echo '60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a  /opt/matting/isnet-general-use.onnx' | sha256sum -c -

COPY hunyuan-video-worker/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check

COPY hunyuan-video-worker/handler.py hunyuan-video-worker/sprites.py ./
RUN python -c "from diffusers import HunyuanVideo15ImageToVideoPipeline; from sprites import segmenter; assert segmenter().get_inputs()"

CMD ["python", "-u", "handler.py"]
