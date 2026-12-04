FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AWS_EC2_METADATA_DISABLED=true \
    HF_HUB_DOWNLOAD_TIMEOUT=60

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN git init /opt/stable-audio \
    && git -C /opt/stable-audio fetch --depth=1 https://github.com/Stability-AI/stable-audio-3.git 4007b6f2987bcb760626c2b4ae3e3541753984e9 \
    && git -C /opt/stable-audio checkout --detach FETCH_HEAD \
    && python -m pip install -r /opt/stable-audio/optimized/tflite/requirements.txt runpod==2.4.1 boto3==1.44.17 \
    && python -m pip check \
    && python /opt/stable-audio/optimized/tflite/scripts/sa3_tflite.py --help >/dev/null

COPY stable-audio-worker/handler.py gpu_handler.py
COPY stable-audio-cpu-benchmark/handler.py .

CMD ["python", "-u", "handler.py"]
