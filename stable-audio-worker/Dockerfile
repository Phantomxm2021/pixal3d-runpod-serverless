FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AWS_EC2_METADATA_DISABLED=true

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
        'torch==2.7.1+cu126' 'torchaudio==2.7.1+cu126' \
    && python -m pip install -r requirements.txt \
    && python -m pip check

COPY handler.py .
RUN python -c 'import boto3, soundfile, torch; from runpod.serverless import start; from stable_audio_3 import StableAudioModel; import handler; assert torch.version.cuda == "12.6"'

CMD ["python", "-u", "handler.py"]
