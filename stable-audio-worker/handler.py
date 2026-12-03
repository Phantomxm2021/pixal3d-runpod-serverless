"""RunPod queue worker for Stable Audio 3 text-to-audio."""

import hashlib
import io
import logging
import os
import time


def parse_input(data, job_key):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")

    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 2000:
        raise ValueError("prompt must contain 1 to 2000 characters")

    seconds = data.get("seconds", 60)
    if type(seconds) is not int or not 1 <= seconds <= 120:
        raise ValueError("seconds must be an integer from 1 to 120")

    seed = data.get("seed", int(job_key[:8], 16))
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")

    return prompt.strip(), seconds, seed


class AudioWorker:
    def __init__(self):
        import boto3
        import torch
        from botocore.config import Config
        from stable_audio_3 import StableAudioModel

        self.variant = os.environ.get("STABLE_AUDIO_MODEL", "small-music")
        if self.variant not in {"small-music", "small-sfx"}:
            raise ValueError("STABLE_AUDIO_MODEL must be small-music or small-sfx")
        self.bucket = os.environ["STABLE_AUDIO_OUTPUT_BUCKET"]
        self.storage = boto3.client(
            "s3",
            endpoint_url=os.environ.get("STABLE_AUDIO_OUTPUT_ENDPOINT_URL"),
            config=Config(signature_version="s3v4", request_checksum_calculation="when_required"),
        )

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for this worker")

        started = time.perf_counter()
        self.model = StableAudioModel.from_pretrained(self.variant, device="cuda")
        logging.info("Loaded %s in %.1f seconds", self.variant, time.perf_counter() - started)

    def handle(self, job):
        import soundfile

        job_key = hashlib.sha256(job["id"].encode()).hexdigest()
        try:
            prompt, seconds, seed = parse_input(job.get("input"), job_key)
        except ValueError as error:
            return {"error": str(error)}

        started = time.perf_counter()
        audio = self.model.generate(prompt=prompt, duration=seconds, seed=seed)
        samples = audio[0].detach().cpu().numpy().T
        sample_rate = self.model.model_config["sample_rate"]
        generation_ms = round((time.perf_counter() - started) * 1000)

        if len(samples) != seconds * sample_rate:
            raise RuntimeError("Generated audio length does not match the request")

        started = time.perf_counter()
        key = f"stable-audio/{self.variant}/{job_key}.wav"
        with io.BytesIO() as wav:
            soundfile.write(wav, samples, sample_rate, format="WAV", subtype="PCM_16")
            wav.seek(0)
            self.storage.put_object(Bucket=self.bucket, Key=key, Body=wav, ContentType="audio/wav")
        audio_url = self.storage.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=3600
        )

        return {
            "audio_url": audio_url,
            "model": self.variant,
            "seconds": seconds,
            "seed": seed,
            "sample_rate": sample_rate,
            "generation_ms": generation_ms,
            "delivery_ms": round((time.perf_counter() - started) * 1000),
        }


if __name__ == "__main__":
    from runpod.serverless import start

    logging.basicConfig(level=logging.INFO)
    worker = AudioWorker()
    start({"handler": worker.handle})
