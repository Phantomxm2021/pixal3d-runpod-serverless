"""Single-request Small-Music benchmark using the official CPU CLI."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import wave

from gpu_handler import parse_input


SCRIPTS = Path("/opt/stable-audio/optimized/tflite/scripts")
PRECISION = "w8a8"
THREADS = 4


class CpuBenchmark:
    def __init__(self):
        import boto3
        from botocore.config import Config

        self.bucket = os.environ["STABLE_AUDIO_OUTPUT_BUCKET"]
        self.storage = boto3.client(
            "s3",
            endpoint_url=os.environ.get("STABLE_AUDIO_OUTPUT_ENDPOINT_URL"),
            config=Config(signature_version="s3v4", request_checksum_calculation="when_required"),
        )

        sys.path.insert(0, str(SCRIPTS))
        from weights import SHARED, dec_rel, dit_rel, ensure_local

        started = time.perf_counter()
        for model_file in (SHARED[0][0], dit_rel("sm-music", PRECISION), dec_rel("same-s", PRECISION)):
            ensure_local(model_file)
        self.weight_setup_ms = round((time.perf_counter() - started) * 1000)

    def handle(self, job):
        job_key = hashlib.sha256(job["id"].encode()).hexdigest()
        try:
            prompt, seconds, seed = parse_input(job.get("input"), job_key)
        except ValueError as error:
            return {"error": str(error)}

        with TemporaryDirectory() as directory:
            wav_path = Path(directory) / "result.wav"
            started = time.perf_counter()
            subprocess.run(
                [
                    sys.executable, str(SCRIPTS / "sa3_tflite.py"), f"--prompt={prompt}",
                    "--dit", "sm-music", "--decoder", "same-s", "--precision", PRECISION,
                    "--seconds", str(seconds), "--seed", str(seed), "--threads", str(THREADS),
                    "--out", str(wav_path),
                ],
                check=True, timeout=180,
            )
            render_ms = round((time.perf_counter() - started) * 1000)

            with wave.open(str(wav_path), "rb") as wav:
                sample_rate = wav.getframerate()
                if wav.getnchannels() != 2 or wav.getnframes() != seconds * sample_rate:
                    raise RuntimeError("Generated WAV is not stereo or has the wrong duration")

            started = time.perf_counter()
            key = f"stable-audio/cpu-benchmark/{job_key}.wav"
            with wav_path.open("rb") as wav:
                self.storage.put_object(Bucket=self.bucket, Key=key, Body=wav, ContentType="audio/wav")
            audio_url = self.storage.generate_presigned_url(
                "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=3600
            )

        return {
            "audio_url": audio_url,
            "model": "small-music",
            "precision": PRECISION,
            "threads": THREADS,
            "seconds": seconds,
            "seed": seed,
            "sample_rate": sample_rate,
            "weight_setup_ms": self.weight_setup_ms,
            "render_ms": render_ms,
            "upload_ms": round((time.perf_counter() - started) * 1000),
        }


if __name__ == "__main__":
    from runpod.serverless import start

    worker = CpuBenchmark()
    start({"handler": worker.handle})
