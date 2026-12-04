"""RunPod Small-Music worker using the official CPU CLI."""

from contextlib import closing
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import wave

from gpu_handler import parse_input


SCRIPTS = Path("/opt/stable-audio/optimized/tflite/scripts")
PRECISION = "w8a8"
THREADS = 4
REFERENCE_PREFIX = "stable-audio/references/"
REFERENCE_FORMATS = {"audio/wav": "wav", "audio/mpeg": "mp3"}
MAX_REFERENCE_BYTES = 40 * 1024 * 1024
UPLOAD_URL_SECONDS = 600
SAMPLE_RATE = 44100
SAMPLES_PER_LATENT = 4096


def reference_options(data, seconds):
    reference_id = data.get("reference_id")
    if reference_id is None:
        if any(key in data for key in ("reference_id", "strength", "inpaint_range")):
            raise ValueError("reference_id is required for reference generation")
        return None, None, None
    if not isinstance(reference_id, str) or not re.fullmatch(r"[a-f0-9]{64}", reference_id):
        raise ValueError("reference_id must be returned by create_reference_upload")

    if "inpaint_range" in data:
        span = data["inpaint_range"]
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(value) not in (int, float) for value in span)
            or not 0 <= span[0] < span[1] <= seconds
            or round(span[1] * SAMPLE_RATE / SAMPLES_PER_LATENT)
            <= round(span[0] * SAMPLE_RATE / SAMPLES_PER_LATENT)
        ):
            raise ValueError("inpaint_range must be [start, end] in seconds within the output")
        if "strength" in data:
            raise ValueError("strength is only supported for variations")
        return reference_id, None, span

    strength = data.get("strength", 0.65)
    if type(strength) not in (int, float) or not 0.01 <= strength <= 1:
        raise ValueError("strength must be between 0.01 and 1")
    return reference_id, strength, None


class CpuMusicWorker:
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

    def create_reference_upload(self, data, reference_id):
        content_type = data.get("content_type")
        size = data.get("size_bytes")
        if not isinstance(content_type, str) or content_type not in REFERENCE_FORMATS:
            raise ValueError("content_type must be audio/wav or audio/mpeg")
        if type(size) is not int or not 1 <= size <= MAX_REFERENCE_BYTES:
            raise ValueError("size_bytes must be between 1 and 41943040")

        url = self.storage.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.bucket,
                "Key": REFERENCE_PREFIX + reference_id,
                "ContentType": content_type,
                "ContentLength": size,
                "IfNoneMatch": "*",
            },
            ExpiresIn=UPLOAD_URL_SECONDS,
        )
        return {
            "reference_id": reference_id,
            "upload_url": url,
            "upload_method": "PUT",
            "upload_headers": {"Content-Type": content_type, "If-None-Match": "*"},
            "upload_url_expires_in": UPLOAD_URL_SECONDS,
        }

    def load_reference(self, reference_id, directory, seconds):
        from botocore.exceptions import ClientError

        try:
            result = self.storage.get_object(Bucket=self.bucket, Key=REFERENCE_PREFIX + reference_id)
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404", "NotFound"):
                raise ValueError("reference audio was not uploaded") from error
            raise

        source = directory / "reference-upload"
        with closing(result["Body"]) as body:
            audio_format = REFERENCE_FORMATS.get(result.get("ContentType"))
            if audio_format is None or not 1 <= result["ContentLength"] <= MAX_REFERENCE_BYTES:
                raise ValueError("reference must be a WAV or MP3 file no larger than 40 MiB")
            with source.open("wb") as file:
                while chunk := body.read(1024 * 1024):
                    file.write(chunk)

        reference_wav = directory / "reference.wav"
        try:
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error",
                    "-protocol_whitelist", "file", "-f", audio_format, "-i", str(source),
                    "-map", "0:a:0", "-t", str(seconds), "-ar", str(SAMPLE_RATE),
                    "-ac", "2", "-c:a", "pcm_s16le", str(reference_wav),
                ],
                check=True, timeout=30, stderr=subprocess.PIPE,
            )
            with wave.open(str(reference_wav), "rb") as wav:
                frames = wav.getnframes()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, wave.Error, EOFError) as error:
            raise ValueError("reference audio could not be decoded") from error
        if not frames:
            raise ValueError("reference audio is empty")
        return reference_wav, frames

    def handle(self, job):
        job_key = hashlib.sha256(job["id"].encode()).hexdigest()
        data = job.get("input")
        try:
            if isinstance(data, dict):
                operation = data.get("operation", "generate")
                if operation == "create_reference_upload":
                    return self.create_reference_upload(data, job_key)
                if operation != "generate":
                    raise ValueError("operation must be generate or create_reference_upload")
            prompt, seconds, seed = parse_input(data, job_key)
            reference_id, strength, span = reference_options(data, seconds)
        except ValueError as error:
            return {"error": str(error)}

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            wav_path = directory / "result.wav"
            command = [
                sys.executable, str(SCRIPTS / "sa3_tflite.py"), f"--prompt={prompt}",
                "--dit", "sm-music", "--decoder", "same-s", "--precision", PRECISION,
                "--seconds", str(seconds), "--seed", str(seed), "--threads", str(THREADS),
                "--out", str(wav_path),
            ]
            mode = "text_to_audio"
            if reference_id is not None:
                try:
                    reference_wav, frames = self.load_reference(reference_id, directory, seconds)
                    if span is not None and frames < seconds * SAMPLE_RATE:
                        raise ValueError("inpainting requires reference audio at least as long as seconds")
                except ValueError as error:
                    return {"error": str(error)}
                command.extend(["--init-audio", str(reference_wav)])
                if span is None:
                    command.extend(["--init-noise-level", str(strength)])
                    mode = "audio_to_audio"
                else:
                    command.extend(["--inpaint-range", f"{span[0]},{span[1]}"])
                    mode = "inpaint"

            started = time.perf_counter()
            subprocess.run(command, check=True, timeout=180)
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
            "mode": mode,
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

    worker = CpuMusicWorker()
    start({"handler": worker.handle})
