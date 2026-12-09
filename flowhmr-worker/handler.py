"""Runpod queue worker for video-to-SMPL-H motion."""
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
PUBLIC_CHECKPOINT = "checkpoints/flowhmr_latest/flowhmr_latest.ckpt"
SMPLH_PATH = "assets/body_models/smplh/neutral/model.npz"
RUNPOD_HUB = Path("/runpod-volume/huggingface-cache/hub")
ASSETS = {
    "sam": (
        "facebook/sam-3d-body-dinov3", "11aaa346c7204874a1cbafe3d39a979080b2c55a",
        "ckpts/sam-3d-body-dinov3", ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt"),
    ),
    "flowhmr": (
        "fafsaf1/flowhmr-0.46B", "f5d1888cfd890f1facd0d9530ff9901e619af785",
        "checkpoints", ("flowhmr_latest/flowhmr_latest.ckpt", "flowhmr_latest/config.yml"),
    ),
    "yolo": (
        "Ultralytics/YOLO26", "070ac3c51435984d992ba92eb3f234daf4e4500d",
        "ckpts/yolo26m", ("yolo26m.pt",),
    ),
    "pi4": (
        "yyfz233/Pi4", "85d14bbed019398a5841af5b1cec54fae1f5ca9e",
        "ckpts/pi4", ("model.safetensors",),
    ),
}
INPUT_PREFIX = "flowhmr/input/"
OUTPUT_PREFIX = "flowhmr/"
MAX_VIDEO_BYTES = 128 * 1024 * 1024
MAX_SUPABASE_VIDEO_BYTES = 64 * 1024 * 1024
MAX_SECONDS = 30
URL_TTL = 3600
FPS = 30
VIDEO_DEMUXERS = os.environ.setdefault("FLOWHMR_VIDEO_DEMUXERS", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi")
FBX_HEADER = b"Kaydara FBX Binary  \x00\x1a\x00"
GPU_LOCK = Lock()
LOGGER = logging.getLogger(__name__)


def supabase_video_url(value):
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError("video_url must be a signed BGS MP4 URL")
    address = urlsplit(value)
    key_pattern = r"/storage/v1/object/sign/asset-shed-flowhmr-inputs/flowhmr/input/[a-f0-9]{64}/[a-f0-9-]{36}/[a-f0-9]{64}\.mp4"
    if (address.scheme != "https" or address.netloc != "bgs.phantominfra.com" or address.fragment
            or not re.fullmatch(key_pattern, address.path) or not re.fullmatch(r"token=[A-Za-z0-9._-]+", address.query)
            or any(character.isspace() for character in value)):
        raise ValueError("video_url must be a signed BGS MP4 URL")
    return value


def parse_input(payload):
    if not isinstance(payload, dict):
        raise ValueError("input must be an object")
    video_key = payload.get("video_key")
    if "video_url" in payload:
        if "video_key" in payload:
            raise ValueError("provide one video source")
        video_key = supabase_video_url(payload.get("video_url"))
    elif not isinstance(video_key, str) or not re.fullmatch(
        r"flowhmr/input/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-][A-Za-z0-9_.-]{0,180}",
        video_key,
    ) or len(video_key) > 512:
        raise ValueError(f"video_key must identify an object under {INPUT_PREFIX}")
    camera = payload.get("camera", "pi4")
    if camera not in ("pi4", "static", "simplevo"):
        raise ValueError("camera must be pi4, static, or simplevo")
    camera_interval = payload.get("camera_interval")
    if "camera_interval" in payload and (
        camera != "pi4" or type(camera_interval) is not int or not 1 <= camera_interval <= 30
    ):
        raise ValueError("camera_interval is valid only for pi4 and must be an integer from 1 to 30")
    seed = payload.get("seed", 0)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 to 4294967295")
    chunk = payload.get("sam_chunk_size", int(os.environ.get("FLOWHMR_SAM_CHUNK_SIZE", "16")))
    if type(chunk) is not int or chunk not in (4, 8, 16, 32):
        raise ValueError("sam_chunk_size must be 4, 8, 16, or 32")
    export_fbx = payload.get("export_fbx", True)
    if type(export_fbx) is not bool:
        raise ValueError("export_fbx must be a boolean")
    return video_key, camera, camera_interval, seed, chunk, export_fbx


@lru_cache(maxsize=1)
def object_storage():
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=os.environ["FLOWHMR_OUTPUT_ENDPOINT_URL"],
        region_name=os.environ.get("AWS_DEFAULT_REGION", "auto"),
        config=Config(
            signature_version="s3v4",
            connect_timeout=10,
            read_timeout=45,
            retries={"mode": "standard", "total_max_attempts": 3},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    return client, os.environ["FLOWHMR_OUTPUT_BUCKET"]


def fetch_object(client, bucket, key, path, size_limit, label):
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        result = client.get_object(Bucket=bucket, Key=key)
        with result["Body"] as body:
            if not 0 < result["ContentLength"] <= size_limit:
                raise ValueError(f"{label} must be nonempty and at most {size_limit // 1024**2} MiB")
            with path.open("wb") as output:
                shutil.copyfileobj(body, output, length=1024**2)
            if path.stat().st_size != result["ContentLength"]:
                raise RuntimeError(f"{label} download was incomplete")
    except (BotoCoreError, ClientError) as error:
        code = getattr(error, "response", {}).get("Error", {}).get("Code", type(error).__name__)
        raise RuntimeError(f"{label} could not be read from private R2 ({code})") from None


class NoVideoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_supabase_video(url, path):
    digest = hashlib.sha256()
    total = 0
    expected = Path(urlsplit(url).path).stem
    opener = build_opener(NoVideoRedirect())
    try:
        request = Request(url, headers={"Accept": "video/mp4", "User-Agent": "FlowHMR-RunPod/1.0"})
        with opener.open(request, timeout=25) as response, path.open("wb") as output:
            length = int(response.headers.get("Content-Length", 0))
            if not 0 <= length <= MAX_SUPABASE_VIDEO_BYTES:
                raise ValueError("Input video exceeds 64 MiB")
            while chunk := response.read(1024**2):
                total += len(chunk)
                if total > MAX_SUPABASE_VIDEO_BYTES:
                    raise ValueError("Input video exceeds 64 MiB")
                digest.update(chunk)
                output.write(chunk)
    except HTTPError as error:
        raise RuntimeError(f"Input video could not be downloaded from private BGS storage (HTTP {error.code})") from None
    except (URLError, OSError):
        raise RuntimeError("Input video could not be downloaded from private BGS storage") from None
    if not total or (length and length != total) or digest.hexdigest() != expected:
        raise ValueError("Input video download does not match the uploaded MP4")


def video_duration(path):
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-protocol_whitelist", "file",
                "-format_whitelist", VIDEO_DEMUXERS,
                "-select_streams", "v:0", "-show_entries", "stream=width,height,duration:format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=20, check=True,
        )
        probe = json.loads(result.stdout)
        stream = probe["streams"][0]
        duration = float(stream.get("duration") or probe["format"]["duration"])
        width, height = stream["width"], stream["height"]
    except (subprocess.SubprocessError, KeyError, IndexError, TypeError, ValueError):
        raise ValueError("video could not be read or has no known duration") from None
    if not math.isfinite(duration) or not 10 / FPS <= duration <= MAX_SECONDS + 0.05:
        raise ValueError(f"video must run from 10 frames at {FPS} fps to {MAX_SECONDS} seconds")
    if min(width, height) <= 0 or max(width, height) > 1920 or min(width, height) > 1080:
        raise ValueError("video resolution must fit 1920×1080 or 1080×1920")
    return duration


@lru_cache(maxsize=None)
def prepare_hf_asset(name):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    model, revision, directory, files = ASSETS[name]
    target = ROOT / directory
    if all((target / name).is_file() for name in files):
        return
    source = RUNPOD_HUB / f"models--{model.replace('/', '--')}" / "snapshots" / revision
    if not all((source / name).is_file() for name in files):
        try:
            source = Path(snapshot_download(model, revision=revision, allow_patterns=files, token=None if name == "sam" else False))
        except GatedRepoError:
            raise RuntimeError("HF_TOKEN requires approved access to facebook/sam-3d-body-dinov3") from None
    for filename in files:
        source_file = source / filename
        if not source_file.is_file():
            raise RuntimeError(f"Pinned model is missing {model}/{filename}")
        destination = target / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file():
            destination.unlink(missing_ok=True)
            destination.symlink_to(source_file.resolve())


def prepare_smplh():
    target = ROOT / SMPLH_PATH
    if target.is_file():
        return
    model_key = os.environ.get("FLOWHMR_SMPLH_R2_KEY")
    if not model_key:
        raise RuntimeError("Set FLOWHMR_SMPLH_R2_KEY to the authorized SMPL-H neutral model.npz")
    client, bucket = object_storage()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "model.npz"
        fetch_object(client, bucket, model_key, staged, 128 * 1024**2, "SMPL-H neutral model")
        with staged.open("rb") as stream:
            if stream.read(4) != b"PK\x03\x04":
                raise RuntimeError("SMPL-H neutral model is not an NPZ file")
        staged.replace(target)


@lru_cache(maxsize=1)
def load_runtime():
    import torch
    from flowhmr.pipeline.v2m_inference import V2MInferenceEngine
    from huggingface_hub.utils import tqdm as hub_progress

    if not torch.cuda.is_available():
        raise RuntimeError("FlowHMR requires a CUDA worker")
    prepare_smplh()
    # Concurrent snapshot downloads must share an initialized progress lock.
    hub_progress.get_lock()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(prepare_hf_asset, ("flowhmr", "yolo", "sam")))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    checkpoint = ROOT / PUBLIC_CHECKPOINT
    return V2MInferenceEngine.build(
        ckpt=str(checkpoint), model_cfg_path=str(checkpoint.with_name("config.yml")), device="cuda:0",
        validation_steps=20, postprocess=False, detector_backend="yolo26m",
    )


@lru_cache(maxsize=1)
def fbx_exporter():
    from flowhmr.core.export.smplh2fbx import SMPLH2FBX

    return SMPLH2FBX(obj_template_path=None)


def upload_artifact(client, bucket, path, job_key):
    extension = path.suffix[1:]
    key = f"{OUTPUT_PREFIX}{job_key}.{extension}"
    with path.open("rb") as stream:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=stream,
            ContentType="application/octet-stream",
            ContentDisposition=f'attachment; filename="motion.{extension}"',
        )
    return client.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=URL_TTL,
    )


def elapsed_ms(started):
    return round((perf_counter() - started) * 1000)


def run_motion(path, directory, *, seed, camera, interval, chunk, duration, export_fbx):
    import numpy as np
    import torch
    from flowhmr.utils.sam_compile import _contains_out_of_memory

    with GPU_LOCK:
        load_started = perf_counter()
        engine = load_runtime()
        if camera == "pi4":
            prepare_hf_asset("pi4")
        load_ms = elapsed_ms(load_started)
        # Original attention is faster on short clips. Query batching limits the long-clip peak.
        engine.pipeline.motion_transformer.attention_backend = "query_batched" if duration > 12 else "original"
        torch.cuda.reset_peak_memory_stats()
        gpu_started = perf_counter()
        stage_times = {}
        stage_starts = {}
        current_stage = None

        def progress(stage, percent, _message):
            nonlocal current_stage
            current_stage = stage.value
            if percent == 0:
                stage_starts[current_stage] = perf_counter()
            elif percent == 100:
                stage_times[current_stage] = elapsed_ms(stage_starts[current_stage])

        with torch.no_grad():
            while True:
                try:
                    output = Path(engine.process_video(
                        str(path), str(directory), seed=seed, cfg_scale=1.0, max_frames=MAX_SECONDS * FPS,
                        camera_backend=camera, vggt_frame_interval=interval, sam_chunk_size=chunk,
                        progress_callback=progress, write_fbx=False, cache_features=False,
                    ))
                    break
                except Exception as error:
                    if not _contains_out_of_memory(error):
                        raise
                    if current_stage != "feature_extract" or chunk <= 4:
                        raise RuntimeError(f"CUDA memory exhausted during {current_stage or 'setup'}") from None
                # Leave the exception scope so its traceback releases the failed tensors.
                chunk //= 2
                torch.cuda.empty_cache()
                LOGGER.warning("SAM ran out of memory. Retrying with chunk %s.", chunk)

        torch.cuda.synchronize()
        inference_ms = elapsed_ms(gpu_started)
        peak_vram = round(torch.cuda.max_memory_allocated() / 1024**2)
        export_started = perf_counter()
        motion_path = output / f"{path.stem}_seed{seed}_origin.npz"
        artifacts = [motion_path]
        with np.load(motion_path, allow_pickle=False) as motion:
            frames = int(motion["num_frames"])
            if frames < 1 or motion["poses"].shape != (frames, 52, 3) or motion["trans"].shape != (frames, 3):
                raise RuntimeError("FlowHMR produced malformed SMPL-H motion")
            if not np.isfinite(motion["poses"]).all() or not np.isfinite(motion["trans"]).all():
                raise RuntimeError("FlowHMR produced non-finite motion")
            if export_fbx:
                fbx_path = motion_path.with_suffix(".fbx")
                fbx_exporter().convert_npz_to_fbx(motion, str(fbx_path), export_mesh=False)
                with fbx_path.open("rb") as stream:
                    if stream.read(len(FBX_HEADER)) != FBX_HEADER:
                        raise RuntimeError("FlowHMR did not produce a binary FBX")
                artifacts.append(fbx_path)
        metrics = {
            "frames": frames, "fps": FPS, "seconds": frames / FPS,
            "seed": seed, "camera": camera, "camera_interval": interval if camera != "static" else None,
            "sam_chunk_size": chunk, "gpu": torch.cuda.get_device_name(),
            "peak_vram_mib": peak_vram, "load_ms": load_ms, "inference_ms": inference_ms,
            "stage_ms": stage_times, "export_ms": elapsed_ms(export_started),
        }
    return artifacts, metrics


def handler(job):
    try:
        video_key, camera, interval, seed, chunk, export_fbx = parse_input(job.get("input"))
        client, bucket = object_storage()
        job_key = hashlib.sha256(job["id"].encode("utf-8")).hexdigest()
        with tempfile.TemporaryDirectory(prefix="flowhmr-") as directory:
            directory = Path(directory)
            path = directory / "source.video"
            started = perf_counter()
            if video_key.startswith("https://"):
                fetch_supabase_video(video_key, path)
            else:
                fetch_object(client, bucket, video_key, path, MAX_VIDEO_BYTES, "Input video")
            duration = video_duration(path)
            download_ms = elapsed_ms(started)
            if interval is None:
                # For long clips, limit Pi4 to roughly 48 sampled frames by default.
                interval = max(8, math.ceil(duration * FPS / 47))
            if camera == "simplevo":
                interval = 8
            artifacts, metrics = run_motion(
                path, directory, seed=seed, camera=camera, interval=interval,
                chunk=chunk, duration=duration, export_fbx=export_fbx,
            )
            started = perf_counter()
            urls = {f"{artifact.suffix[1:]}_url": upload_artifact(client, bucket, artifact, job_key)
                    for artifact in artifacts}
            return {"model": "flowhmr_latest", "skeleton": "SMPL-H", **metrics, **urls,
                    "download_ms": download_ms, "delivery_ms": elapsed_ms(started),
                    "url_expires_in_seconds": URL_TTL,
                    "bytes": sum(artifact.stat().st_size for artifact in artifacts)}
    except (ValueError, RuntimeError) as error:
        return {"error": str(error)}


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
