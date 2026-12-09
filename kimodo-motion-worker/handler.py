import hashlib
import logging
import os
import secrets
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

from motion_constraints import (
    RIGHT_SWORD_SLASH, authored_motion_constraints, parse_motion_control, parse_motion_edit,
    right_sword_slash, sword_slash_metrics, sword_slash_passes,
)

MODEL = "Kimodo-SOMA-RP-v1.2"
LICENSE_URL = "https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2/blob/0e3c89024d896064b6851201373f7834784a386b/LICENSE"
ENCODER_REPO_CACHE = "models--meta-llama--Meta-Llama-3-8B-Instruct"
RUNPOD_HUB_CACHE = Path("/runpod-volume/huggingface-cache/hub")
FBX_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
SIGNED_URL_TTL = 3600
GPU_LOCK = Lock()


def parse_input(payload):
    if not isinstance(payload, dict):
        raise ValueError("input must be an object")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1000:
        raise ValueError("prompt must contain 1 to 1000 characters")
    seconds = payload.get("seconds", 4)
    if type(seconds) not in (int, float) or not 0.7 <= seconds <= 10:
        raise ValueError("seconds must be a number from 0.7 to 10")
    seed = payload.get("seed")
    if seed is None:
        seed = secrets.randbits(32)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 to 4294967295")
    constraint = payload.get("motion_constraint")
    if ("motion_constraint" in payload and constraint != RIGHT_SWORD_SLASH) or (constraint and seconds < 1.5):
        raise ValueError("right-hand slash constraints require 1.5 to 10 seconds")
    edit = None
    if "motion_edit" in payload:
        if constraint != RIGHT_SWORD_SLASH:
            raise ValueError("right-hand editing requires the sword slash constraint")
        edit = parse_motion_edit(payload["motion_edit"])
    control = None
    if "motion_control" in payload:
        if constraint is not None or edit is not None:
            raise ValueError("use one motion constraint format per request")
        control = parse_motion_control(payload["motion_control"], seconds)
    return prompt.strip(), float(seconds), seed, constraint, edit, control


@lru_cache(maxsize=1)
def load_runtime():
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE
    from kimodo import load_model

    if not torch.cuda.is_available():
        raise RuntimeError("Kimodo requires a CUDA GPU")
    # Reuse a pre-provisioned encoder cache when Runpod's Model field is set.
    # Keep the rest of the Hub cache writable for the public LLM2Vec adapters.
    encoder = RUNPOD_HUB_CACHE / ENCODER_REPO_CACHE
    destination = Path(HF_HUB_CACHE) / ENCODER_REPO_CACHE
    if (encoder / "refs/main").is_file() and not destination.exists() and not destination.is_symlink():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(encoder, target_is_directory=True)
    return load_model(MODEL, device="cuda:0")


@lru_cache(maxsize=1)
def output_storage():
    import boto3
    from botocore.config import Config

    bucket = os.environ["KIMODO_OUTPUT_BUCKET"]
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["KIMODO_OUTPUT_ENDPOINT_URL"],
        region_name=os.environ.get("AWS_DEFAULT_REGION", "auto"),
        config=Config(
            signature_version="s3v4",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    return client, bucket


def export_fbx(bvh, fbx, fps, frames):
    subprocess.run(
        [
            "blender", "--background", "--factory-startup", "--python-exit-code", "1",
            "--python", str(Path(__file__).with_name("export_fbx.py")),
            "--", str(bvh), str(fbx), str(fps), str(frames),
        ],
        check=True,
        timeout=90,
    )
    with fbx.open("rb") as stream:
        if stream.read(len(FBX_MAGIC)) != FBX_MAGIC:
            raise RuntimeError("Blender did not produce a binary FBX")


def upload_fbx(client, bucket, path, job_id):
    job_key = hashlib.sha256(job_id.encode("utf-8")).hexdigest()
    key = f"kimodo-motion/{job_key}.fbx"
    with path.open("rb") as stream:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=stream,
            ContentType="application/octet-stream",
            ContentDisposition='attachment; filename="motion.fbx"',
        )
    return client.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=SIGNED_URL_TTL
    )


def handler(job):
    try:
        prompt, seconds, seed, constraint, edit, control = parse_input(job.get("input"))
    except ValueError as exc:
        return {"error": str(exc)}

    import torch
    from kimodo.exports.bvh import save_motion_bvh
    from kimodo.skeleton import global_rots_to_local_rots
    from kimodo.tools import seed_everything

    client, bucket = output_storage()
    with tempfile.TemporaryDirectory(prefix="kimodo-motion-") as directory:
        bvh = Path(directory) / "motion.bvh"
        fbx = Path(directory) / "motion.fbx"
        metrics = None
        with GPU_LOCK, torch.no_grad():
            started = perf_counter()
            model = load_runtime()
            load_ms = round((perf_counter() - started) * 1000)
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            fps = int(model.fps)
            frames = int(seconds * fps + .5)
            seed_everything(seed)
            constraints = right_sword_slash(model.skeleton, frames, edit) if constraint else []
            if control is not None:
                constraints = authored_motion_constraints(model.skeleton, frames, control)
            motion = model(
                prompt,
                frames,
                num_denoising_steps=100,
                num_samples=1,
                post_processing=True,
                constraint_lst=constraints,
            )
            skeleton = model.output_skeleton.to("cuda:0")
            if constraint:
                metrics = sword_slash_metrics(motion["posed_joints"][0], skeleton, edit)
                if not sword_slash_passes(metrics, edit):
                    logging.info("Constrained motion missed its acceptance criteria: %s", metrics)
                    return {"error": "右手未完成横扫，或身体转向过多。", "motion_constraint": constraint, "constraint_metrics": metrics}
            save_motion_bvh(
                bvh,
                global_rots_to_local_rots(motion["global_rot_mats"][0], skeleton),
                motion["posed_joints"][0, :, skeleton.root_idx, :],
                skeleton=skeleton,
                fps=fps,
                standard_tpose=True,
            )
            frames = motion["posed_joints"].shape[1]
            peak_vram_mib = round(torch.cuda.max_memory_allocated() / 2**20)
            del motion
            inference_ms = round((perf_counter() - started) * 1000)

        export_fbx(bvh, fbx, fps, frames)
        generation_ms = round((perf_counter() - started) * 1000)
        size = fbx.stat().st_size
        started = perf_counter()
        fbx_url = upload_fbx(client, bucket, fbx, job["id"])
        delivery_ms = round((perf_counter() - started) * 1000)

    logging.info("Uploaded a %s-frame SOMA FBX (%s bytes)", frames, size)
    return {
        "model": MODEL,
        "skeleton": "somaskel77",
        "filename": "motion.fbx",
        "fbx_url": fbx_url,
        "url_expires_in_seconds": SIGNED_URL_TTL,
        "bytes": size,
        "frames": frames,
        "fps": fps,
        "seconds": frames / fps,
        "seed": seed,
        "load_ms": load_ms,
        "inference_ms": inference_ms,
        "generation_ms": generation_ms,
        "delivery_ms": delivery_ms,
        "gpu": torch.cuda.get_device_name(),
        "peak_vram_mib": peak_vram_mib,
        "license_url": LICENSE_URL,
        **({"motion_constraint": constraint, "constraint_metrics": metrics} if metrics is not None else {}),
        **({"motion_edit_applied": True} if edit is not None else {}),
        **({"motion_control_applied": True} if control is not None else {}),
    }


if __name__ == "__main__":
    import runpod

    logging.basicConfig(level=logging.INFO)
    runpod.serverless.start({"handler": handler})
