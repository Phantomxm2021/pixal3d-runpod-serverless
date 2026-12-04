import base64
import logging
import secrets
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

MODEL = "HY-Motion-1.0"
MODEL_REPO = "tencent/HY-Motion-1.0"
MODEL_REVISION = "620dd559f8d964aac2f82f1204fe6a35ad8ad14d"
CLIP_REPO = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
QWEN_REPO = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
RUNPOD_HUB_CACHE = Path("/runpod-volume/huggingface-cache/hub")
LICENSE_URL = f"https://huggingface.co/{MODEL_REPO}/blob/{MODEL_REVISION}/LICENSE.txt"
FBX_MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
MAX_FBX_BYTES = 6_000_000
GPU_LOCK = Lock()


def prepare_models():
    from huggingface_hub import snapshot_download

    settings = dict(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        allow_patterns=[f"{MODEL}/config.yml", f"{MODEL}/latest.ckpt"],
    )
    motion = Path(snapshot_download(**settings)) / MODEL
    snapshot_download(
        repo_id=CLIP_REPO,
        revision=CLIP_REVISION,
        allow_patterns=["*.json", "merges.txt", "model.safetensors"],
        local_dir="ckpts/clip-vit-large-patch14",
    )

    qwen = RUNPOD_HUB_CACHE / "models--Qwen--Qwen3-8B" / "snapshots" / QWEN_REVISION
    qwen_files = [
        "config.json", "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json",
        *(f"model-{index:05d}-of-00005.safetensors" for index in range(1, 6)),
    ]
    if not all((qwen / name).is_file() for name in qwen_files):
        qwen = Path(snapshot_download(
            repo_id=QWEN_REPO,
            revision=QWEN_REVISION,
            allow_patterns=["*.json", "merges.txt", "*.safetensors"],
        ))
    qwen_link = Path("ckpts/Qwen3-8B")
    if not qwen_link.is_symlink():
        qwen_link.symlink_to(qwen, target_is_directory=True)
    return motion


@lru_cache(maxsize=1)
def get_runtime():
    import torch
    from hymotion.utils.t2m_runtime import T2MRuntime

    if not torch.cuda.is_available():
        raise RuntimeError("HY-Motion requires a CUDA GPU")
    motion = prepare_models()
    runtime = T2MRuntime(
        config_path=str(motion / "config.yml"),
        ckpt_name=str(motion / "latest.ckpt"),
        device_ids=[0],
        disable_prompt_engineering=True,
    )
    if not runtime.fbx_available:
        raise RuntimeError("HY-Motion FBX exporter failed to initialize")
    return runtime


def parse_input(payload):
    if not isinstance(payload, dict):
        raise ValueError("input must be an object")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1000:
        raise ValueError("prompt must contain 1 to 1000 characters")
    seconds = payload.get("seconds", 4)
    if type(seconds) not in (int, float) or not 0.7 <= seconds <= 12:
        raise ValueError("seconds must be a number from 0.7 to 12")
    seed = payload.get("seed")
    if seed is None:
        seed = secrets.randbits(32)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 to 4294967295")
    return prompt.strip(), float(seconds), seed


def handler(job):
    try:
        prompt, seconds, seed = parse_input(job.get("input"))
    except ValueError as exc:
        return {"error": str(exc)}

    with GPU_LOCK, tempfile.TemporaryDirectory(prefix="hy-motion-") as output_dir:
        runtime = get_runtime()
        started = perf_counter()
        _, files, motion = runtime.generate_motion(
            text=prompt,
            seeds_csv=str(seed),
            duration=seconds,
            cfg_scale=5.0,
            output_format="fbx",
            output_dir=output_dir,
            output_filename="motion",
        )
        elapsed_ms = round((perf_counter() - started) * 1000)
        fbx = next((Path(name) for name in files if Path(name).suffix == ".fbx"), None)
        if fbx is None or fbx.stat().st_size > MAX_FBX_BYTES:
            raise RuntimeError("FBX export failed or exceeded the inline size limit")
        data = fbx.read_bytes()
        if not data.startswith(FBX_MAGIC):
            raise RuntimeError("FBX export did not produce a valid binary header")
        frames = motion["rot6d"].shape[1]

    logging.info("Generated %s frames and %s bytes in %s ms", frames, len(data), elapsed_ms)
    return {
        "model": MODEL,
        "filename": "motion.fbx",
        "fbx_base64": base64.b64encode(data).decode("ascii"),
        "bytes": len(data),
        "frames": frames,
        "fps": 30,
        "seconds": frames / 30,
        "seed": seed,
        "generation_ms": elapsed_ms,
        "license_url": LICENSE_URL,
    }


if __name__ == "__main__":
    import runpod

    logging.basicConfig(level=logging.INFO)
    runpod.serverless.start({"handler": handler})
