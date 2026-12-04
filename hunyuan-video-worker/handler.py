"""RunPod queue handler for HunyuanVideo-1.5 I2V and Sprite Sheet generation."""
import base64
import binascii
import io
import json
import logging
import os
import secrets
import subprocess
import tempfile
import time
import warnings
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from sprites import BACKGROUND_MODES, LAYOUTS, LOOP_MODES, PIVOTS, SOURCE_FPS, OneShot, parse_one_shot, process_frames

MODEL = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"
REVISION = "854c04a4c8a53d990b418c7478f0802c0fc8c726"
LICENSE_URL = "https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE"
MAX_IMAGE_BYTES = 7_000_000
MAX_INLINE_BYTES = 7_000_000
URL_LIFETIME = 3600
LOG = logging.getLogger(__name__)
DEFAULT_PROMPT = "The subject performs a short, rhythmic idle animation and naturally returns to the starting pose."
Image.MAX_IMAGE_PIXELS = 16_000_000


@dataclass(frozen=True)
class Options:
    prompt: str
    steps: int
    video_frames: int
    fps: int
    sprite_size: int
    columns: int | None
    layout: str
    output_frames: int | None
    pivot_mode: str
    character_height: int | None
    one_shot: OneShot | None
    background: str
    loop: str
    include_video: bool
    include_bundle: bool
    seed: int


def option(data, name, default, kind, valid):
    value = data.get(name, default)
    if type(value) is not kind or not valid(value):
        raise ValueError(f"Invalid {name}. See the API parameter table.")
    return value


def parse_options(data):
    layout = option(data, "layout", "auto", str, lambda x: x in LAYOUTS)
    if layout == "horizontal" and "columns" in data:
        raise ValueError("Use either layout=horizontal or columns.")
    video_frames = option(data, "video_frames", 49, int, lambda x: x in (33, 49, 73, 97, 121))
    sprite_size = option(data, "sprite_size", 192, int, lambda x: 32 <= x <= 512)
    output_frames = option(data, "output_frames", None, int, lambda x: 1 <= x <= 64) if "output_frames" in data else None
    pivot_mode = option(data, "pivot_mode", "ground", str, lambda x: x in PIVOTS)
    background = option(data, "background", "auto", str, lambda x: x == "auto" or x in BACKGROUND_MODES)
    character_height = None
    if "character_height" in data:
        character_height = option(data, "character_height", None, int, lambda x: 16 <= x <= sprite_size)
        if pivot_mode != "ground" or background == "none":
            raise ValueError("character_height requires a ground pivot and a background removal mode.")
    one_shot = parse_one_shot(data["one_shot"], video_frames, output_frames) if "one_shot" in data else None
    loop = option(data, "loop", "none" if one_shot else "auto", str, lambda x: x in LOOP_MODES)
    if one_shot and loop != "none":
        raise ValueError("one_shot requires loop=none.")
    return Options(
        prompt=option(data, "prompt", DEFAULT_PROMPT, str, lambda x: 0 < len(x.strip()) <= 1000).strip(),
        steps=option(data, "steps", 8, int, lambda x: x in (4, 8, 12)),
        video_frames=video_frames,
        fps=option(data, "fps", 12, int, lambda x: 6 <= x <= 24),
        sprite_size=sprite_size,
        columns=option(data, "columns", None, int, lambda x: 1 <= x <= 32) if "columns" in data else None,
        layout=layout,
        output_frames=output_frames,
        pivot_mode=pivot_mode,
        character_height=character_height,
        one_shot=one_shot,
        background=background,
        loop=loop,
        include_video=option(data, "include_video", False, bool, lambda x: True),
        include_bundle=option(data, "include_bundle", False, bool, lambda x: True),
        seed=option(data, "seed", secrets.randbits(32), int, lambda x: 0 <= x < 2**32),
    )


def decode_image(value):
    if type(value) is not str or not value:
        raise ValueError("image_base64 must contain one PNG, JPEG or WebP image.")
    if value.startswith("data:"):
        header, _, value = value.partition(",")
        if header not in ("data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"):
            raise ValueError("Unsupported image data URL.")
    if len(value) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError("Image exceeds the 7 MB limit.")
    try:
        raw = base64.b64decode(value, validate=True)
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Image exceeds the 7 MB limit.")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as image:
                if getattr(image, "is_animated", False):
                    raise ValueError("Upload a still image.")
                image = ImageOps.exif_transpose(image)
                if min(image.size) < 32 or max(image.size) / min(image.size) > 4:
                    raise ValueError("Both sides must be at least 32 px and the aspect ratio within 4:1.")
                image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                return image.convert("RGBA")
    except (binascii.Error, Image.DecompressionBombError, Image.DecompressionBombWarning, UnidentifiedImageError, OSError) as exc:
        raise ValueError("Upload a valid PNG, JPEG or WebP under 7 MB and 16 megapixels.") from exc


def prepare_reference(image, background):
    if background == "auto":
        background = "green" if image.getchannel("A").getextrema()[0] < 240 else "subject"
    fill = {"green": (0, 255, 0), "black": (0, 0, 0)}.get(background, (235, 235, 235))
    reference = Image.new("RGBA", image.size, (*fill, 255))
    reference.alpha_composite(image)
    return reference.convert("RGB"), background


@lru_cache(maxsize=1)
def pipeline():
    import torch
    from diffusers import HunyuanVideo15ImageToVideoPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("HunyuanVideo requires a CUDA GPU.")
    cache = Path("/runpod-volume/huggingface-cache/hub")
    snapshot = cache / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REVISION
    args = {"torch_dtype": torch.bfloat16, "use_safetensors": True}
    if (snapshot / "model_index.json").is_file():
        pipe = HunyuanVideo15ImageToVideoPipeline.from_pretrained(
            str(snapshot), local_files_only=True, **args
        )
    else:
        pipe = HunyuanVideo15ImageToVideoPipeline.from_pretrained(MODEL, revision=REVISION, **args)
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_video(image, options, background):
    import torch

    hint = {
        "green": "Keep the solid pure green background unchanged.",
        "black": "Keep the solid pure black background unchanged.",
    }.get(background, "")
    prompt = f"{options.prompt} Locked camera, stable framing, consistent subject design. {hint}".strip()
    cold_model = pipeline.cache_info().currsize == 0
    loading_started = time.monotonic()
    pipe = pipeline()
    loaded = time.monotonic()
    frames = pipe(
        image=image,
        prompt=prompt,
        num_frames=options.video_frames,
        num_inference_steps=options.steps,
        generator=torch.Generator(device="cuda").manual_seed(options.seed),
        output_type="pil",
    ).frames[0]
    if len(frames) != options.video_frames:
        raise RuntimeError(f"Video pipeline returned {len(frames)} frames.")
    return frames, {
        "model_load_ms": round((loaded - loading_started) * 1000) if cold_model else 0,
        "inference_ms": round((time.monotonic() - loaded) * 1000),
    }


def encode_video(frames):
    width, height = frames[0].size
    with tempfile.TemporaryDirectory(prefix="hy-sprite-video-") as folder:
        path = Path(folder) / "source.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(SOURCE_FPS), "-i", "pipe:0",
             "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)],
            input=b"".join(frame.convert("RGB").tobytes() for frame in frames),
            check=True,
            timeout=120,
        )
        return path.read_bytes()


@lru_cache(maxsize=1)
def object_store():
    import boto3
    from botocore.config import Config

    endpoint = os.getenv("HY_VIDEO_OUTPUT_ENDPOINT_URL")
    config = Config(signature_version="s3v4", s3={"addressing_style": "path"}) if endpoint else None
    return boto3.client("s3", endpoint_url=endpoint, config=config)


def deliver(png, atlas, video, bucket, job_id, include_bundle=False):
    if bucket:
        manifest = json.dumps(atlas, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        artifacts = [("sprites_png_url", "sprites.png", png, "image/png")]
        if video is not None:
            artifacts.append(("video_mp4_url", "source.mp4", video, "video/mp4"))
        artifacts.append(("atlas_url", "sprites.json", manifest, "application/json"))
        prefix = f"hunyuan-video/{job_id}/"
        s3 = object_store()
        result = {"storage_prefix": prefix, "url_expires_in_seconds": URL_LIFETIME}
        if include_bundle:
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as package:
                for _, filename, body, _ in artifacts:
                    package.writestr(filename, body)
            bundle = archive.getvalue()
            artifacts.append(("bundle_url", "sprites.zip", bundle, "application/zip"))
            result["bundle_bytes"] = len(bundle)
        for field, filename, body, content_type in artifacts:
            params = {"Bucket": bucket, "Key": prefix + filename}
            s3.put_object(**params, Body=body, ContentType=content_type)
            result[field] = s3.generate_presigned_url("get_object", Params=params, ExpiresIn=URL_LIFETIME)
        return result

    if len(png) + len(video or b"") > MAX_INLINE_BYTES:
        raise ValueError("Result exceeds 7 MB. Reduce sprite_size or FPS, omit the video, or configure object storage.")
    result = {"sprites_png_base64": base64.b64encode(png).decode("ascii"), "atlas": atlas}
    if video is not None:
        result["video_mp4_base64"] = base64.b64encode(video).decode("ascii")
    return result


def handler(job):
    bucket = os.getenv("HY_VIDEO_OUTPUT_BUCKET")
    try:
        inputs = job.get("input")
        if not isinstance(inputs, dict):
            raise ValueError("Expected a JSON input object.")
        options = parse_options(inputs)
        if options.include_bundle and not bucket:
            raise ValueError("include_bundle requires object storage.")
        image, background = prepare_reference(decode_image(inputs.get("image_base64")), options.background)
    except ValueError as exc:
        return {"error": str(exc)}

    try:
        start = time.monotonic()
        frames, generation_timing = generate_video(image, options, background)
        generated = time.monotonic()

        png, atlas = process_frames(
            frames, options.fps, options.sprite_size, options.columns, background, options.loop,
            layout=options.layout, output_frames=options.output_frames, pivot_mode=options.pivot_mode,
            character_height=options.character_height, one_shot=options.one_shot,
        )
        meta = atlas["meta"]
        video = encode_video(frames) if options.include_video else None
        processed = time.monotonic()

        job_id = job.get("id") or secrets.token_hex(16)
        result = deliver(png, atlas, video, bucket, job_id, include_bundle=options.include_bundle)
        return {
            **result,
            "model": "HunyuanVideo-1.5-480p-I2V-Step-Distilled",
            "attribution": "Powered by Tencent HY",
            "license_url": LICENSE_URL,
            "steps": options.steps,
            "seed": options.seed,
            "background": background,
            "frame_count": meta["frame_count"],
            "fps": meta["fps"],
            "duration_ms": meta["duration_ms"],
            "layout": meta["layout"],
            "loop": meta["loop"],
            "source_frame_count": len(frames),
            "source_fps": SOURCE_FPS,
            "generation_ms": round((generated - start) * 1000),
            **generation_timing,
            "postprocess_ms": round((processed - generated) * 1000),
            "delivery_ms": round((time.monotonic() - processed) * 1000),
            **{field: meta[field] for field in ("registration", "one_shot") if field in meta},
        }
    except ValueError as exc:
        return {"error": str(exc)}
    except Exception:
        LOG.exception("Sprite generation failed")
        return {"error": "Sprite generation failed. See the worker logs for details."}


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
