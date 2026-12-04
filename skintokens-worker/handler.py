"""RunPod queue API for generating and delivering rigged GLBs."""

import base64
import binascii
from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import secrets
import struct
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

MODEL = "VAST-AI/SkinTokens"
REVISION = "79736cad0fd84de384d5eede659b4ebd24effe33"
CHECKPOINT = "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
CONTENT_TYPE = "model/gltf-binary"
MAX_INPUT_BYTES = 64 * 1024**2
MAX_INLINE_BYTES = 4 * 1024**2
DOWNLOAD_TTL = 3600
UPLOAD_TTL = 900
JOB_LOCK = Lock()
LOG = logging.getLogger(__name__)


class InvalidInput(ValueError):
    pass


def elapsed_ms(started):
    return round((perf_counter() - started) * 1000)


def parse_generation(payload):
    key, encoded = payload.get("glb_key"), payload.get("glb_base64")
    if (key is None) == (encoded is None):
        raise InvalidInput("Provide exactly one of glb_key or glb_base64.")
    if key is not None and (
        not isinstance(key, str)
        or not re.fullmatch(r"(?:pixal3d/|skintokens/incoming/)[a-f0-9]{32}\.glb", key)
    ):
        raise InvalidInput("glb_key must be a Pixal3D output key or a SkinTokens upload key.")
    if encoded is not None and (
        not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_INLINE_BYTES + 2) // 3)
    ):
        raise InvalidInput("glb_base64 must encode a GLB of at most 4 MiB.")
    seed = payload.get("seed", 42)
    beams = payload.get("num_beams", 3)
    use_skeleton = payload.get("use_skeleton", False)
    preserve_materials = payload.get("preserve_materials", True)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise InvalidInput("seed must be an integer from 0 to 4294967295.")
    if type(beams) is not int or not 1 <= beams <= 10:
        raise InvalidInput("num_beams must be an integer from 1 to 10.")
    if type(use_skeleton) is not bool or type(preserve_materials) is not bool:
        raise InvalidInput("use_skeleton and preserve_materials must be booleans.")
    return key, encoded, seed, beams, use_skeleton, preserve_materials


@lru_cache(maxsize=1)
def storage():
    import boto3
    from botocore.config import Config

    bucket = os.environ["SKINTOKENS_R2_BUCKET"]
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["SKINTOKENS_R2_ENDPOINT_URL"],
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            s3={"addressing_style": "path"},
            retries={"mode": "standard", "max_attempts": 3},
            connect_timeout=10,
            read_timeout=60,
        ),
    )
    return client, bucket


def read_glb(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise InvalidInput("The input must be a GLB 2.0 file.")
        magic, version, total, json_size, chunk_type = struct.unpack("<4sIII4s", header)
        if (magic, version, total, chunk_type) != (b"glTF", 2, size, b"JSON"):
            raise InvalidInput("The input must be a GLB 2.0 file.")
        if not 0 < json_size <= min(size - 20, 8 * 1024**2) or json_size % 4:
            raise InvalidInput("Invalid GLB JSON chunk.")
        try:
            document = json.loads(stream.read(json_size))
        except (ValueError, RecursionError) as exc:
            raise InvalidInput("Invalid GLB JSON chunk.") from exc
    if not isinstance(document, dict) or not document.get("meshes"):
        raise InvalidInput("The GLB must contain a mesh.")
    for field in ("images", "buffers"):
        resources = document.get(field, [])
        if not isinstance(resources, list):
            raise InvalidInput(f"Invalid GLB {field}.")
        for resource in resources:
            if not isinstance(resource, dict):
                raise InvalidInput(f"Invalid GLB {field}.")
            uri = resource.get("uri")
            if uri is not None and (not isinstance(uri, str) or not uri.startswith("data:")):
                raise InvalidInput("Use a self-contained GLB with embedded textures.")
    return document


def fetch_input(client, bucket, key, encoded, path):
    if key is None:
        try:
            contents = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidInput("glb_base64 is not valid Base64.") from exc
        if len(contents) > MAX_INLINE_BYTES:
            raise InvalidInput("Inline GLBs may be at most 4 MiB.")
        path.write_bytes(contents)
        return

    from botocore.exceptions import ClientError

    try:
        source = client.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            raise InvalidInput("glb_key was not found in R2.") from exc
        raise

    body = source["Body"]
    try:
        if not 0 < source["ContentLength"] <= MAX_INPUT_BYTES:
            raise InvalidInput("R2 input GLBs may be at most 64 MiB.")
        with path.open("wb") as stream:
            for chunk in body.iter_chunks(chunk_size=1024**2):
                stream.write(chunk)
    finally:
        body.close()


def signed_get(client, bucket, key):
    return client.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=DOWNLOAD_TTL
    )


def generate(job_id, payload):
    key, encoded, seed, beams, use_skeleton, preserve_materials = parse_generation(payload)
    client, bucket = storage()

    timing = {}
    with TemporaryDirectory(prefix="skintokens-") as directory:
        source = Path(directory) / "mesh.glb"
        result = Path(directory) / "rigged.glb"
        started = perf_counter()
        fetch_input(client, bucket, key, encoded, source)
        read_glb(source)
        timing["input_ms"] = elapsed_ms(started)

        # Both the PyTorch RNG and Blender's scene are process-wide.
        with JOB_LOCK:
            started = perf_counter()
            from runtime import get_runtime

            was_loaded = get_runtime.cache_info().currsize > 0
            runtime = get_runtime()
            timing["model_load_ms"] = 0 if was_loaded else elapsed_ms(started)
            stats = runtime.generate(
                source, result, seed, beams, use_skeleton, preserve_materials
            )

        document = read_glb(result)
        skinned = any(
            node.get("skin") is not None and node.get("mesh") is not None
            for node in document.get("nodes", [])
        ) and any(
            "JOINTS_0" in primitive.get("attributes", {}) and "WEIGHTS_0" in primitive.get("attributes", {})
            for mesh in document["meshes"] for primitive in mesh.get("primitives", [])
        )
        if not skinned or not document.get("skins"):
            raise RuntimeError("SkinTokens export did not contain a skinned mesh.")

        started = perf_counter()
        output_key = f"skintokens/rigged/{sha256(job_id.encode()).hexdigest()}.glb"
        size = result.stat().st_size
        with result.open("rb") as stream:
            client.put_object(
                Bucket=bucket, Key=output_key, Body=stream,
                ContentType=CONTENT_TYPE, ContentDisposition='attachment; filename="rigged.glb"',
            )
        url = signed_get(client, bucket, output_key)
        timing["delivery_ms"] = elapsed_ms(started)

    timing.update(stats.pop("timing"))
    LOG.info("Generated %s bytes (%s)", size, timing)
    return {
        "model": MODEL, "model_revision": REVISION, "seed": seed, "num_beams": beams,
        "bytes": size, "r2_key": output_key, "glb_url": url,
        "url_expires_in_seconds": DOWNLOAD_TTL, "timing": timing, **stats,
    }


def handler(job):
    payload = job.get("input")
    try:
        if not isinstance(payload, dict):
            raise InvalidInput("input must be an object.")
        action = payload.get("action", "generate")
        if action == "generate":
            return generate(job["id"], payload)
        if action == "sign_upload":
            client, bucket = storage()
            key = f"skintokens/incoming/{secrets.token_hex(16)}.glb"
            url = client.generate_presigned_url(
                "put_object", Params={"Bucket": bucket, "Key": key, "ContentType": CONTENT_TYPE},
                ExpiresIn=UPLOAD_TTL,
            )
            return {"glb_key": key, "upload_url": url, "content_type": CONTENT_TYPE,
                    "url_expires_in_seconds": UPLOAD_TTL, "max_input_bytes": MAX_INPUT_BYTES}
        if action == "sign_download":
            key = payload.get("r2_key")
            if not isinstance(key, str) or not re.fullmatch(r"skintokens/rigged/[a-f0-9]{64}\.glb", key):
                raise InvalidInput("r2_key must be a SkinTokens output key.")
            client, bucket = storage()
            return {"r2_key": key, "glb_url": signed_get(client, bucket, key),
                    "url_expires_in_seconds": DOWNLOAD_TTL}
        raise InvalidInput("action must be generate, sign_upload, or sign_download.")
    except InvalidInput as exc:
        return {"error": str(exc)}


def start():
    import runpod

    logging.basicConfig(level=logging.INFO)
    runpod.serverless.start({"handler": handler})
