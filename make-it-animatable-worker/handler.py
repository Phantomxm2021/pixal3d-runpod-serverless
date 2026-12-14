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
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

MODEL = "jasongzy/Make-It-Animatable"
REVISION = "ca0daf6cb164f939e77bf32667513fc7558d5f98"
SOURCE_REVISION = "edbe5b8ddda1cc4b45e54b8ccf383a264591de29"
TEMPLATE_REVISION = "b1c7f4975ea3261d3d0aa2379f6e24754ccde9d8"
UPSTREAM = Path("/opt/mia")
CONTENT_TYPE = "model/gltf-binary"
MAX_INPUT_BYTES = 64 * 1024**2
MAX_INLINE_BYTES = 4 * 1024**2
MAX_OUTPUT_BYTES = 64 * 1024**2
DOWNLOAD_TTL = 3600
UPLOAD_TTL = 900
JOB_LOCK = Lock()
LOG = logging.getLogger(__name__)


class InvalidInput(ValueError):
    pass


def elapsed_ms(started):
    return round((perf_counter() - started) * 1000)


def parse_generation(payload):
    if set(payload) - {"action", "glb_key", "glb_base64"}:
        raise InvalidInput("Unsupported generation fields.")
    key, encoded = payload.get("glb_key"), payload.get("glb_base64")
    if (key is None) == (encoded is None):
        raise InvalidInput("Provide exactly one of glb_key or glb_base64.")
    if key is not None and (
        not isinstance(key, str)
        or not re.fullmatch(r"(?:pixal3d/|make-it-animatable/incoming/)[a-f0-9]{32}\.glb", key)
    ):
        raise InvalidInput("glb_key must be a Pixal3D output key or a Make-It-Animatable upload key.")
    if encoded is not None and (
        not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_INLINE_BYTES + 2) // 3)
    ):
        raise InvalidInput("glb_base64 must encode a GLB of at most 4 MiB.")
    return key, encoded


@lru_cache(maxsize=1)
def storage():
    import boto3
    from botocore.config import Config

    bucket = os.environ["MIA_R2_BUCKET"]
    client = boto3.client(
        "s3",
        endpoint_url=os.environ["MIA_R2_ENDPOINT_URL"],
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            s3={"addressing_style": "path"},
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
        received = 0
        with path.open("wb") as stream:
            for chunk in body.iter_chunks(chunk_size=1024**2):
                received += len(chunk)
                if received > MAX_INPUT_BYTES:
                    raise InvalidInput("R2 input GLBs may be at most 64 MiB.")
                stream.write(chunk)
        if received != source["ContentLength"]:
            raise InvalidInput("R2 input GLB was incomplete.")
    finally:
        body.close()


def signed_get(client, bucket, key):
    return client.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=DOWNLOAD_TTL
    )


@lru_cache(maxsize=1)
def fetch_templates():
    from huggingface_hub import hf_hub_download

    token = os.environ["HF_TOKEN"].strip()
    if not token:
        raise RuntimeError("The model template credential is missing.")
    # v1 imports both kinematic trees before selecting the regular Mixamo rig.
    for name in ("bones.fbx", "bones_vroid.fbx"):
        hf_hub_download(
            repo_id="jasongzy/Mixamo",
            repo_type="dataset",
            filename=name,
            revision=TEMPLATE_REVISION,
            local_dir=UPSTREAM / "data/Mixamo",
            token=token,
        )


def run_model(source, result):
    fetch_templates()
    # Blender data operations require the main thread. Keep model execution in
    # the child process and omit credentials that the model does not need.
    env = {
        name: value for name, value in os.environ.items()
        if name in {"HOME", "LANG", "PATH", "LD_LIBRARY_PATH", "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "PYTHONUNBUFFERED"}
        or name.startswith(("CUDA_", "NVIDIA_"))
    }
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("run_mia.py")), str(source), str(result)],
        cwd=UPSTREAM, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if proc.returncode:
        # The child receives no cloud credentials or signed URLs.
        LOG.error("Inference process failed (%d): %s", proc.returncode, proc.stdout[-3000:])
        raise RuntimeError("Official Make-It-Animatable inference or export failed.")
    LOG.info("Inference process completed: %s", proc.stdout[-800:])


def inspect_output(path):
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_OUTPUT_BYTES:
        raise RuntimeError("The exported GLB was missing or exceeded 64 MiB.")
    document = read_glb(path)
    nodes = document.get("nodes", [])
    meshes = document["meshes"]
    skins = document.get("skins", [])
    accessors = document.get("accessors", [])
    for node in nodes:
        skin_idx, mesh_idx = node.get("skin"), node.get("mesh")
        if not isinstance(skin_idx, int) or not 0 <= skin_idx < len(skins):
            continue
        if not isinstance(mesh_idx, int) or not 0 <= mesh_idx < len(meshes):
            continue
        skin = skins[skin_idx]
        joints = skin.get("joints", [])
        if not joints or len(set(joints)) != len(joints):
            continue
        if any(not isinstance(joint, int) or not 0 <= joint < len(nodes) for joint in joints):
            continue
        joint_names = [nodes[joint].get("name", "") for joint in joints]
        matrices = skin.get("inverseBindMatrices")
        if not isinstance(matrices, int) or not 0 <= matrices < len(accessors):
            continue
        matrix_accessor = accessors[matrices]
        if matrix_accessor.get("count") != len(joints) or matrix_accessor.get("type") != "MAT4":
            continue
        primitives = meshes[mesh_idx].get("primitives", [])
        if not primitives or any(
            not {"JOINTS_0", "WEIGHTS_0"} <= p.get("attributes", {}).keys() for p in primitives
        ):
            continue
        return {"bone_count": len(joints), "bone_names": joint_names}
    raise RuntimeError("The exported GLB did not contain a complete skinned mesh.")


def generate(job_id, payload):
    key, encoded = parse_generation(payload)
    client, bucket = storage()
    timing = {}
    with TemporaryDirectory(prefix="mia-") as directory:
        source = Path(directory) / "input.glb"
        result = Path(directory) / "rigged.glb"
        started = perf_counter()
        fetch_input(client, bucket, key, encoded, source)
        document = read_glb(source)
        if document.get("skins"):
            raise InvalidInput("Use an unrigged GLB.")
        timing["input_ms"] = elapsed_ms(started)

        with JOB_LOCK:
            started = perf_counter()
            run_model(source, result)
            stats = inspect_output(result)
            timing["generation_ms"] = elapsed_ms(started)

        started = perf_counter()
        output_key = f"make-it-animatable/rigged/{sha256(job_id.encode()).hexdigest()}.glb"
        size = result.stat().st_size
        with result.open("rb") as stream:
            client.put_object(
                Bucket=bucket, Key=output_key, Body=stream, ContentType=CONTENT_TYPE,
                ContentDisposition='attachment; filename="rigged.glb"',
            )
        url = signed_get(client, bucket, output_key)
        timing["delivery_ms"] = elapsed_ms(started)

    return {
        "model": MODEL, "model_revision": REVISION, "source_revision": SOURCE_REVISION,
        "template_revision": TEMPLATE_REVISION, "bytes": size, "r2_key": output_key, "glb_url": url,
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
            key = f"make-it-animatable/incoming/{secrets.token_hex(16)}.glb"
            url = client.generate_presigned_url(
                "put_object", Params={"Bucket": bucket, "Key": key, "ContentType": CONTENT_TYPE},
                ExpiresIn=UPLOAD_TTL,
            )
            return {"glb_key": key, "upload_url": url, "content_type": CONTENT_TYPE,
                    "url_expires_in_seconds": UPLOAD_TTL, "max_input_bytes": MAX_INPUT_BYTES}
        if action == "sign_download":
            key = payload.get("r2_key")
            if not isinstance(key, str) or not re.fullmatch(r"make-it-animatable/rigged/[a-f0-9]{64}\.glb", key):
                raise InvalidInput("r2_key must be a Make-It-Animatable output key.")
            client, bucket = storage()
            return {"r2_key": key, "glb_url": signed_get(client, bucket, key),
                    "url_expires_in_seconds": DOWNLOAD_TTL}
        raise InvalidInput("action must be generate, sign_upload, or sign_download.")
    except InvalidInput as exc:
        return {"error": str(exc)}
    except Exception as exc:
        # Do not log third-party HTTP exception bodies, which can contain
        # request headers or signed object URLs.
        LOG.error("Make-It-Animatable request failed (%s)", type(exc).__name__)
        return {"error": "Make-It-Animatable request failed. Check the worker log and configuration."}


def start():
    import runpod

    logging.basicConfig(level=logging.INFO)
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    start()
