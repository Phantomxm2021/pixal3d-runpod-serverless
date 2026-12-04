from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from contextlib import aclosing
from hashlib import sha256
import io
import json
import logging
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, model_validator

MODEL = "openbmb/VoxCPM2"
MODEL_CACHE = "/runpod-volume/huggingface-cache/hub"
MAX_REFERENCE_BYTES = 8 * 1024 * 1024
MAX_INLINE_BYTES = 3 * 1024 * 1024
MAX_GENERATE_LENGTH = 640
SAMPLE_RATE = 48000
PREFIX = "voxcpm2"
SIGNED_URL_TTL = 3600
UPLOAD_URL_TTL = 900
LOG = logging.getLogger(__name__)

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
VoiceId = Annotated[str, StringConstraints(pattern=r"^v-[0-9a-f]{24}$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=320)]
Direction = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180, pattern=r"^[^()\r\n]+$")
]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1, strict=True)]
AudioBase64 = Annotated[str, StringConstraints(min_length=1, max_length=MAX_INLINE_BYTES * 4 // 3)]
ReferenceFormat = Literal["wav", "flac", "mp3"]
REFERENCE_MIME = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}


class JobError(Exception):
    pass


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Performance(Request):
    emotion: Direction | None = None
    instruction: Direction | None = None
    seed: Seed | None = None
    cfg: Annotated[float, Field(ge=0.5, le=4.0)] = 2.0
    temperature: Annotated[float, Field(ge=0.1, le=2.0)] = 1.0


class Speech(Performance):
    text: Text
    voice_id: VoiceId | None = None
    clone_mode: Literal["style", "continuation"] = "style"

    @model_validator(mode="after")
    def continuation_preserves_performance(self):
        if self.clone_mode == "continuation" and (self.emotion or self.instruction):
            raise ValueError("Use style mode to set emotion or instruction")
        return self


class Generate(Speech):
    action: Literal["generate"]
    audio_base64: AudioBase64 | None = None
    transcript: Text | None = None

    @model_validator(mode="after")
    def validate_reference(self):
        if self.audio_base64 and self.voice_id:
            raise ValueError("Provide audio_base64 or voice_id")
        if self.transcript and not self.audio_base64:
            raise ValueError("transcript requires audio_base64")
        if self.clone_mode == "continuation" and not (self.voice_id or self.transcript):
            raise ValueError("Continuation requires voice_id or audio_base64 with its transcript")
        return self


class Line(Speech):
    line_id: Name

    @model_validator(mode="after")
    def continuation_requires_voice(self):
        if self.clone_mode == "continuation" and not self.voice_id:
            raise ValueError("Continuation requires voice_id")
        return self


class Batch(Request):
    action: Literal["generate_batch"]
    scene_id: Name
    lines: Annotated[list[Line], Field(min_length=1, max_length=32)]

    @model_validator(mode="after")
    def unique_line_ids(self):
        if len({line.line_id for line in self.lines}) != len(self.lines):
            raise ValueError("line_id must be unique within a batch")
        return self


class Design(Performance):
    action: Literal["create_original_voice"]
    name: Name
    description: Direction
    audition_text: Text


class Reference(Request):
    action: Literal["create_reference_voice"]
    name: Name
    reference_key: Annotated[str, StringConstraints(
        pattern=rf"^{PREFIX}/incoming/[0-9a-f]{{32}}\.(wav|mp3|flac)$"
    )] | None = None
    audio_base64: AudioBase64 | None = None
    transcript: Text | None = None

    @model_validator(mode="after")
    def exactly_one_source(self):
        if bool(self.reference_key) == bool(self.audio_base64):
            raise ValueError("Provide exactly one of reference_key or audio_base64")
        return self


class ReferenceUpload(Request):
    action: Literal["reference_upload"]
    format: ReferenceFormat = "wav"


class GetVoice(Request):
    action: Literal["get_voice"]
    voice_id: VoiceId


class SignAudio(Request):
    action: Literal["sign_audio"]
    key: Annotated[str, StringConstraints(pattern=(
        rf"^{PREFIX}/(?:audio/[A-Za-z0-9_-]+/[a-z0-9-]+/[A-Za-z0-9_-]+"
        r"|voices/v-[0-9a-f]{24}/[0-9a-f]{24})\.wav$"
    ))]


class Diagnostics(Request):
    action: Literal["diagnostics"]
    load_model: bool = False


REQUEST = TypeAdapter(Annotated[
    Generate | Batch | Design | Reference | ReferenceUpload | GetVoice | SignAudio | Diagnostics,
    Field(discriminator="action"),
])


def elapsed_ms(start):
    return round((perf_counter() - start) * 1000)


def encode_waveform(chunks, rate):
    import numpy as np
    import soundfile as sf

    audio = np.concatenate(chunks).reshape(-1)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise JobError("The model returned invalid audio")
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue(), round(len(audio) / rate, 4)


def normalize_reference(data):
    import soundfile as sf

    try:
        with sf.SoundFile(io.BytesIO(data)) as source:
            if source.format not in {"WAV", "WAVEX", "FLAC", "MP3", "MPEG"}:
                raise JobError("Reference must be WAV, FLAC or MP3")
            if not 8000 <= source.samplerate <= 192000 or not 1 <= source.channels <= 2:
                raise JobError("Reference must have 1–2 channels and an 8–192 kHz sample rate")
            rate = source.samplerate
            if not rate <= source.frames <= 30 * rate:
                raise JobError("Reference duration must be between 1 and 30 seconds")
            samples = source.read(30 * rate + 1, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise JobError("Reference is not a readable audio file") from exc

    if not rate <= len(samples) <= 30 * rate:
        raise JobError("Reference duration must be between 1 and 30 seconds")
    audio, duration = encode_waveform([samples.mean(axis=1)], rate)
    return audio, duration, rate


def decode_inline_reference(encoded):
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise JobError("audio_base64 is invalid") from exc
    return normalize_reference(data)


class Storage:
    def __init__(self):
        import boto3
        from botocore.config import Config

        self.bucket = os.environ["VOXCPM_R2_BUCKET"]
        self.client = boto3.client(
            "s3",
            endpoint_url=os.environ["VOXCPM_R2_ENDPOINT_URL"],
            region_name="auto",
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                connect_timeout=5,
                read_timeout=15,
                max_pool_connections=12,
                retries={"mode": "standard", "total_max_attempts": 3},
            ),
        )

    def read(self, key, limit):
        try:
            result = self.client.get_object(Bucket=self.bucket, Key=key)
        except self.client.exceptions.NoSuchKey as exc:
            raise JobError("R2 object was not found") from exc
        with result["Body"] as body:
            if result["ContentLength"] > limit:
                raise JobError("R2 object exceeds the size limit")
            return body.read()

    def write(self, key, data, mime, *, create=False):
        conditions = {"IfNoneMatch": "*"} if create else {}
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=data, ContentType=mime, **conditions,
            )
        except self.client.exceptions.ClientError as exc:
            if create and exc.response["ResponseMetadata"]["HTTPStatusCode"] == 412:
                return False
            raise
        return True

    def url(self, key, fmt=None):
        if fmt:
            expires = UPLOAD_URL_TTL
            params = {"Bucket": self.bucket, "Key": key, "ContentType": REFERENCE_MIME[fmt]}
            operation = "put_object"
        else:
            expires = SIGNED_URL_TTL
            params = {"Bucket": self.bucket, "Key": key}
            operation = "get_object"
        return self.client.generate_presigned_url(operation, Params=params, ExpiresIn=expires), expires

    def audio(self, key, duration=None, sample_rate=SAMPLE_RATE):
        url, ttl = self.url(key)
        result = {"r2_key": key, "audio_url": url, "expires_in": ttl}
        if duration is not None:
            result.update(duration_seconds=duration, sample_rate=sample_rate, format="wav", channels=1)
        return result


class Engine:
    def __init__(self):
        self.server = None
        self.start_lock = asyncio.Lock()
        self.concurrency = max(1, min(8, int(os.getenv("VOXCPM_CONCURRENCY", "4"))))
        self.slots = asyncio.Semaphore(self.concurrency)
        self.mode = None
        self.load_ms = None

    async def ready(self):
        if self.server is not None:
            return False
        async with self.start_lock:
            if self.server is not None:
                return False
            from huggingface_hub import snapshot_download
            from nanovllm_voxcpm import VoxCPM

            started = perf_counter()
            model = os.getenv("VOXCPM_MODEL_PATH")
            if model:
                model = str(Path(model).resolve(strict=True))
            else:
                model = await asyncio.to_thread(
                    snapshot_download, MODEL,
                    cache_dir=os.getenv("HF_HUB_CACHE", MODEL_CACHE),
                    revision=os.getenv("VOXCPM_MODEL_REVISION", "main"),
                    local_files_only=os.getenv("VOXCPM_ALLOW_DOWNLOAD", "0") != "1",
                    allow_patterns=["*.safetensors", "audiovae.pth", "*.json", "tokenization_voxcpm2.py"],
                )
            eager_only = os.getenv("VOXCPM_EAGER", "0") == "1"
            for eager in [True] if eager_only else [False, True]:
                server = VoxCPM.from_pretrained(
                    model=model, devices=[0], inference_timesteps=10, max_num_seqs=self.concurrency,
                    max_num_batched_tokens=3072, max_model_len=2048, enforce_eager=eager,
                    gpu_memory_utilization=float(os.getenv("VOXCPM_GPU_MEMORY", "0.64")),
                )
                try:
                    await asyncio.wait_for(server.wait_for_ready(), timeout=120)
                    info = await server.get_model_info()
                    if info["output_sample_rate"] != SAMPLE_RATE or info["channels"] != 1:
                        raise RuntimeError("Expected mono 48 kHz VoxCPM2 output")
                except (Exception, asyncio.CancelledError) as exc:
                    await server.stop()
                    if eager or "out of memory" not in str(exc).lower():
                        raise
                    LOG.warning("CUDA graph startup exhausted VRAM, retrying with eager Nano-vLLM")
                    continue
                self.server = server
                self.mode = "eager" if eager else "cuda_graph"
                self.load_ms = elapsed_ms(started)
                return True

    async def latents(self, waveform):
        await self.ready()
        async with self.slots:
            return await self.server.encode_latents(waveform, "wav")

    async def generate(self, text, performance, seed, *, latents=None, transcript=None, description=None):
        cold = await self.ready()
        direction = "，".join(filter(None, (description, performance.instruction, performance.emotion)))
        kwargs = {}
        if latents is not None:
            if performance.clone_mode == "continuation":
                if not transcript:
                    raise JobError("This voice has no transcript for continuation")
                kwargs = {"prompt_latents": latents, "prompt_text": transcript}
            else:
                kwargs = {"ref_audio_latents": latents}
        async with self.slots:
            started = perf_counter()
            chunks = []
            stream = self.server.generate(
                target_text=f"({direction}){text}" if direction else text,
                seed=seed, cfg_value=performance.cfg, temperature=performance.temperature,
                max_generate_length=MAX_GENERATE_LENGTH, **kwargs,
            )
            first_audio_ms = None
            async with aclosing(stream):
                async for chunk in stream:
                    if first_audio_ms is None:
                        first_audio_ms = elapsed_ms(started)
                    chunks.append(chunk)
            timing = {
                "first_audio_ms": first_audio_ms, "generation_ms": elapsed_ms(started),
                "model_load_ms": self.load_ms if cold else 0,
            }
        if not chunks:
            raise JobError("The model returned no audio")
        if len(chunks) >= MAX_GENERATE_LENGTH:
            raise JobError("The line reached the generation limit. Split it into shorter lines.")
        audio, duration = await asyncio.to_thread(encode_waveform, chunks, SAMPLE_RATE)
        return audio, duration, timing


class Service:
    def __init__(self):
        self.engine = Engine()
        self._storage = None
        self.voices = OrderedDict()
        self.voice_tasks = {}

    @property
    def storage(self):
        if self._storage is None:
            self._storage = Storage()
        return self._storage

    def cache_voice(self, record):
        voice_id = record["voice_id"]
        self.voices[voice_id] = record
        self.voices.move_to_end(voice_id)
        if len(self.voices) > 64:
            self.voices.popitem(last=False)

    async def read_voice(self, voice_id):
        def read():
            return json.loads(self.storage.read(f"{PREFIX}/voices/{voice_id}/voice.json", 4 * 1024 * 1024))

        record = await asyncio.to_thread(read)
        self.cache_voice(record)
        return record

    async def voice(self, voice_id):
        if voice_id in self.voices:
            self.voices.move_to_end(voice_id)
            return self.voices[voice_id]
        if voice_id not in self.voice_tasks:
            task = asyncio.create_task(self.read_voice(voice_id))
            self.voice_tasks[voice_id] = task
            task.add_done_callback(lambda finished: self.voice_tasks.pop(voice_id, None))
        return await self.voice_tasks[voice_id]

    def voice_output(self, record):
        return {
            "voice_id": record["voice_id"], "name": record["name"], "kind": record["kind"],
            "supports_continuation": bool(record["transcript"]),
            "preview": self.storage.audio(record["key"], record["duration"], record["sample_rate"]),
        }

    async def create_voice(self, request, job_hash):
        voice_id = "v-" + job_hash
        timing = {}
        if isinstance(request, Design):
            seed = request.seed if request.seed is not None else int(job_hash[:8], 16)
            audio, duration, timing = await self.engine.generate(
                request.audition_text, request, seed, description=request.description,
            )
            transcript, kind, rate = request.audition_text, "original", SAMPLE_RATE
        else:
            if request.audio_base64:
                audio, duration, rate = await asyncio.to_thread(decode_inline_reference, request.audio_base64)
            else:
                data = await asyncio.to_thread(self.storage.read, request.reference_key, MAX_REFERENCE_BYTES)
                audio, duration, rate = await asyncio.to_thread(normalize_reference, data)
            transcript, kind = request.transcript, "reference"
        latents = await self.engine.latents(audio)
        key = f"{PREFIX}/voices/{voice_id}/{sha256(audio).hexdigest()[:24]}.wav"
        record = {
            "voice_id": voice_id, "name": request.name, "kind": kind, "transcript": transcript,
            "latents": base64.b64encode(latents).decode(), "key": key,
            "duration": duration, "sample_rate": rate,
        }
        if isinstance(request, Design):
            record["description"] = request.description

        def upload():
            self.storage.write(key, audio, "audio/wav", create=True)
            return self.storage.write(
                f"{PREFIX}/voices/{voice_id}/voice.json",
                json.dumps(record, ensure_ascii=False).encode(), "application/json", create=True,
            )

        started = perf_counter()
        if await asyncio.to_thread(upload):
            self.cache_voice(record)
        else:
            record = await self.voice(voice_id)
        timing["delivery_ms"] = elapsed_ms(started)
        return {**self.voice_output(record), "timing": timing}

    async def speech(self, request, key):
        latents = transcript = None
        reference_encode_ms = None
        loaded_for_reference = False
        if isinstance(request, Generate) and request.audio_base64:
            reference_audio, _, _ = await asyncio.to_thread(decode_inline_reference, request.audio_base64)
            loaded_for_reference = await self.engine.ready()
            started = perf_counter()
            latents = await self.engine.latents(reference_audio)
            reference_encode_ms = elapsed_ms(started)
            transcript = request.transcript
        elif request.voice_id:
            voice = await self.voice(request.voice_id)
            latents = base64.b64decode(voice["latents"])
            transcript = voice["transcript"]
        seed = request.seed if request.seed is not None else int(sha256(key.encode()).hexdigest()[:8], 16)
        audio, duration, timing = await self.engine.generate(
            request.text, request, seed, latents=latents, transcript=transcript,
        )
        if reference_encode_ms is not None:
            timing["reference_encode_ms"] = reference_encode_ms
        if loaded_for_reference:
            timing["model_load_ms"] = self.engine.load_ms
        started = perf_counter()
        await asyncio.to_thread(self.storage.write, key, audio, "audio/wav")
        timing["delivery_ms"] = elapsed_ms(started)
        return {
            "status": "ok", "voice_id": request.voice_id, "seed": seed,
            **self.storage.audio(key, duration), "timing": timing,
        }

    async def dispatch(self, job_id, payload):
        request = REQUEST.validate_python(payload)
        job_hash = sha256(job_id.encode()).hexdigest()[:24]
        if isinstance(request, Diagnostics):
            if request.load_model:
                await self.engine.ready()
            return {
                "model": MODEL, "sample_rate": SAMPLE_RATE, "engine": "nano-vllm",
                "gpu_concurrency": self.engine.concurrency, "engine_mode": self.engine.mode,
                "model_load_ms": self.engine.load_ms,
            }
        storage = self.storage
        if isinstance(request, ReferenceUpload):
            key = f"{PREFIX}/incoming/{sha256(job_id.encode()).hexdigest()[:32]}.{request.format}"
            url, ttl = storage.url(key, request.format)
            return {
                "reference_key": key, "upload_url": url, "expires_in": ttl,
                "headers": {"Content-Type": REFERENCE_MIME[request.format]},
            }
        if isinstance(request, GetVoice):
            return self.voice_output(await self.voice(request.voice_id))
        if isinstance(request, SignAudio):
            return storage.audio(request.key)
        if isinstance(request, (Design, Reference)):
            return await self.create_voice(request, job_hash)
        if isinstance(request, Generate):
            return await self.speech(request, f"{PREFIX}/audio/single/{job_hash}/line.wav")

        async def render(line):
            try:
                clip = await self.speech(
                    line, f"{PREFIX}/audio/{request.scene_id}/{job_hash}/{line.line_id}.wav",
                )
                return {"line_id": line.line_id, **clip}
            except JobError as exc:
                return {"line_id": line.line_id, "status": "error", "error": str(exc)}
            except Exception:
                LOG.exception("VoxCPM2 failed to render line %s", line.line_id)
                return {"line_id": line.line_id, "status": "error", "error": "Generation or R2 delivery failed"}

        started = perf_counter()
        cold = await self.engine.ready()
        results = await asyncio.gather(*(render(line) for line in request.lines))
        successes = sum(clip["status"] == "ok" for clip in results)
        return {
            "scene_id": request.scene_id, "lines": results,
            "succeeded": successes, "failed": len(results) - successes,
            "batch_ms": elapsed_ms(started),
            "model_load_ms": self.engine.load_ms if cold else 0,
            "audio_seconds": round(sum(clip.get("duration_seconds", 0) for clip in results), 4),
        }
