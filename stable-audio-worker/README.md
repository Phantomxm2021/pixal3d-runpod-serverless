# Stable Audio 3 on RunPod Serverless

This worker turns a text prompt into a stereo WAV. It defaults to Small‑Music for background music. Set `STABLE_AUDIO_MODEL=small-sfx` for sound effects using the same image. [Powered by Stability AI.](https://github.com/Stability-AI/stable-audio-3)

## Build with GitHub Actions

**Build Stable Audio RunPod Image** builds the `stable-audio-worker/` directory for `linux/amd64` and publishes `ghcr.io/<owner>/stable-audio-3-runpod:sha-<git-commit>`. Use the digest printed in the workflow summary to pin a deployment. The image contains code and dependencies. RunPod fetches the model weights separately.

## Configure the endpoint

1. Create a **Queue** endpoint from the published Docker image. For a private GHCR package, select RunPod registry credentials with read access to the package.
2. Choose the 16 GB GPU tier, one GPU per worker, zero active workers, one maximum worker, FlashBoot on, and a five-second idle timeout.
3. Attach `stabilityai/stable-audio-3-small-music` under **Model**. Accept the terms on the [Hugging Face model page](https://huggingface.co/stabilityai/stable-audio-3-small-music) and supply a read token with access in the RunPod model cache settings. For Small‑SFX, attach `stabilityai/stable-audio-3-small-sfx` and set `STABLE_AUDIO_MODEL=small-sfx`.
4. Set the worker environment variables below. Keep object storage private and limit credentials to the `stable-audio/` prefix.

| Variable | Value |
| --- | --- |
| `HF_HUB_CACHE` | `/runpod-volume/huggingface-cache/hub` when using the RunPod model cache |
| `HF_HUB_OFFLINE` | `1` when using the RunPod model cache |
| `STABLE_AUDIO_OUTPUT_BUCKET` | Private S3-compatible bucket name |
| `STABLE_AUDIO_OUTPUT_ENDPOINT_URL` | S3-compatible API URL, omitted for AWS S3 |
| `AWS_DEFAULT_REGION` | The bucket region, or `auto` for Cloudflare R2 |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Object storage credentials with write and read access |

For deployments using a writable local Hugging Face cache, omit the two `HF_HUB_*` settings above and inject `HF_TOKEN` as a RunPod secret. The worker downloads the weights at startup in that mode.

## Generate 60 seconds of music

```sh
curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"Instrumental ambient game background music, warm synth pads, gentle percussion, no vocals","seconds":60,"seed":42}}'

curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/status/$JOB_ID" \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
```

`seconds` accepts integers from 1 to 120 and defaults to 60. `seed` is optional. A completed job returns an `output.audio_url` valid for one hour. Use `delayTime` to track queue and startup latency, and `output.generation_ms` and `output.delivery_ms` to track generation and file delivery. Manage retention through the bucket lifecycle settings.
