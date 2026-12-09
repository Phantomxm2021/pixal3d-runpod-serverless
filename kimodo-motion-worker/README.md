# Kimodo SOMA-RP v1.2 on Runpod Serverless

The queue worker accepts `prompt`, `seconds`, `seed` and an optional `motion_constraint`. It generates one 30 FPS clip and uploads an animated SOMA skeleton FBX to private S3-compatible storage. The FBX contains 77 SOMA joints and a root bone, with no mesh.

## Deploy

Select this branch in Runpod's GitHub deployment. Set the Dockerfile path to `/kimodo-motion-worker/Dockerfile`, the build context to `.` and the endpoint type to **Queue based**.

Start with one GPU from the **24 GB L4 / A5000 / 3090 / MIG 24 GB** Flex tier, zero active workers, at most one worker, a 5-second idle timeout, 45 GB of container disk and a 900-second execution timeout. NVIDIA documents about 17 GB of VRAM for all-GPU generation. The Runpod reference Flex rate for this tier is $0.75 per worker-hour. Cold starts, execution and idle time are billable. [NVIDIA quick start](https://research.nvidia.com/labs/sil/projects/kimodo/docs/getting_started/quick_start.html) · [Runpod pricing](https://www.runpod.io/pricing#serverless)

| Environment variable | Value |
| --- | --- |
| `HF_TOKEN` | Runpod secret reference for a Hugging Face read token with access to `meta-llama/Meta-Llama-3-8B-Instruct` |
| `KIMODO_OUTPUT_BUCKET` | Private S3-compatible output bucket |
| `KIMODO_OUTPUT_ENDPOINT_URL` | S3 API endpoint |
| `AWS_DEFAULT_REGION` | `auto` for R2 |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Runpod secret references with object write and read permission |

The image includes the pinned Kimodo diffusion weights. The text encoder loads once per worker. For faster cold starts, set the optional Runpod **Model** field to `meta-llama/Meta-Llama-3-8B-Instruct` and supply an authorized Hugging Face token to Runpod's model cache. Otherwise the encoder weights download on first use. [NVIDIA model installation](https://research.nvidia.com/labs/sil/projects/kimodo/docs/getting_started/installation.html) · [Runpod model caching](https://docs.runpod.io/serverless/endpoints/model-caching)

Objects are written under `kimodo-motion/`. The download URL expires after one hour. Object retention is controlled by the bucket lifecycle configuration.

## Generate and download a clip

```sh
curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"A person takes two steps forward and waves with their right hand.","seconds":4,"seed":42}}'
```

Poll with the returned job ID, then download the FBX when the status is `COMPLETED`.

```sh
curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/status/$JOB_ID" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" > motion-result.json

FBX_URL=$(jq -er 'select(.status == "COMPLETED") | .output.fbx_url' motion-result.json) &&
  curl -fsS "$FBX_URL" -o motion.fbx
```

| Input | Behavior |
| --- | --- |
| `prompt` | Required motion description, 1 to 1,000 characters |
| `seconds` | 0.7 to 10 seconds, default 4, rounded to the nearest frame |
| `seed` | Unsigned 32-bit integer, randomly chosen when omitted |
| `motion_constraint` | Optional `right-sword-slash-v1` for a right-to-left slash with sparse wrist and heading targets. Requires 1.5 to 10 seconds. |

The output includes `fbx_url`, `skeleton`, `frames`, `fps`, `seconds`, `seed`, `bytes`, `gpu`, `peak_vram_mib`, `load_ms`, `inference_ms`, `generation_ms` and `delivery_ms`. `generation_ms` includes FBX export. Runpod's job duration separately accounts for platform startup and queueing.

A constrained result also includes the applied `motion_constraint` and `constraint_metrics`. The worker rejects a clip if the wrist fails to cross the chest or the body turns too far.
