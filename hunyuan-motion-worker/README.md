# HY-Motion 1.0 on RunPod Serverless

This queue worker uses Tencent's standard HY-Motion 1.0 model to generate one 3D character animation per text prompt. It uploads a binary FBX with Tencent's template mesh and skeleton to a private Cloudflare R2 bucket. The FBX omits embedded textures.

## Deploy

Use the GitHub source for this branch in RunPod with Dockerfile path `/hunyuan-motion-worker/Dockerfile` and build context `.`. Select Queue, one 48 GB GPU per worker, zero active workers, a maximum of one worker, and at least 40 GB of container disk. Use a data center within the territory covered by the Tencent license. The Docker build verifies that the upstream FBX exporter produces a binary file.

Set **Model** to `Qwen/Qwen3-8B` so RunPod can provision the shared Hugging Face cache. The worker uses pinned revisions of the public Qwen, CLIP and HY-Motion weights. It fetches missing model files when it gets the first valid job. Allow for downloads during a cold start and use an execution timeout of at least 600 seconds.

| Environment variable | Value |
| --- | --- |
| `HY_MOTION_OUTPUT_BUCKET` | Private R2 bucket name |
| `HY_MOTION_OUTPUT_ENDPOINT_URL` | Cloudflare R2 S3 API endpoint |
| `AWS_DEFAULT_REGION` | `auto` |
| `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` | RunPod secret references to R2 credentials with object read/write access |

Objects are stored under `hunyuan-motion/`. The presigned download URL expires after one hour. Configure object retention through the bucket lifecycle settings.

## Generate and download a motion

```sh
curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"input":{"prompt":"A person walks forward, stops, and waves with their right hand.","seconds":4,"seed":42}}'
```

Use the returned job ID to poll the status and save the completed FBX locally.

```sh
curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/status/$JOB_ID" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" > motion-result.json

FBX_URL=$(jq -er 'select(.status == "COMPLETED") | .output.fbx_url' motion-result.json) &&
  curl -fsS "$FBX_URL" -o motion.fbx
```

| Field | Behavior |
| --- | --- |
| `prompt` | Required. A motion description of up to 1,000 characters. |
| `seconds` | Optional. 0.7 to 12 seconds, default 4. Rounded to the nearest frame at 30 FPS. |
| `seed` | Optional. An unsigned 32-bit integer. Random when omitted. |

The output also includes `frames`, `fps`, `seconds`, `seed`, `bytes`, `generation_ms`, `delivery_ms`, and `url_expires_in_seconds`. Generation time includes FBX export. Delivery time includes the R2 upload and URL signing.

Powered by Tencent HY. [Tencent HY-Motion 1.0 Community License Agreement](https://huggingface.co/tencent/HY-Motion-1.0/blob/620dd559f8d964aac2f82f1204fe6a35ad8ad14d/LICENSE.txt).
