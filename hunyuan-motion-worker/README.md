# HY-Motion 1.0 on RunPod Serverless

This queue worker uses Tencent's standard HY-Motion 1.0 model to generate one 3D character animation per text prompt. The response contains a binary FBX with Tencent's template mesh and skeleton. It omits textures to fit the RunPod JSON response.

## Deploy

Use the GitHub source for this branch in RunPod with Dockerfile path `/hunyuan-motion-worker/Dockerfile` and build context `.`. Select Queue, one 48 GB GPU per worker, zero active workers, a maximum of one worker, and at least 40 GB of container disk. Use a data center within the territory covered by the Tencent license. The Docker build verifies that the upstream FBX exporter produces a binary file within the API size budget.

Set **Model** to `Qwen/Qwen3-8B` so RunPod can provision the shared Hugging Face cache. The worker uses pinned revisions of the public Qwen, CLIP and HY-Motion weights. It fetches missing model files when it gets the first valid job. Allow for downloads during a cold start and use an execution timeout of at least 600 seconds.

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

python3 - <<'PY'
import base64
import json
from pathlib import Path

result = json.loads(Path("motion-result.json").read_text())
if result.get("status") != "COMPLETED":
    raise SystemExit(f"Job status: {result.get('status')}")
Path("motion.fbx").write_bytes(base64.b64decode(result["output"]["fbx_base64"]))
PY
```

| Field | Behavior |
| --- | --- |
| `prompt` | Required. A motion description of up to 1,000 characters. |
| `seconds` | Optional. 0.7 to 12 seconds, default 4. Rounded to the nearest frame at 30 FPS. |
| `seed` | Optional. An unsigned 32-bit integer. Random when omitted. |

The output also includes `frames`, `fps`, `seconds`, `seed`, `bytes`, and `generation_ms`. The generation measurement includes FBX export and excludes model download and startup.

Powered by Tencent HY. [Tencent HY-Motion 1.0 Community License Agreement](https://huggingface.co/tencent/HY-Motion-1.0/blob/620dd559f8d964aac2f82f1204fe6a35ad8ad14d/LICENSE.txt).
