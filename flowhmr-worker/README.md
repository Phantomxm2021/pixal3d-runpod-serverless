# FlowHMR on Runpod Serverless

Video-to-motion queue worker for non-commercial evaluation. Reads videos from the existing private R2 bucket under `flowhmr/input/` and writes 30 FPS SMPL-H NPZ and a skeleton-only FBX to `flowhmr/`. Download URLs expire after one hour.

## Deploy

Use `/flowhmr-worker/Dockerfile` with build context `flowhmr-worker`. Choose Queue, previous-generation 24 GB Flex, one GPU, zero active workers, one maximum worker, 5 seconds idle, FlashBoot and a 900-second execution timeout. Start with 40 GB of container disk.

| Variable | Value |
| --- | --- |
| `FLOWHMR_OUTPUT_BUCKET` | Existing private R2 bucket |
| `FLOWHMR_OUTPUT_ENDPOINT_URL` | Existing R2 S3 endpoint |
| `AWS_DEFAULT_REGION` | `auto` |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Existing R2 read/write secret references |
| `FLOWHMR_SMPLH_R2_KEY` | Authorized MANO/AMASS `smplh_amass_neutral` `model.npz` key |
| `HF_TOKEN` | Hugging Face secret with approved access to `facebook/sam-3d-body-dinov3` |
| `FLOWHMR_SAM_COMPILE` | Set to `1` to test backbone compilation |
| `FLOWHMR_SAM_CHUNK_SIZE` | Default SAM batch size, initially 16 |

Select `facebook/sam-3d-body-dinov3` as the Runpod cached model when the token is authorized. The worker checks the exact pinned revision before downloading. [Runpod model caching](https://docs.runpod.io/serverless/endpoints/model-caching)

## Input and output

Submit `{"input":{"video_key":"flowhmr/input/example.mp4","camera":"static","seed":0}}` to `/v2/$RUNPOD_ENDPOINT_ID/run`. Use a supported video up to 30 seconds, 128 MiB and 1080p. Camera modes are `pi4` (default), `static`, and `simplevo`. Optional parameters are `camera_interval` for Pi4, `sam_chunk_size` (4, 8, 16, 32) and `export_fbx` (defaults to true). Poll the job status for `npz_url` and `fbx_url`.

Benchmark matched static and moving videos on each GPU, including cold and warm requests. The worker reports load, per-stage inference, export and R2 delivery timings with allocated VRAM. Compare billable time and successful-job cost before switching tiers. [Upstream performance](https://github.com/flowhmr/flowhmr/blob/main/docs/performance.md)

[FlowHMR weights license](https://huggingface.co/fafsaf1/flowhmr-0.46B) · [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) · [SMPL-H](https://mano.is.tue.mpg.de/)
