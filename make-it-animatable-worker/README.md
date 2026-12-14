# Make-It-Animatable on RunPod Serverless

Worker for rigging unskinned humanoid GLB meshes with the official Make-It-Animatable v1 model and its original Mixamo bone names. It delivers a standalone skinned GLB. The worker uses the upstream Blender export and reports the original joint names.

## Deployment

Create a private RunPod Serverless Queue API endpoint using GitHub source build. Set Dockerfile to `make-it-animatable-worker/Dockerfile` and build context to `make-it-animatable-worker`. Use Linux/amd64 and the image’s default command.

Choose the 24 GB Flex tier with L4, A5000, or 3090, one GPU per worker, zero active workers and maximum one worker. Leave RunPod’s default lifecycle and job retention settings. Published image can be rolled back through RunPod Releases.

Set `MIA_R2_BUCKET` and `MIA_R2_ENDPOINT_URL` to the existing private R2 bucket. Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `HF_TOKEN` using the platform’s existing Secret references. The Hugging Face credential must already have access to `jasongzy/Mixamo`. The worker lazily fetches the two official pinned FBX files on its first generate job. Only public pinned model weights are included in the image. The R2 prefix `make-it-animatable/` must have no lifecycle expiration policy. Signed URLs expire independently of stored objects.

## Queue API

Use the existing RunPod API authentication with `https://api.runpod.ai/v2/<endpoint>`. Check `output.error` as well as the job status.

| Action | Input | Output |
| --- | --- | --- |
| `sign_upload` | `{"action":"sign_upload"}` | `glb_key`, signed PUT URL, content type, limit and expiry. Send the original GLB bytes with `Content-Type: model/gltf-binary`. |
| `generate` | `{"glb_key":"make-it-animatable/incoming/<id>.glb"}` or `{"glb_base64":"..."}` | `r2_key`, signed GET URL, model versions, byte count, joint names, and timings. Omit `action` to use generate. |
| `sign_download` | `{"action":"sign_download","r2_key":"make-it-animatable/rigged/<id>.glb"}` | Fresh signed GET URL for the existing private output object. |

Inputs may also use an existing `pixal3d/<id>.glb` object in the same bucket. R2 input and output limits are 64 MiB and the inline input limit is 4 MiB. The upload URL is valid for 15 minutes and the download URL for one hour. Keep the R2 key for re-signing after RunPod removes its own status record. Sign operations do not load or run the model. The GPU inference subprocess is isolated per generation job to use Blender on its main thread and to release GPU memory afterward.

Submit a single async generation job with `POST /run`, then poll its job ID with `GET /status/<id>`. Use `POST /runsync` for the signing operations. For offline HTTP/worker contract checks, run `python -m unittest discover -s make-it-animatable-worker -p 'test_*.py'` from the repository root.
