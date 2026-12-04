# SkinTokens on RunPod Serverless

把带纹理的 GLB 网格转成带骨架和蒙皮的 GLB，并写入私有 Cloudflare R2。worker 使用 VAST-AI 的 TokenRig GRPO 和 FSQ-CVAE 权重。

## RunPod 部署

- 用 **Build SkinTokens RunPod Image** 生成的镜像 digest 新建 Queue endpoint。也可以从 GitHub 源码构建，Dockerfile 路径填 `/skintokens-worker/Dockerfile`，Build context 填 `/skintokens-worker`。容器命令用镜像默认值。
- 选单张 **RTX 4090（24 GB）**。有可用名额时启用 FlashBoot。Active Workers 设为 0，Max Workers 设为 1，Idle Timeout 设为 15 秒，Execution Timeout 设为 300 秒，Container Disk 设为 20 GB。一个 worker 同时处理一个 GLB。低频调用可缩容到零。
- 配置 `SKINTOKENS_R2_BUCKET` 和 `SKINTOKENS_R2_ENDPOINT_URL`。用 RunPod Secrets 注入 `AWS_ACCESS_KEY_ID` 和 `AWS_SECRET_ACCESS_KEY`。R2 凭据需要读写同一个私有桶。R2 endpoint 使用 `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`。

镜像包含两个固定版本的权重和 Qwen 配置，运行时离线。模型首次生成时载入 GPU，此后由同一个 worker 复用。Blender 导入和导出在独立进程运行。推理使用 BF16、PyTorch SDPA 和 KV cache。默认用 3 条 beam，上游示例默认 10 条。减少 beam 能降低自回归生成的计算量，也可能改变骨架结果。用同一输入和 seed 对比 `num_beams=1`、`3`、`10` 后再按资产选择。

## API

调用来自应用后端。使用 `Authorization: Bearer $RUNPOD_API_KEY` 鉴权。

```sh
api="https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID"
curl -fsS "$api/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"input":{"glb_key":"pixal3d/0123456789abcdef0123456789abcdef.glb","seed":42}}'

curl -fsS "$api/status/$JOB_ID" -H "Authorization: Bearer $RUNPOD_API_KEY"
```

| 字段 | 说明 |
|---|---|
| `glb_key` | 同一 R2 桶中的 Pixal3D 输出或通过 `sign_upload` 创建的输入对象。上限 64 MiB。 |
| `glb_base64` | 小文件可直接以 Base64 提交，原文件上限 4 MiB。与 `glb_key` 二选一。 |
| `seed` | 非负 32 位整数，默认 42。 |
| `num_beams` | 1–10，默认 3。 |
| `use_skeleton` | 默认 false。为 true 时使用输入 GLB 的 armature 约束生成，导出采用 SkinTokens 重建的骨架。 |
| `preserve_materials` | 默认 true。将生成的骨架和蒙皮转移回原始网格，保留原始材质和尺寸。 |

输入使用内嵌纹理的 GLB 2.0。网格上限 30 万顶点、60 万三角面。调用 `{"input":{"action":"sign_upload"}}` 取得 `upload_url` 和 `glb_key`。对 URL 发起 PUT，`Content-Type: model/gltf-binary`，请求体为文件字节。URL 有效 15 分钟。

任务完成后读取 `output.glb_url`（有效 1 小时）和长期可保存的 `output.r2_key`（`skintokens/rigged/` 下）。用 `{"input":{"action":"sign_download","r2_key":"<生成返回的 key>"}}` 续签。JSON 同时返回骨骼数、模型版本、GPU 名称、峰值显存和各阶段耗时。检查 RunPod 状态及 `output.error`。

## 性能验证

用同一个 GLB 连续提交冷、热两次请求，确认第二次 `workerId` 相同且 `model_load_ms` 为 0。记录 RunPod `delayTime`、`executionTime`，以及输出的 `model_load_ms`、`preprocess_ms`、`generation_ms`、`export_ms`、`delivery_ms`、`peak_vram_mib`。下载 R2 签名 URL 并验证输出 GLB 包含蒙皮。
