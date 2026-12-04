# VoxCPM2 游戏对白 API

RunPod Queue Serverless worker。用自然语言设计原创角色音色，也能注册 WAV、FLAC 或 MP3 参考音色。生成的对白为 48 kHz、单声道、16 位 PCM WAV，由 worker 直接写入私有 Cloudflare R2。音色保存在 R2，worker 缩到零之后仍可用同一个 `voice_id`。

## API 调用

在服务端调用 `POST https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/run`，用 `Authorization: Bearer $RUNPOD_API_KEY` 鉴权。提交后用 `GET /v2/$RUNPOD_ENDPOINT_ID/status/$JOB_ID` 查询。试听短句可用 `/runsync`。`FAILED` 任务的详情和 `COMPLETED` 批次的逐行状态都应检查。

所有请求都用 `{"input": {...}}` 包裹。下面展示 `input` 的内容。

### 创建原创角色音色

```json
{
  "action": "create_original_voice",
  "name": "keeper",
  "description": "五十岁左右的女守门人，声音偏低，略微沙哑，咬字清楚",
  "audition_text": "城门落锁之前，所有人都必须回来。把这句话带给你的队长。",
  "seed": 20261204
}
```

返回 `voice_id` 和 `preview.audio_url`。试听确认后保存这个 ID。后续生成把这段试听样本当作音色锚点，让不同台词沿用同一角色的声线。新提交会生成新的音色 ID。

### 创建参考音色

1. 提交 `{"action":"reference_upload","format":"wav"}`。使用返回的 `upload_url` 和 `headers` 把参考音频直接 PUT 到 R2。上传链接有效期 15 分钟。
2. 提交 `{"action":"create_reference_voice","name":"keeper-alt","reference_key":"<上一步返回的 reference_key>","transcript":"参考音频中逐字读出的文本"}`。也可用 `audio_base64` 上传不超过 3 MiB 的原始音频。
3. 保存结果中的 `voice_id`。支持 1–30 秒、单声道或立体声的 WAV、FLAC、MP3。R2 参考文件最大 8 MiB。建议使用一段干净、连续的单人原声。

`transcript` 可选。选择 `clone_mode: "continuation"` 时必须已保存准确转录，模型沿用参考片段的节奏和表现。默认的 `style` 模式使用参考音色并接受每句情绪和表演指令。原创音色的试听台词会自动保存为转录。

### 指定音色、情绪和台词

```json
{
  "action": "generate",
  "voice_id": "<已保存的 voice_id>",
  "text": "快，把门闩插上！他们已经到桥头了。",
  "emotion": "压低声音，紧张而急切",
  "instruction": "前半句短促，后半句稍微加快"
}
```

省略 `voice_id` 时，可用 `instruction` 指定当次声音或进行普通 TTS。情绪和表演方向接受自然语言。可选参数包括 `seed`、`cfg`（默认 2.0）和 `temperature`（默认 1.0）。每句最多 320 字符。较长段落可分成多句。

### 一次上传参考人声和台词

调用 `POST /v2/$RUNPOD_ENDPOINT_ID/runsync?wait=120000`，将参考录音的文件内容转成 Base64，与台词一起提交。

```json
{
  "input": {
    "action": "generate",
    "audio_base64": "<WAV、MP3 或 FLAC 文件的 Base64>",
    "text": "城门快关了，跟我来。",
    "emotion": "压低声音，有些急切"
  }
}
```

支持 1–30 秒、文件原始大小最多 3 MiB。发送纯 Base64 字符串。此次参考人声用于生成当前台词，R2 保存生成的 WAV。请求状态为 `COMPLETED` 时，从 `output.audio_url` 取有效期一小时的试听链接。若排队超过同步等待时间且响应带有任务 ID，用 `/status/{id}` 查询同一个任务。

默认 `style` 模式可提交 `emotion` 和 `instruction`。若要沿用参考录音的原始表现，用 `clone_mode: "continuation"` 和参考录音的逐字 `transcript`。

### 批量生成

```json
{
  "action": "generate_batch",
  "scene_id": "gate-01",
  "lines": [
    {"line_id":"01","voice_id":"<voice_id>","text":"都回城里去。","emotion":"克制而严厉"},
    {"line_id":"02","voice_id":"<voice_id>","text":"别回头！","emotion":"急切"}
  ]
}
```

每批最多 32 句，`line_id` 在同一批内唯一。返回顺序与输入一致，每行返回成功结果或错误，以及成功、失败数量。客户端可以只重提失败行。相同 RunPod 任务 ID 的重试写入相同对象位置。游戏若已保存 `r2_key`，可用 `{"action":"sign_audio","key":"<r2_key>"}` 重新获取有效期一小时的下载链接。用 `{"action":"get_voice","voice_id":"<voice_id>"}` 可查询音色和试听链接。

## 部署与性能

1. 从已连接的 GitHub 仓库部署源码时，选择 VoxCPM2 分支，Dockerfile 填 `/voxcpm2-worker/Dockerfile`，Build context 填 `/voxcpm2-worker`。也可以用 **Build VoxCPM2 RunPod Image** 的 GitHub Actions 镜像 digest。私有镜像需要 RunPod 镜像读取凭据。
2. 创建 Queue 类型端点。选择 RTX 4000 Ada 或 RTX A4000 16 GB、每 worker 一卡、Active workers = 0、Max workers = 1、Idle timeout = 15 秒、Execution timeout = 300 秒。有可用 FlashBoot 名额时可启用。
3. RunPod **Model** 字段填 `openbmb/VoxCPM2`。Worker 默认从 `/runpod-volume/huggingface-cache/hub` 读缓存，不会在请求期间下载权重。自备权重时可用 `VOXCPM_MODEL_PATH`。选用其他 Hugging Face 缓存时可设置 `HF_HUB_CACHE` 与 `VOXCPM_MODEL_REVISION`。只有配置 `VOXCPM_ALLOW_DOWNLOAD=1` 才允许从 Hugging Face 下载。
4. 设置 `VOXCPM_R2_BUCKET`、`VOXCPM_R2_ENDPOINT_URL`，以及 RunPod Secret 注入的 `AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY`。参考上传使用 `voxcpm2/incoming/`，音色与音频分别使用 `voxcpm2/voices/`、`voxcpm2/audio/`。

Nano-vLLM 在单 GPU 进程内并发执行，默认 4 路，显存分配比默认 0.64。用 `VOXCPM_CONCURRENCY` 和 `VOXCPM_GPU_MEMORY` 调整。默认使用 CUDA graph，若加载阶段报告显存不足则切到 eager。设置 `VOXCPM_EAGER=1` 可直接用 eager。音色样本只编码一次，保存到 R2 并在热 worker 上复用，上传和 CPU WAV 编码与 GPU 推理解耦。

用 `{"action":"diagnostics","load_model":true}` 检查权重加载、引擎模式与加载时长。RunPod 的 `delayTime` 记录排队和启动等待，单句结果中的 `generation_ms`、`first_audio_ms`、`delivery_ms` 对应 GPU 生成、模型第一段音频和 R2 上传。批次另返回 `batch_ms` 和 `audio_seconds`，可计算整批吞吐。首次调用同时记录 worker 内模型初始化耗时。
