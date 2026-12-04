# HunyuanVideo 1.5 Sprite Sheet API

RunPod 的异步 Queue Worker。上传一张图，生成 480p 视频，按指定 FPS 抽帧，再抠图、修复循环并打包。输出统一尺寸的 RGBA 图集、帧坐标、时长和轴心。可同时返回生成的 MP4。

默认使用 480p I2V Step Distilled、8 步、49 个源帧、12 FPS 图集和最长边 192 px。49 个源帧按 24 FPS 覆盖 2 秒。需要更多动态细节时可选择 12 步。

## 部署

1. 在 RunPod Serverless 新建 GitHub Queue Endpoint。选此分支，Dockerfile 使用 `/hunyuan-video-worker/Dockerfile`，构建上下文使用仓库根目录。
2. 在许可覆盖的数据中心使用单卡 48 GB GPU，建议 A40、L40 或 L40S。Active workers 设为 0，最大 worker 数设为 1，Idle timeout 设为 5 秒，Execution timeout 设为 900 秒。
3. 在 **Model** 处填写 `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled`。模型文件约 35 GB，Worker 优先从 RunPod 模型缓存读固定版本。缓存未命中时会使用本地磁盘下载，配置至少 60 GB Container Disk。
4. 默认直接在响应里返回 PNG 和 JSON。落盘交付可配置私有 S3 或 R2，Worker 会返回一小时有效的 ZIP 下载地址。

| 环境变量 | 对象存储配置 |
| --- | --- |
| `HY_VIDEO_OUTPUT_BUCKET` | 私有桶。省略则开启内联返回 |
| `HY_VIDEO_OUTPUT_ENDPOINT_URL` | R2 或兼容 S3 的 API 地址。AWS S3 可省略 |
| `AWS_DEFAULT_REGION` | 桶所在 AWS 区域。R2 填 `auto` |
| `AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY` | 使用 RunPod Secret 引用桶的读写凭据 |

ZIP 内含 `sprites.png`、`sprites.json` 和可选的 `source.mp4`。对象位于 `hunyuan-video/` 前缀下，保留期限可通过桶的生命周期规则管理。

## 调用

由应用后端保管 RunPod API Key。下面使用 Python 把本地图片打包成请求 JSON，再通过 RunPod 异步提交。

```sh
python3 - input.png > request.json <<'PY'
import base64
import json
import pathlib
import sys

image = pathlib.Path(sys.argv[1]).read_bytes()
print(json.dumps({"input": {
    "image_base64": base64.b64encode(image).decode("ascii"),
    "prompt": "The character breathes gently and blinks, returning to the starting pose.",
    "seed": 42
}}))
PY

curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

保存返回的任务 `id`，轮询直到 `COMPLETED` 或 `FAILED`。

```sh
curl -fsS "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/status/$JOB_ID" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" > sprite-result.json
```

| `input` 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `image_base64` | 必填 | PNG、JPEG 或 WebP。支持 Base64 和带 MIME 类型的 Data URL。最多 7 MB、16 MP，短边至少 32 px，长短边比例最多 4:1 |
| `prompt` | 待机动作 | 动作描述，最多 1,000 字符 |
| `steps` | 8 | 可选 8 或 12，均使用 Step Distilled |
| `video_frames` | 49 | 支持 33、49、73、97、121，分别约 1.33、2、3、4、5 秒 |
| `fps` | 12 | 图集播放帧率，6–24 的整数 |
| `sprite_size` | 192 | 单帧最长边上限，32–512 px |
| `columns` | 自动 | 可选 1–32 列，图集每边最多 4096 px |
| `background` | `auto` | 透明源图自动使用绿幕，其他源图使用 IS-Net 主体分割。可显式使用 `subject`、`green`、`black`、`none` |
| `loop` | `crossfade` | 选择最接近起点的后段帧并淡化接缝。也可使用 `pingpong` 往返播放或 `none` 保留顺序 |
| `include_video` | `false` | 返回原始生成视频，H.264，24 FPS |
| `seed` | 随机 | 0 至 4294967295 的整数 |

`black` 适用于黑底的发光、火焰和粒子。黑色造型细节建议使用 `subject` 或 `green`。带绿色前景的透明图指定 `subject`，以保留该颜色。往返播放适合呼吸、摆动等能自然反向的动作。淡化接缝可能缩短实际循环并产生少量重影。

## 读取图集

默认响应包含 `output.sprites_png_base64` 和 `output.atlas`。配置对象存储后读取 `output.bundle_url`。返回 `frame_count`、`fps`、实际抠图方式、循环方式、种子与各阶段耗时。内联模式下 PNG 和可选 MP4 的合计上限是 7 MB。

图集 JSON 使用 TexturePacker JSON Hash 布局。`animations.animation` 提供顺序，`frames` 的 `frame` 是图集中不含边距的像素矩形，`duration` 为毫秒。所有帧使用同一个裁剪区和轴心，因此播放时可复用同一位置。若 RunPod 报告 `FAILED`，使用响应的 `error` 诊断输入或检查 Worker 日志。

Powered by Tencent HY. [Tencent HunyuanVideo 1.5 Community License](https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE)
