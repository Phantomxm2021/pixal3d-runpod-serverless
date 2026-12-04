# HunyuanVideo 1.5 Sprite Sheet API

RunPod 的异步 Queue Worker。上传一张图，生成 480p 视频，按指定 FPS 抽帧，再抠图、修复循环并打包。输出统一尺寸的 RGBA 图集、帧坐标、时长和轴心。可同时返回生成的 MP4。

默认使用 480p I2V Step Distilled、8 步、49 个源帧、12 FPS 图集和最长边 192 px。49 个源帧按 24 FPS 覆盖 2 秒。4 步可用于快速预览，12 步可用于质量对照。

## 部署

1. 在 RunPod Serverless 新建 GitHub Queue Endpoint。选此分支，Dockerfile 使用 `/hunyuan-video-worker/Dockerfile`，构建上下文使用仓库根目录。
2. 在许可覆盖的数据中心使用单卡 48 GB GPU。Active workers 设为 0，最大 worker 数初始设为 1，Idle timeout 在连续提交场景下设为 30 秒，Execution timeout 设为 900 秒。根据排队时间和请求间隔调整 worker 数与空闲时间。
3. 在 **Model** 处填写 `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled`。模型文件约 35 GB，Worker 优先从 RunPod 模型缓存读固定版本。缓存未命中时会使用本地磁盘下载，配置至少 60 GB Container Disk。
4. 配置私有 R2 或兼容 S3 后，Worker 返回一小时有效的独立 PNG 和 JSON 下载地址。未配置对象存储时返回内联 PNG 和 JSON。

| 环境变量 | 对象存储配置 |
| --- | --- |
| `HY_VIDEO_OUTPUT_BUCKET` | 私有桶。省略则开启内联返回 |
| `HY_VIDEO_OUTPUT_ENDPOINT_URL` | R2 或兼容 S3 的 API 地址。AWS S3 可省略 |
| `AWS_DEFAULT_REGION` | 桶所在 AWS 区域。R2 填 `auto` |
| `AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY` | 使用 RunPod Secret 引用桶的读写凭据 |

对象按任务写入 `hunyuan-video/<job-id>/`，包括 `sprites.png`、`sprites.json` 和按需生成的 `source.mp4`、`sprites.zip`。ZIP 内含该任务的 PNG、JSON 和已请求的 MP4。对象保留期限可通过桶的生命周期规则管理。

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
| `steps` | 8 | 可选 4、8 或 12，均使用 Step Distilled |
| `video_frames` | 49 | 支持 33、49、73、97、121，分别约 1.33、2、3、4、5 秒 |
| `fps` | 12 | 抽帧帧率，6–24 的整数。指定 `output_frames` 时，输出播放帧率根据实际周期换算 |
| `sprite_size` | 192 | 单帧最长边上限，32–512 px |
| `columns` | 自动 | 可选 1–32 列，图集每边最多 4096 px |
| `layout` | `auto` | `horizontal` 输出单行等大帧格，不与 `columns` 同时使用 |
| `output_frames` | 自动 | 1–64。循环修复后取指定帧数，并保留选中动画的时长。横向布局受图集宽度上限限制 |
| `pivot_mode` | `ground` | `ground` 使用统一底部轴心，`center` 使用统一中心轴心 |
| `character_height` | 省略 | 角色参考高度，16 px 至 `sprite_size`。同一角色各动作传相同的母图与高度。需使用 `ground` 和抠图 |
| `one_shot` | 省略 | 为攻击、跳跃、特效等设定起手、生效和收招时长。启用后 `loop` 默认为 `none`，至少导出 4 帧 |
| `background` | `auto` | 透明源图自动使用绿幕，其他源图使用 IS-Net 主体分割。可显式使用 `subject`、`green`、`black`、`none` |
| `loop` | `auto` | 按前景和运动方向寻找完整周期，找不到时保留顺序。`cycle` 强制尝试找周期。`idle` 在没有匹配周期时可改用往返。还支持 `crossfade`、`pingpong` 和 `none` |
| `include_video` | `false` | 返回原始生成视频，H.264，24 FPS |
| `include_bundle` | `false` | 额外生成 ZIP，需配置对象存储 |
| `seed` | 随机 | 0 至 4294967295 的整数 |

`black` 适用于黑底的发光、火焰和粒子。黑色造型细节建议使用 `subject` 或 `green`。带绿色前景的透明图指定 `subject`，以保留该颜色。走跑可用 `cycle`，呼吸和摆动可用 `idle`，单次攻击和爆发特效用 `none`。`loop.closed` 表示是否生成了循环，有 `reason` 时可用于诊断自动选择。`idle` 的往返结果在未指定 `columns` 时复用反向帧的纹理位置，动画顺序以 JSON 为准。旧版淡化可显式设为 `crossfade`，仍可能出现重影。

`character_height` 用抠图后的源帧 0 测量高度，并取轮廓下沿中部作为脚底参考。每个动作内固定缩放和轴心，游戏端按各帧的 `pivot` 放置即可保留跳跃和下蹲。图集尺寸可随动作范围变化。动作范围超出 `sprite_size` 时提高上限。响应和图集 `meta.registration` 提供参考帧、原高度和锚点。

`one_shot` 可传 `{"startup_ms":200,"active_ms":150,"recovery_ms":350}`，每段支持 30–2000 毫秒。可以附上 `"source_frames":[0,14,22,48]`，分别指定源视频的起手、命中、收招开始和末帧，使用 24 FPS 从 0 开始的索引。省略时按画面变化估计边界，并返回 `estimated: true`。`one_shot.events_ms` 给出 `impact`、`recovery` 和 `end` 的播放时刻。播放端使用每帧的 `duration`，可在确认命中画面后用手动源帧索引重新打包。

## 读取图集

配置 R2 后读取 `output.sprites_png_url` 和 `output.atlas_url`。`include_video` 和 `include_bundle` 分别增加 `video_mp4_url` 和 `bundle_url`。未配置对象存储时读取 `output.sprites_png_base64` 和 `output.atlas`，PNG 和可选 MP4 的合计上限是 7 MB。输出包含 `frame_count`、`duration_ms`、`fps`、`layout`、实际抠图方式、循环方式、种子与各阶段耗时。

`model_load_ms` 记录首次初始化模型的时间，`inference_ms` 记录视频推理，`postprocess_ms` 包含图集和可选 MP4 编码，`delivery_ms` 记录交付用时。RunPod 返回的 `delayTime` 是端到端体验中的排队与启动时间，估算费用时应使用 Worker 实际计费时间。

多帧循环的 `loop.seam.last_to_first` 是实际导出末帧回到首帧的变化量，`loop.seam.adjacent_p95` 是动画内部相邻帧变化量的第 95 百分位。两者是基于缩略图的预乘 RGBA 平均绝对差，范围为 0–1。数值用于检查接缝，角色步态仍需结合预览判断。方法参考 [Agent Sprite Forge 的循环审查](https://github.com/0x0funky/agent-sprite-forge/blob/539cdd6646ffd77355a2a2c9ce2fe78326561489/skills/video2dsprite/references/animation-review.md)。

图集 JSON 使用 TexturePacker JSON Hash 布局。`animations.animation` 提供顺序，`frames` 的 `frame` 是图集中不含边距的像素矩形，`duration` 为毫秒。所有帧使用同一个裁剪区和轴心，因此播放时可复用同一位置。横向 8 帧可用 `"layout": "horizontal", "output_frames": 8`。按 JSON 中的矩形切图可避开每格的透明边距。若响应包含 `error`，可检查输入或 Worker 日志。

## 在 CPU 上重打包

首次请求带 `include_video: true` 并保存 MP4。之后可以在安装了 FFmpeg、NumPy 和 Pillow 的机器上调整帧率、图集大小和循环策略，复用同一次视频生成。

```sh
python3 repack.py source.mp4 --background green --loop idle --fps 12 \
  --layout horizontal --output-frames 8 --output ./knight-idle
```

输出目录须为新目录。`subject` 模式还需要 ONNX Runtime，并通过 `HY_VIDEO_MASK_MODEL` 提供 IS-Net 权重路径，文件来源和校验值见 Dockerfile。MP4 是有损编码，边缘像素可能与首次从模型内存帧生成的 PNG 略有差异。

保存同一个请求的 `output.atlas` 为 JSON 后，可用 `--cycle-from-atlas sprites.json` 沿用原始周期边界。压缩后的 MP4 有时会改变重新检测的结果，此选项可以在修改帧率、尺寸或抠图方式时保留原始周期。

`--character-height 120` 可用于同角色的各段 MP4。`--one-shot timing.json` 读取与 API 的 `one_shot` 对象相同的参数，适合在 CPU 上精确调整阶段时长与源帧边界。

Powered by Tencent HY. [Tencent HunyuanVideo 1.5 Community License](https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE)
