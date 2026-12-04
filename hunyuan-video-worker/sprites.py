"""Frame sampling, alpha extraction, loop repair and atlas packing."""
import io
import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image

SOURCE_FPS = 24
PADDING = 2


def sample_frames(frames, fps):
    # A 49-frame generation covers timestamps 0 through 2 s inclusive.
    count = max(1, round((len(frames) - 1) * fps / SOURCE_FPS))
    return [frames[round(index * SOURCE_FPS / fps)] for index in range(count)]


@lru_cache(maxsize=1)
def segmenter():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    model = os.environ.get("HY_VIDEO_MASK_MODEL", "/opt/matting/isnet-general-use.onnx")
    return onnxruntime.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def subject_mask(session, frame):
    resized = frame.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    image = np.asarray(resized, dtype=np.float32)
    image = image / max(1, float(image.max())) - 0.5
    prediction = session.run(None, {session.get_inputs()[0].name: image.transpose(2, 0, 1)[None]})[0][0, 0]
    low, high = float(prediction.min()), float(prediction.max())
    pixels = np.round((prediction - low) * (255 / max(high - low, 1e-6))).astype(np.uint8)
    mask = Image.fromarray(pixels).resize(frame.size, Image.Resampling.LANCZOS)
    return mask.point(lambda value: 0 if value < 8 else value)


def remove_background(frames, mode):
    if mode == "none":
        return [frame.convert("RGBA") for frame in frames]
    if mode == "subject":
        session = segmenter()
        results = []
        for frame in frames:
            rgba = frame.convert("RGBA")
            rgba.putalpha(subject_mask(session, frame))
            results.append(rgba)
        return results

    results = []
    for frame in frames:
        rgb = np.asarray(frame.convert("RGB"), dtype=np.float32) / 255
        if mode == "black":
            strength = rgb.max(axis=2)
            alpha = np.clip((strength - 0.025) / 0.975, 0, 1)
            rgb = rgb / np.maximum(strength[:, :, None], 1 / 255)
        else:
            other_channels = np.maximum(rgb[:, :, 0], rgb[:, :, 2])
            spill = rgb[:, :, 1] - other_channels
            alpha = 1 - np.clip((spill - 0.07) / 0.27, 0, 1)
            rgb[:, :, 1] -= np.maximum(spill, 0) * (1 - alpha)
        rgba = np.dstack((rgb, alpha))
        rgba[alpha == 0] = 0
        results.append(Image.fromarray(np.rint(rgba.clip(0, 1) * 255).astype(np.uint8)))
    return results


def repair_loop(frames, mode):
    if mode == "none" or len(frames) < 3:
        return frames, {"method": "none"}
    if mode == "pingpong":
        return frames + frames[-2:0:-1], {"method": "pingpong"}

    # Find a return pose late in the clip. Premultiplication ignores RGB under alpha.
    previews = [
        np.asarray(frame.convert("RGBa").resize((80, 80), Image.Resampling.BOX), dtype=np.float32)
        for frame in frames
    ]
    first = previews[0]
    start = max(2, math.ceil((len(frames) - 1) * 0.65))
    end = min(
        range(start, len(frames)),
        key=lambda index: np.abs(previews[index] - first).mean()
        + 2.0 * (len(frames) - 1 - index) / len(frames),
    )
    # Keep forward motion. Feather the last few frames toward the start in
    # premultiplied alpha and omit the duplicate of the first frame.
    frames = frames[:end + 1]
    feather = min(3, max(1, len(frames) // 6))
    for index in range(feather):
        frames[-feather + index] = Image.blend(
            frames[-feather + index].convert("RGBa"),
            frames[0].convert("RGBa"),
            (index + 1) / (feather + 1),
        ).convert("RGBA")
    return frames, {"method": "crossfade", "blend_frames": feather, "source_end_index": end}


def pack_sheet(frames, fps, sprite_size, requested_columns, loop):
    bounds = None
    for frame in frames:
        frame_bounds = frame.getchannel("A").getbbox()
        if frame_bounds and bounds:
            left, top, right, bottom = bounds
            x0, y0, x1, y1 = frame_bounds
            bounds = (min(left, x0), min(top, y0), max(right, x1), max(bottom, y1))
        elif frame_bounds:
            bounds = frame_bounds
    if bounds is None:
        raise ValueError("No foreground detected. Try a different background mode or input image.")

    left, top, right, bottom = bounds
    source_width, source_height = frames[0].size
    bounds = (max(0, left - 2), max(0, top - 2), min(source_width, right + 2), min(source_height, bottom + 2))
    left, top, right, bottom = bounds
    scale = min(1, sprite_size / max(right - left, bottom - top))
    width = max(1, round((right - left) * scale))
    height = max(1, round((bottom - top) * scale))
    stride_x, stride_y = width + PADDING * 2, height + PADDING * 2
    count = len(frames)
    max_columns, max_rows = 4096 // stride_x, 4096 // stride_y
    min_columns = math.ceil(count / max_rows)
    if min_columns > max_columns:
        raise ValueError("Atlas exceeds 4096 pixels per side. Reduce sprite size or FPS.")
    columns = requested_columns or max(min_columns, min(max_columns, round(math.sqrt(count * stride_y / stride_x))))
    columns = min(count, columns)
    if not min_columns <= columns <= max_columns:
        raise ValueError("Atlas exceeds 4096 pixels per side with these columns.")
    rows = math.ceil(count / columns)
    sheet = Image.new("RGBA", (columns * stride_x, rows * stride_y))
    # Keep the source canvas's bottom center as the anchor unless trimming
    # removes it, in which case use the nearest location inside the crop.
    pivot = {"x": min(1.0, max(0.0, (source_width / 2 - left) / (right - left))), "y": 1.0}
    records = {}
    for index, frame in enumerate(frames):
        x = (index % columns) * stride_x + PADDING
        y = (index // columns) * stride_y + PADDING
        tile = frame.crop(bounds).resize((width, height), Image.Resampling.LANCZOS)
        # Copy alpha directly so soft edges stay straight-alpha.
        sheet.paste(tile, (x, y))
        records[f"frame_{index:03d}"] = {
            "frame": {"x": x, "y": y, "w": width, "h": height},
            "rotated": False,
            "trimmed": False,
            "spriteSourceSize": {"x": 0, "y": 0, "w": width, "h": height},
            "sourceSize": {"w": width, "h": height},
            "pivot": pivot,
            "duration": round((index + 1) * 1000 / fps) - round(index * 1000 / fps),
        }

    output = io.BytesIO()
    sheet.save(output, format="PNG", compress_level=3)
    return output.getvalue(), {
        "frames": records,
        "animations": {"animation": list(records)},
        "meta": {
            "image": "sprites.png",
            "format": "RGBA8888",
            "size": {"w": sheet.width, "h": sheet.height},
            "scale": "1",
            "frame_count": len(records),
            "fps": fps,
            "columns": columns,
            "rows": rows,
            "padding": PADDING,
            "source_crop": {"x": left, "y": top, "w": right - left, "h": bottom - top},
            "loop": loop,
        },
    }
