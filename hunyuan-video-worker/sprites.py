"""Frame sampling, alpha extraction, loop repair and atlas packing."""
import io
import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter

SOURCE_FPS = 24
PADDING = 2
LOOP_MODES = ("auto", "cycle", "idle", "crossfade", "pingpong", "none")
BACKGROUND_MODES = ("subject", "green", "black", "none")
LAYOUTS = ("auto", "horizontal")
PIVOTS = ("ground", "center")


def sample_frames(frames, fps, include_endpoint=False):
    # A 49-frame generation covers timestamps 0 through 2 s inclusive.
    count = max(1, round((len(frames) - 1) * fps / SOURCE_FPS))
    if include_endpoint and round(count * SOURCE_FPS / fps) < len(frames):
        count += 1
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
            # Despill at the silhouette, including opaque pixels touching
            # transparency. Preserve intended greens inside the foreground.
            matte = Image.fromarray(np.rint(alpha * 255).astype(np.uint8))
            edge = 1 - np.asarray(matte.filter(ImageFilter.MinFilter(3)), dtype=np.float32) / 255
            rgb[:, :, 1] -= np.maximum(spill, 0) * edge
        rgba = np.dstack((rgb, alpha))
        rgba[alpha == 0] = 0
        results.append(Image.fromarray(np.rint(rgba.clip(0, 1) * 255).astype(np.uint8)))
    return results


def detect_cycle(frames, fps, preserve_bursts):
    bounds = foreground_bounds(frames)
    if bounds is None:
        return None, "no_foreground"
    # A shared crop prevents transparent space from drowning out motion on small sprites.
    previews = np.stack([
        np.asarray(frame.crop(bounds).convert("RGBa").resize((48, 48), Image.Resampling.BOX), dtype=np.float32)
        for frame in frames
    ]) / 255
    alpha = previews[:, :, :, 3].mean(axis=(1, 2))
    if preserve_bursts and max(alpha[0], alpha[-1]) < 0.15 * alpha.max():
        return None, "one_shot"

    # Compare appearance and the direction of motion at both boundaries. A
    # matching silhouette alone can pair opposite phases of a walk or bounce.
    previews[:, :, :, 3] *= 2
    deltas = np.abs(np.diff(previews, axis=0)).mean(axis=(1, 2, 3))
    motion = float(np.quantile(deltas, 0.75))
    if motion < 0.003:
        return None, "low_motion"
    velocities = np.gradient(previews, axis=0)
    accumulated_motion = np.r_[0, np.cumsum(deltas, dtype=np.float64)]
    best = None
    min_period = max(4, math.ceil(fps * 0.4))
    for period in range(min_period, len(frames)):
        appearance = np.abs(previews[period:] - previews[:-period]).mean(axis=(1, 2, 3))
        velocity = np.abs(velocities[period:] - velocities[:-period]).mean(axis=(1, 2, 3))
        travel = (accumulated_motion[period:] - accumulated_motion[:-period]) / period
        valid = (appearance <= max(0.008, 0.95 * motion)) & (velocity <= max(0.012, 1.2 * motion))
        valid &= travel >= deltas.mean() * 0.7
        for start in np.flatnonzero(valid):
            score = float((appearance[start] + 0.65 * velocity[start]) / motion + 0.12 * period / len(frames))
            candidate = (score, int(start), int(start + period))
            if best is None or candidate < best:
                best = candidate
    if best is None:
        return None, "no_matching_cycle"
    return best, None


def repair_loop(frames, mode, fps=12):
    if mode == "none" or len(frames) < 3:
        return frames, {"method": "none", "closed": False}
    if mode == "pingpong":
        return frames + frames[-2:0:-1], {"method": "pingpong", "closed": True}
    if mode in ("auto", "cycle"):
        cycle, reason = detect_cycle(frames, fps, preserve_bursts=mode == "auto")
        if cycle is None:
            return frames, {"method": "none", "closed": False, "reason": reason}
        score, start, end = cycle
        return frames[start:end], {
            "method": "cycle", "closed": True, "source_start_index": start,
            "source_end_index_exclusive": end, "score": round(score, 4),
        }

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
    return frames, {"method": "crossfade", "closed": True, "blend_frames": feather, "source_end_index": end}


def foreground_bounds(frames):
    bounds = None
    for frame in frames:
        frame_bounds = frame.getchannel("A").getbbox()
        if frame_bounds and bounds:
            left, top, right, bottom = bounds
            x0, y0, x1, y1 = frame_bounds
            bounds = (min(left, x0), min(top, y0), max(right, x1), max(bottom, y1))
        elif frame_bounds:
            bounds = frame_bounds
    return bounds


def pack_sheet(
    frames, fps, sprite_size, requested_columns, loop, reuse_reversed_frames=False, *,
    layout="auto", output_frames=None, pivot_mode="ground",
):
    bounds = foreground_bounds(frames)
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
    duration_ms = 1000 * len(frames) / fps
    source_fps = fps
    if output_frames is not None:
        if loop.get("closed") or output_frames == 1:
            sample_interval = len(frames) / output_frames
        else:
            sample_interval = (len(frames) - 1) / (output_frames - 1)
        samples = [min(len(frames) - 1, round(index * sample_interval)) for index in range(output_frames)]
        frames = [frames[index] for index in samples]
        if loop["method"] == "cycle" and "cycle_source_fps" not in loop:
            loop = {**loop, "cycle_source_fps": source_fps}
        fps = round(1000 * len(frames) / duration_ms, 6)
    tiles = frames
    frame_slots = range(len(frames))
    if reuse_reversed_frames and layout != "horizontal":
        tiles = list({id(frame): frame for frame in frames}.values())
        slots = {id(frame): index for index, frame in enumerate(tiles)}
        frame_slots = [slots[id(frame)] for frame in frames]
    count = len(tiles)
    max_columns, max_rows = 4096 // stride_x, 4096 // stride_y
    min_columns = math.ceil(count / max_rows)
    if min_columns > max_columns:
        raise ValueError("Atlas exceeds 4096 pixels per side. Reduce sprite size or FPS.")
    if layout == "horizontal":
        if count > max_columns:
            raise ValueError("Horizontal atlas exceeds 4096 pixels. Reduce output_frames or sprite_size.")
        columns = count
    else:
        columns = requested_columns or max(min_columns, min(max_columns, round(math.sqrt(count * stride_y / stride_x))))
        columns = min(count, columns)
    if not min_columns <= columns <= max_columns:
        raise ValueError("Atlas exceeds 4096 pixels per side with these columns.")
    rows = math.ceil(count / columns)
    sheet = Image.new("RGBA", (columns * stride_x, rows * stride_y))
    # Keep the source canvas's bottom center as the anchor unless trimming
    # removes it, in which case use the nearest location inside the crop.
    pivot = {"x": 0.5, "y": 0.5} if pivot_mode == "center" else {
        "x": min(1.0, max(0.0, (source_width / 2 - left) / (right - left))), "y": 1.0,
    }
    for slot, frame in enumerate(tiles):
        x = (slot % columns) * stride_x + PADDING
        y = (slot // columns) * stride_y + PADDING
        tile = frame.crop(bounds).resize((width, height), Image.Resampling.LANCZOS)
        # Copy alpha directly so soft edges stay straight-alpha.
        sheet.paste(tile, (x, y))

    records = {}
    for index, slot in enumerate(frame_slots):
        x = (slot % columns) * stride_x + PADDING
        y = (slot // columns) * stride_y + PADDING
        records[f"frame_{index:03d}"] = {
            "frame": {"x": x, "y": y, "w": width, "h": height},
            "rotated": False,
            "trimmed": False,
            "spriteSourceSize": {"x": 0, "y": 0, "w": width, "h": height},
            "sourceSize": {"w": width, "h": height},
            "pivot": pivot,
            "duration": round((index + 1) * duration_ms / len(frames)) - round(index * duration_ms / len(frames)),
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
            "unique_frame_count": len(tiles),
            "fps": fps,
            "duration_ms": round(duration_ms),
            "layout": layout,
            "pivot_mode": pivot_mode,
            "cell_size": {"w": stride_x, "h": stride_y},
            "columns": columns,
            "rows": rows,
            "padding": PADDING,
            "source_crop": {"x": left, "y": top, "w": right - left, "h": bottom - top},
            "loop": loop,
        },
    }


def process_frames(
    frames, fps, sprite_size, columns, background, loop_mode, *,
    layout="auto", output_frames=None, pivot_mode="ground",
):
    include_endpoint = loop_mode in ("auto", "cycle", "idle")
    samples = sample_frames(frames, fps, include_endpoint=include_endpoint)
    foregrounds = remove_background(samples, background)
    repaired, loop = repair_loop(foregrounds, "auto" if loop_mode == "idle" else loop_mode, fps)
    if include_endpoint and not loop["closed"]:
        repaired = foregrounds[:len(sample_frames(frames, fps))]
        if loop_mode == "idle" and loop.get("reason") == "no_matching_cycle":
            repaired, loop = repair_loop(repaired, "pingpong", fps)
            loop["reason"] = "no_matching_cycle"
    reuse = loop_mode == "idle" and loop["method"] == "pingpong" and columns is None
    return pack_sheet(
        repaired, fps, sprite_size, columns, loop, reuse_reversed_frames=reuse,
        layout=layout, output_frames=output_frames, pivot_mode=pivot_mode,
    )
