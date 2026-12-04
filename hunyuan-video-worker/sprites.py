"""Frame sampling, alpha extraction, loop repair and atlas packing."""
import io
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter

SOURCE_FPS = 24
PADDING = 2
LOOP_MODES = ("auto", "cycle", "idle", "crossfade", "pingpong", "none")
BACKGROUND_MODES = ("subject", "green", "black", "none")
LAYOUTS = ("auto", "horizontal")
PIVOTS = ("ground", "center")


@dataclass(frozen=True)
class OneShot:
    durations: tuple[int, int, int]
    source_frames: tuple[int, int, int, int] | None


def parse_one_shot(data, frame_count, output_frames):
    phases = ("startup_ms", "active_ms", "recovery_ms")
    if not isinstance(data, dict) or set(data).difference((*phases, "source_frames")):
        raise ValueError("Invalid one_shot. Provide startup_ms, active_ms and recovery_ms.")
    durations = tuple(data.get(phase) for phase in phases)
    if any(type(value) is not int or not 30 <= value <= 2000 for value in durations):
        raise ValueError("Each one_shot phase must be 30–2000 ms.")
    if frame_count < 4 or (output_frames is not None and output_frames < 4):
        raise ValueError("one_shot requires at least 4 source and output frames.")
    source_frames = data.get("source_frames")
    if "source_frames" in data:
        if (not isinstance(source_frames, list) or len(source_frames) != 4
                or any(type(index) is not int for index in source_frames)
                or not 0 <= source_frames[0] < source_frames[1] < source_frames[2] < source_frames[3] < frame_count):
            raise ValueError("one_shot.source_frames must be four increasing 24 FPS indices in the source clip.")
        source_frames = tuple(source_frames)
    return OneShot(durations, source_frames)


def estimate_action_frames(frames):
    previews = [frame.convert("RGB").resize((48, 48), Image.Resampling.BOX) for frame in frames]
    pixels = np.asarray(previews, dtype=np.float32) / 255
    energy = np.abs(np.diff(pixels, axis=0)).mean(axis=(1, 2, 3))
    energies = np.convolve(energy, [0.25, 0.5, 0.25], mode="same")
    threshold = max(0.002, float(np.quantile(energies, 0.9)) * 0.25)
    moving = np.flatnonzero(energies >= threshold)
    if not moving.size:
        raise ValueError("No clear motion for one_shot. Supply source_frames to set the phase boundaries.")
    start = min(int(moving[0]), len(frames) - 4)
    end = min(len(frames) - 1, max(start + 3, int(moving[-1]) + 2))
    impact = min(end - 2, max(start + 1, int(np.argmax(energies)) + 1))
    recovery = min(end - 1, max(impact + 1, round((impact + end) / 2)))
    return start, impact, recovery, end


def retime_action(frames, fps, output_frames, one_shot):
    start, impact, recovery, end = one_shot.source_frames or estimate_action_frames(frames)
    startup_ms, active_ms, recovery_ms = one_shot.durations
    recovery_start_ms = startup_ms + active_ms
    total_ms = recovery_start_ms + recovery_ms
    count = output_frames or min(64, max(4, round(total_ms * fps / 1000)))
    # Reserve one pose at the start of each phase and one at the final source frame.
    impact_slot = min(count - 3, max(1, round(count * startup_ms / total_ms)))
    recovery_slot = min(count - 2, max(impact_slot + 1, round(count * recovery_start_ms / total_ms)))
    indices = []
    durations = []
    for first, last, slots, duration in zip(
        (start, impact, recovery), (impact - 1, recovery - 1, end),
        (impact_slot, recovery_slot - impact_slot, count - recovery_slot), one_shot.durations,
    ):
        span = (last - first) / max(1, slots - 1)
        indices.extend(first + round(index * span) for index in range(slots))
        durations.extend(round((index + 1) * duration / slots) - round(index * duration / slots)
                         for index in range(slots))
    if min(durations) < 1:
        raise ValueError("one_shot timings require at least 1 ms per output frame. Reduce output_frames.")
    timing = {
        "events_ms": {"impact": startup_ms, "recovery": recovery_start_ms, "end": total_ms},
        "source_frames": [start, impact, recovery, end],
        "estimated": one_shot.source_frames is None,
    }
    return indices, durations, timing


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


def measure_loop_seam(sheet, records):
    previews = []
    for record in records.values():
        rect = record["frame"]
        x, y = rect["x"], rect["y"]
        tile = sheet.crop((x, y, x + rect["w"], y + rect["h"]))
        previews.append(tile.convert("RGBa").resize((48, 48), Image.Resampling.BOX))
    pixels = np.asarray(previews, dtype=np.float32) / 255
    changes = np.abs(np.diff(pixels, axis=0)).mean(axis=(1, 2, 3))
    return {
        "last_to_first": round(float(np.abs(pixels[-1] - pixels[0]).mean()), 6),
        "adjacent_p95": round(float(np.quantile(changes, 0.95)), 6),
    }


def character_registration(reference, target_height):
    ys, xs = np.nonzero(np.asarray(reference.getchannel("A")) >= 128)
    if not ys.size:
        raise ValueError("No foreground in source frame 0 for character_height.")
    ground = int(ys.max()) + 1
    height = ground - int(ys.min())
    foot_band = ys >= ground - max(2, round(height * 0.08))
    anchor = (float(np.median(xs[foot_band])) + 0.5, ground)
    return target_height / height, anchor, height


def pack_sheet(
    frames, fps, sprite_size, requested_columns, loop, reuse_reversed_frames=False, *,
    layout="auto", output_frames=None, pivot_mode="ground", registration=None, durations=None,
):
    bounds = foreground_bounds(frames)
    if bounds is None:
        raise ValueError("No foreground detected. Try a different background mode or input image.")

    left, top, right, bottom = bounds
    source_width, source_height = frames[0].size
    if registration:
        scale, (anchor_x, anchor_y), _ = registration
        left, top = min(left, math.floor(anchor_x)), min(top, anchor_y)
        right, bottom = max(right, math.ceil(anchor_x)), max(bottom, anchor_y)
    bounds = (max(0, left - 2), max(0, top - 2), min(source_width, right + 2), min(source_height, bottom + 2))
    left, top, right, bottom = bounds
    if not registration:
        scale = min(1, sprite_size / max(right - left, bottom - top))
    width = max(1, round((right - left) * scale))
    height = max(1, round((bottom - top) * scale))
    if max(width, height) > sprite_size:
        raise ValueError("The action exceeds sprite_size at the requested character_height. Increase sprite_size or reduce character_height.")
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
    if durations is None:
        ends = [round(index * duration_ms / len(frames)) for index in range(len(frames) + 1)]
        durations = [end - start for start, end in zip(ends, ends[1:])]
    else:
        duration_ms = sum(durations)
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
    registration_meta = {}
    if registration:
        pivot = {"x": (anchor_x - left) / (right - left), "y": (anchor_y - top) / (bottom - top)}
        registration_meta = {"registration": {
            "reference_source_frame": 0,
            "reference_height_px": registration[2],
            "character_height_px": round(registration[2] * scale),
            "source_anchor": {"x": anchor_x, "y": anchor_y},
            "anchor_px": {"x": round(pivot["x"] * width, 4), "y": round(pivot["y"] * height, 4)},
        }}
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
            "duration": durations[index],
        }

    if loop.get("closed") and len(records) > 1:
        loop = {**loop, "seam": measure_loop_seam(sheet, records)}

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
            **registration_meta,
        },
    }


def process_frames(
    frames, fps, sprite_size, columns, background, loop_mode, *,
    layout="auto", output_frames=None, pivot_mode="ground", character_height=None, one_shot=None,
):
    if one_shot is not None:
        indices, durations, timing = retime_action(frames, fps, output_frames, one_shot)
        source_indices = sorted(set(indices) | ({0} if character_height else set()))
        foregrounds = remove_background([frames[index] for index in source_indices], background)
        keyed = dict(zip(source_indices, foregrounds))
        registration = character_registration(keyed[0], character_height) if character_height else None
        png, atlas = pack_sheet(
            [keyed[index] for index in indices], fps, sprite_size, columns, {"method": "none", "closed": False},
            layout=layout, pivot_mode=pivot_mode, registration=registration, durations=durations,
        )
        atlas["meta"]["one_shot"] = timing
        return png, atlas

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
    registration = character_registration(foregrounds[0], character_height) if character_height else None
    return pack_sheet(
        repaired, fps, sprite_size, columns, loop, reuse_reversed_frames=reuse,
        layout=layout, output_frames=output_frames, pivot_mode=pivot_mode, registration=registration,
    )
