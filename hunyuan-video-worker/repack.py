"""Rebuild a sprite sheet from a saved HunyuanVideo MP4 on the CPU."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image

from sprites import (
    BACKGROUND_MODES, LAYOUTS, LOOP_MODES, PIVOTS, SOURCE_FPS,
    character_registration, pack_sheet, parse_one_shot, process_frames, remove_background, sample_frames,
)

MAX_FRAMES = 121


def decode_video(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Pass a local MP4 file.")
    streams = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "json", str(path)], timeout=15,
    ))["streams"]
    if not streams:
        raise ValueError("No video stream found.")
    width, height = streams[0]["width"], streams[0]["height"]
    if min(width, height) < 1:
        raise ValueError("Invalid video dimensions.")
    scale = min(1, 960 / max(width, height))
    width = max(1, round(width * scale))
    height = max(1, round(height * scale))
    frame_bytes = width * height * 3
    pixels = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-noautorotate", "-i", str(path), "-map", "0:v:0",
         "-vf", f"fps={SOURCE_FPS},scale={width}:{height}", "-frames:v", str(MAX_FRAMES + 1),
         "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], timeout=60,
    )
    count, remainder = divmod(len(pixels), frame_bytes)
    if remainder or not 1 <= count <= MAX_FRAMES:
        raise ValueError("Expected a short clip of up to 121 frames at 24 FPS.")
    return [Image.frombytes("RGB", (width, height), pixels[i:i + frame_bytes])
            for i in range(0, len(pixels), frame_bytes)]


def recorded_cycle(frames, atlas):
    try:
        meta = atlas["meta"]
        loop = meta["loop"]
        fps = loop.get("cycle_source_fps", meta["fps"])
        start = loop["source_start_index"]
        end = loop["source_end_index_exclusive"]
        if loop["method"] != "cycle" or any(type(value) is not int for value in (fps, start, end)):
            raise ValueError
        if not 6 <= fps <= SOURCE_FPS or not 0 <= start < end:
            raise ValueError
        first_frame = round(start * SOURCE_FPS / fps)
        end_frame = round(end * SOURCE_FPS / fps)
        if end_frame >= len(frames):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The atlas must record a detected cycle from this source video.") from exc
    return frames[first_frame:end_frame + 1], {**loop, "cycle_source_fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--background", choices=BACKGROUND_MODES, required=True)
    loop_arg = parser.add_mutually_exclusive_group()
    loop_arg.add_argument("--loop", choices=LOOP_MODES, default="auto")
    loop_arg.add_argument("--cycle-from-atlas", type=Path, help="reuse a detected cycle from the matching source atlas")
    loop_arg.add_argument("--one-shot", type=Path, help="JSON file with one_shot timing and optional source frame indices")
    parser.add_argument("--fps", type=int, default=12, choices=range(6, 25), metavar="6–24")
    parser.add_argument("--sprite-size", type=int, default=192, choices=range(32, 513), metavar="32–512")
    layout_arg = parser.add_mutually_exclusive_group()
    layout_arg.add_argument("--columns", type=int, choices=range(1, 33), metavar="1–32")
    layout_arg.add_argument("--layout", choices=LAYOUTS, default="auto")
    parser.add_argument("--output-frames", type=int, choices=range(1, 65), metavar="1–64")
    parser.add_argument("--pivot-mode", choices=PIVOTS, default="ground")
    parser.add_argument("--character-height", type=int, metavar="PIXELS")
    args = parser.parse_args()
    atlas_options = {"layout": args.layout, "output_frames": args.output_frames, "pivot_mode": args.pivot_mode}

    try:
        if args.character_height is not None and (
            not 16 <= args.character_height <= args.sprite_size or args.pivot_mode != "ground"
        ):
            raise ValueError("--character-height needs a ground pivot and must be from 16 to --sprite-size pixels.")
        frames = decode_video(args.video)
        if args.cycle_from_atlas:
            original = json.loads(args.cycle_from_atlas.read_text(encoding="utf-8"))
            cycle, loop = recorded_cycle(frames, original)
            sprites = remove_background(sample_frames(cycle, args.fps), args.background)
            registration = None
            if args.character_height:
                reference, = remove_background(frames[:1], args.background)
                registration = character_registration(reference, args.character_height)
            png, atlas = pack_sheet(
                sprites, args.fps, args.sprite_size, args.columns, loop, registration=registration, **atlas_options,
            )
        else:
            one_shot = None
            if args.one_shot:
                one_shot = parse_one_shot(json.loads(args.one_shot.read_text(encoding="utf-8")), len(frames), args.output_frames)
            png, atlas = process_frames(
                frames, args.fps, args.sprite_size, args.columns, args.background, args.loop,
                character_height=args.character_height, one_shot=one_shot, **atlas_options,
            )
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "sprites.png").write_bytes(png)
        (args.output / "sprites.json").write_text(json.dumps(atlas, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")
    meta = atlas["meta"]
    print(f'{meta["frame_count"]} frames at {meta["fps"]} FPS, {meta["loop"]["method"]} playback')


if __name__ == "__main__":
    main()
