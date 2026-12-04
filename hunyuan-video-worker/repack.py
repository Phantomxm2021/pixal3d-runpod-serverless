"""Rebuild a sprite sheet from a saved HunyuanVideo MP4 on the CPU."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image

from sprites import BACKGROUND_MODES, LOOP_MODES, SOURCE_FPS, process_frames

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--background", choices=BACKGROUND_MODES, required=True)
    parser.add_argument("--loop", choices=LOOP_MODES, default="auto")
    parser.add_argument("--fps", type=int, default=12, choices=range(6, 25), metavar="6–24")
    parser.add_argument("--sprite-size", type=int, default=192, choices=range(32, 513), metavar="32–512")
    parser.add_argument("--columns", type=int, choices=range(1, 33), metavar="1–32")
    args = parser.parse_args()

    try:
        frames = decode_video(args.video)
        png, atlas = process_frames(frames, args.fps, args.sprite_size, args.columns, args.background, args.loop)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "sprites.png").write_bytes(png)
        (args.output / "sprites.json").write_text(json.dumps(atlas, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")
    meta = atlas["meta"]
    print(f'{meta["frame_count"]} frames at {meta["fps"]} FPS, {meta["loop"]["method"]} playback')


if __name__ == "__main__":
    main()
