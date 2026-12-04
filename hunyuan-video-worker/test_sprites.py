import io
import math
import unittest

from PIL import Image, ImageDraw

from sprites import process_frames, repair_loop


def character_pose(phase):
    frame = Image.new("RGBA", (80, 80))
    draw = ImageDraw.Draw(frame)
    stride = round(13 * math.sin(phase))
    draw.line((37, 46, 37 + stride, 70), fill="#d65832", width=6)
    draw.line((42, 45, 42 - stride, 70), fill="#297ac2", width=6)
    draw.rectangle((30, 25, 49, 47), fill="#a3aaca")
    draw.ellipse((30, 10, 49, 29), fill="#d6b180")
    return frame


class LoopTests(unittest.TestCase):
    def test_picks_an_interior_stride_without_blending_frames(self):
        lead_in = [Image.new("RGBA", (80, 80)) for _ in range(3)]
        walk = [character_pose(index * math.tau / 12) for index in range(27)]
        frames = lead_in + walk
        chosen, details = repair_loop(frames, "cycle")
        start = details["source_start_index"]
        end = details["source_end_index_exclusive"]
        self.assertGreaterEqual(start, len(lead_in))
        self.assertEqual(end - start, 12)
        self.assertEqual(chosen, frames[start:end])
        self.assertEqual(frames[start].tobytes(), frames[end].tobytes())

    def test_auto_preserves_an_effect_that_appears_and_dissipates(self):
        frames = []
        for index in range(25):
            frame = Image.new("RGBA", (80, 80))
            strength = max(0, round(220 * math.sin(index * math.pi / 24)))
            if strength:
                ImageDraw.Draw(frame).ellipse((15, 15, 55, 55), fill=(255, 120, 0, strength))
            frames.append(frame)
        chosen, details = repair_loop(frames, "auto")
        self.assertEqual(chosen, frames)
        self.assertEqual(details, {"method": "none", "closed": False, "reason": "one_shot"})

    def test_idle_reuses_cells_without_reversing_space_in_the_atlas(self):
        frames = [character_pose(index * math.pi / 100) for index in range(25)]
        png, atlas = process_frames(frames, 12, 80, None, "none", "idle")
        meta = atlas["meta"]
        self.assertEqual(meta["loop"]["method"], "pingpong")
        self.assertEqual(meta["frame_count"], 22)
        self.assertEqual(meta["unique_frame_count"], 12)
        self.assertEqual(atlas["frames"]["frame_001"]["frame"], atlas["frames"]["frame_021"]["frame"])
        self.assertEqual(Image.open(io.BytesIO(png)).mode, "RGBA")


if __name__ == "__main__":
    unittest.main()
