import io
import math
import unittest

from PIL import Image, ImageDraw

from sprites import pack_sheet, process_frames, remove_background, repair_loop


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

    def test_horizontal_atlas_resamples_period_and_keeps_timing(self):
        frames = [character_pose(index * math.tau / 10) for index in range(10)]
        loop = {"method": "cycle", "closed": True, "source_start_index": 3, "source_end_index_exclusive": 13}
        _, atlas = pack_sheet(frames, 12, 80, None, loop, layout="horizontal", output_frames=8, pivot_mode="center")
        meta = atlas["meta"]
        self.assertEqual((meta["columns"], meta["rows"], meta["frame_count"]), (8, 1, 8))
        self.assertEqual((meta["duration_ms"], meta["fps"], meta["loop"]["cycle_source_fps"]), (833, 9.6, 12))
        self.assertEqual(meta["size"]["w"], 8 * meta["cell_size"]["w"])
        records = list(atlas["frames"].values())
        self.assertEqual(sum(row["duration"] for row in records), 833)
        self.assertEqual(len({row["frame"]["x"] for row in records}), 8)
        self.assertTrue(all(row["pivot"] == {"x": 0.5, "y": 0.5} for row in records))

    def test_horizontal_does_not_wrap_or_deduplicate(self):
        frame = Image.new("RGBA", (512, 512), "white")
        with self.assertRaisesRegex(ValueError, "Horizontal atlas exceeds"):
            pack_sheet([frame] * 8, 12, 512, None, {"method": "none"}, True, layout="horizontal")

    def test_green_despill_removes_edge_cast_and_preserves_interior(self):
        frame = Image.new("RGB", (12, 12), (0, 255, 0))
        ImageDraw.Draw(frame).rectangle((3, 3, 8, 8), fill=(110, 125, 105))
        result = remove_background([frame], "green")[0]
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 0, 0))
        self.assertEqual(result.getpixel((3, 5)), (110, 110, 105, 255))
        self.assertEqual(result.getpixel((5, 5)), (110, 125, 105, 255))


if __name__ == "__main__":
    unittest.main()
