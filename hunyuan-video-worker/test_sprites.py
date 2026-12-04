import io
import math
import unittest

from PIL import Image, ImageDraw

from sprites import pack_sheet, parse_one_shot, process_frames, remove_background, repair_loop, retime_action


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

    def test_loop_seam_measures_exported_playback_order(self):
        shades = [0, 64, 128, 192, 128, 64]
        frames = [Image.new("RGBA", (48, 48), (shade, shade, shade, 255)) for shade in shades]
        loop = {"method": "cycle", "closed": True}
        _, atlas = pack_sheet(frames, 12, 48, None, loop, output_frames=3)
        seam = atlas["meta"]["loop"]["seam"]
        expected_seam = 128 / 255 * 3 / 4
        self.assertAlmostEqual(seam["last_to_first"], expected_seam, places=6)
        self.assertAlmostEqual(seam["adjacent_p95"], expected_seam * 0.95, places=6)
        self.assertNotIn("seam", loop)

    def test_green_despill_removes_edge_cast_and_preserves_interior(self):
        frame = Image.new("RGB", (12, 12), (0, 255, 0))
        ImageDraw.Draw(frame).rectangle((3, 3, 8, 8), fill=(110, 125, 105))
        result = remove_background([frame], "green")[0]
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 0, 0))
        self.assertEqual(result.getpixel((3, 5)), (110, 110, 105, 255))
        self.assertEqual(result.getpixel((5, 5)), (110, 125, 105, 255))

    def test_registered_reference_keeps_its_height_when_an_action_expands_the_crop(self):
        base = character_pose(0)
        attack = base.copy()
        ImageDraw.Draw(attack).line((40, 40, 78, 12), fill="#4388a9", width=3)
        reference = [base] * 5
        expanded = [base, base, attack, attack, attack]
        variants = []
        for frames in (reference, expanded):
            png, atlas = process_frames(frames, 24, 80, None, "none", "none", character_height=48)
            image = Image.open(io.BytesIO(png))
            record = atlas["frames"]["frame_000"]
            rect = record["frame"]
            frame = image.crop((rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"]))
            top, bottom = frame.getchannel("A").point(lambda x: 255 if x >= 128 else 0).getbbox()[1::2]
            self.assertAlmostEqual(bottom - top, 48, delta=1)
            variants.append(atlas["meta"]["registration"])
        self.assertEqual(variants[0]["source_anchor"], variants[1]["source_anchor"])

    def test_one_shot_keeps_the_phase_starts_and_the_final_source_pose(self):
        frames = [character_pose(index * math.tau / 12) for index in range(12)]
        shot = parse_one_shot({
            "startup_ms": 200, "active_ms": 150, "recovery_ms": 350, "source_frames": [1, 3, 8, 11],
        }, len(frames), 8)
        indices, durations, timing = retime_action(frames, 12, 8, shot)
        self.assertEqual([indices[0], indices[2], indices[4], indices[-1]], [1, 3, 8, 11])
        self.assertEqual(sum(durations[:2]), 200)
        self.assertEqual(sum(durations[:4]), 350)
        self.assertEqual(sum(durations), 700)
        _, atlas = process_frames(frames, 12, 80, None, "none", "none", output_frames=8, one_shot=shot)
        self.assertEqual(atlas["meta"]["one_shot"], timing)
        self.assertFalse(atlas["meta"]["loop"]["closed"])
        self.assertEqual([frame["duration"] for frame in atlas["frames"].values()], durations)

    def test_one_shot_rejects_unordered_source_frames(self):
        with self.assertRaisesRegex(ValueError, "four increasing"):
            parse_one_shot({"startup_ms": 30, "active_ms": 30, "recovery_ms": 30, "source_frames": [0, 5, 3, 8]}, 12, 8)


if __name__ == "__main__":
    unittest.main()
