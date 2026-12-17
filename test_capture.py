"""Offline observations and runtime delivery checks. No trained models required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from studio_capture import select, separation
from studio_character import captured_inputs


def view(name, angle, warning=False):
    return {"pixel_sha256": name, "bearing": angle, "confidence": .9,
            "sharpness": 30, "occlusion_warning": warning}


class CaptureChecks(unittest.TestCase):
    def test_inverse_wrap(self):
        self.assertEqual(separation(179, -179), 2)
        self.assertEqual(separation(80, -100), 180)

    def test_burst_does_not_count_as_four_views(self):
        pool = [view(str(i), a) for i, a in enumerate([-38, -39, -40, -41])]
        chosen, missing = select(pool)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(len(missing), 3)
        self.assertEqual(len(select(pool, min_angle=0)[0]), 4)

    def test_quality_duplicates_and_distributed_views(self):
        pool = [{"rejected": "two people"}, view("a", 0, True), view("b", -1),
                view("c", 92), view("d", -91), view("e", 178), view("c", 40)]
        chosen, missing = select(pool)
        self.assertEqual([x["pixel_sha256"] for x in chosen], ["b", "e", "d", "c"])
        self.assertEqual(missing, [])
        self.assertEqual(len(select([pool[0]])[1]), 4)

    def test_receipt_rejects_other_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            im = Image.new("RGB", (504, 840), "white")
            im.save(folder / "view-0.png")
            row = view(hashlib.sha256(im.tobytes()).hexdigest(), 12)
            row.update(selected_file="view-0.png", source_sha256="a"*64, source_index=2, frame=43)
            receipt = dict(schema="local-3d-studio/observations-v1", candidates=[row],
                           ordered_inputs=["view-0.png"], missing_sectors=["rear"],
                           assumed_crop_fov_degrees=60, synthetic_views=0)
            (folder / "capture.json").write_text(json.dumps(receipt))
            self.assertEqual(captured_inputs(folder)[1]["observations"][0]["frame"], 43)
            im.putpixel((0, 0), (30, 55, 64))
            im.save(folder / "view-0.png")
            with self.assertRaises(ValueError):
                captured_inputs(folder)


if __name__ == "__main__":
    unittest.main()
