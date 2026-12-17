import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from performance.face import aperture, build_face, calibrated_jaw, deform_face, measured_controls
from performance.identity import apply_layer, project_photo, refine
from performance.speech import audio_track, sample_track


def fixture():
    joints = np.zeros((55, 3))
    joints[23:25, 0] = [.032, -.032]
    joints[22] = [0., -.04, -.05]
    xyz = np.array([[.032, .004, .012], [-.032, .004, .012],
                    [0., -.07, .033], [0., -.07, .020], [0., -.5, 0.]])
    return dict(joints=joints, xyz=xyz.astype("f4"), shs=np.full((5, 1, 3), .5, dtype="f4"),
                opacity=np.ones((5, 1)), point_ids=np.arange(5))


class PerformanceTests(unittest.TestCase):
    def test_blink_sides_and_neutral_recovery(self):
        rest = fixture()
        targets = build_face(rest)
        self.assertEqual(len(targets), 53)
        blink, _ = deform_face(rest, targets, dict(eyeBlinkLeft=1.))
        self.assertLess(blink[0, 1], rest["xyz"][0, 1])
        np.testing.assert_array_equal(blink[1:], rest["xyz"][1:])
        jaw, _ = deform_face(rest, targets, dict(jawOpen=.7))
        self.assertLess(jaw[2, 1], rest["xyz"][2, 1])
        np.testing.assert_array_equal(deform_face(rest, targets, {})[0], rest["xyz"])
        with self.assertRaises(ValueError):
            deform_face(rest, targets, dict(jawOpen=1.1))
        with self.assertRaises(ValueError):
            measured_controls({"jawOpen": float("nan")}, targets)

    def test_aperture_and_inverse_response(self):
        points = np.zeros((478, 2))
        points[263] = [6., 8.]
        points[14] = [-.8, .6]
        self.assertAlmostEqual(aperture(points), .1)
        sweep = [(0., .01), (.4, .12), (.6, .11), (1., .24)]
        self.assertAlmostEqual(calibrated_jaw(.18, sweep), .7)
        self.assertEqual(calibrated_jaw(.0, sweep), 0.)
        with self.assertRaises(ValueError):
            calibrated_jaw(.3, [(0., .1), (1., .1)])

    def test_occlusion_and_versioned_layers(self):
        rest = fixture()
        k = np.array([[100., 0., 100.], [0., 100., 100.], [0., 0., 1.]])
        rows = []
        for name in ("a", "b"):
            rows.append(project_photo(rest, rest["xyz"] + [0., 0., 1.],
                                      np.full((200, 200, 3), 145, dtype=np.uint8), k,
                                      np.eye(4), mask=np.ones((200, 200), bool), view_id=name))
        self.assertEqual(list(rows[0]["point_ids"]), [0, 1, 3])
        with self.assertRaises(ValueError):
            refine(rest, [rows[0], rows[0]], character_id="actor")
        layer = refine(rest, rows, character_id="actor", protect=np.array([True, False, False, False, False]))
        edited = apply_layer(rest, layer)
        self.assertEqual(edited["shs"][0, 0, 0], .5)
        self.assertGreater(edited["shs"][1, 0, 0], .5)
        np.testing.assert_array_equal(edited["xyz"], rest["xyz"])
        second = apply_layer(edited, layer)
        np.testing.assert_array_equal(edited["shs"], second["shs"])
        rest["xyz"][1, 0] += .001
        with self.assertRaises(ValueError):
            apply_layer(rest, layer)

    def test_audio_and_aligned_closure(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.wav"
            samples = np.zeros(16000, dtype="<i2")
            samples[4000:12000] = np.sin(np.arange(8000) * .1) * 20000
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(samples.tobytes())
            track = audio_track(path)
            self.assertEqual(sample_track(track, .1)["jawOpen"], 0.)
            self.assertGreater(sample_track(track, .5)["jawOpen"], .5)
            key = [{"time": .5, "face": {"jawOpen": 0.}}]
            self.assertEqual(sample_track(audio_track(path, visemes=key), .5)["jawOpen"], 0.)
            self.assertEqual(sample_track(track, 1.)["jawOpen"], 0.)


if __name__ == "__main__":
    unittest.main()
