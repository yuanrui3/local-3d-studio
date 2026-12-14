import copy
import unittest

import numpy as np

from examples.prepare_camera_packet import prepare
from studio_cameras import place, sensor_map


class CalibratedCameraTests(unittest.TestCase):
    def setUp(self):
        xyz = np.zeros((22, 3))
        xyz[:, 2] = 3.
        for left, right, height, width in ((16, 17, -.65, .25), (18, 19, -.37, .34), (20, 21, -.11, .42),
                                           (1, 2, 0, .17), (4, 5, .39, .19), (7, 8, .82, .21)):
            xyz[[left, right], :2] = [[-width, height], [width, height]]
        self.rig = {"donors": ["a", "b", "c", "d"], "held": ["side"], "cameras": {}, "detections": {}}
        k = np.array([[145, 0, 80], [0, 150, 100], [0, 0, 1]])
        for name, offset in zip(["a", "b", "c", "d", "side"], [0, .7, -.9, 1.3, -1.2]):
            t = np.array([offset, 0, 0])
            self.rig["cameras"][name] = {"K": k.tolist(), "R": np.eye(3).tolist(), "t": t.tolist(),
                                         "D": [0.] * 5, "sensor_wh": [160, 200]}
            if name in self.rig["donors"]:
                q = (xyz[[16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]] + t) @ k.T
                keypoints = np.ones((17, 3))
                keypoints[5:, :2] = q[:, :2] / q[:, 2:]
                self.rig["detections"][name] = {"K": k.tolist(), "keypoints": keypoints.tolist()}
        self.packet = prepare(self.rig, xyz)

    def test_triangulated_placement(self):
        fit = place(self.packet, "four")
        np.testing.assert_allclose(fit["capture_center"], [0, 0, 3], atol=1e-10)
        np.testing.assert_allclose(fit["unit_scale"], 1, atol=1e-10)
        expected = np.eye(4)
        expected[0, 3] = -1.2
        np.testing.assert_allclose(fit["w2c_local"]["side"], expected, atol=1e-10)
        self.assertEqual(fit["center_source"], "four_donor_pelvis_rays")

    def test_one_view_requires_external_depth(self):
        with self.assertRaisesRegex(ValueError, "capture_center"):
            place(self.packet, "one")
        self.packet["capture_center"] = [0, 0, 3]
        self.assertEqual(place(self.packet, "one")["donors_used"], ["a"])

    def test_held_leak_rejected(self):
        self.packet["observations"]["side"] = copy.deepcopy(self.packet["observations"]["a"])
        with self.assertRaisesRegex(ValueError, "donors only"):
            place(self.packet, "four")

    def test_identity_lens_retains_native_pixel_centers(self):
        k, mapping, wh, valid = sensor_map(self.rig["cameras"]["side"])
        # OpenCV can put a corner infinitesimally below zero, enlarging the guard band by a pixel.
        offset = k[:2, 2] - [80.5, 100.5]
        np.testing.assert_allclose(mapping[40, 33] - offset, [33, 40])
        np.testing.assert_allclose(mapping[-1, -1] - offset, [159, 199])
        self.assertTrue(wh[0] >= 164 and wh[1] >= 204)
        self.assertEqual(valid, 1.)


if __name__ == "__main__":
    unittest.main()
