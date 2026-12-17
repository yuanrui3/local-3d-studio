"""CPU controls for native replay identity, layer and pose validation."""
import io
import json
import unittest

import numpy as np

from studio_field import POSE_SHAPES
from studio import load_lock
from studio_canonical import mirror_control, sparse_lock
from studio_native import apply_appearance, read_pose


class NativeReplayTests(unittest.TestCase):
    def setUp(self):
        self.colors = {"shs": np.zeros((5, 1, 3), dtype=np.float32)}
        self.identity = "a" * 64
        self.pose = {name: np.zeros(shape).tolist() for name, shape in POSE_SHAPES.items()}

    def layer(self, **changes):
        record = {"character_id": self.identity, "point_ids": [3, 1],
                  "rgb": [[.1, .5, .8], [.6, .2, .4]], "delta_xyz": np.zeros((2, 3))}
        stream = io.BytesIO()
        np.savez(stream, **{**record, **changes})
        return stream.getvalue()

    def test_edit_is_bound_to_realization_and_sparse_point_id(self):
        apply_appearance(self.colors, self.identity, self.layer())
        np.testing.assert_allclose(self.colors["shs"][3, 0], [.1, .5, .8])
        np.testing.assert_allclose(self.colors["shs"][1, 0], [.6, .2, .4])
        self.assertFalse(self.colors["shs"][[0, 2, 4]].any())

    def test_invalid_layer_never_partly_updates_appearance(self):
        for change in (dict(character_id="b" * 64), dict(point_ids=[1, 1]),
                       dict(point_ids=[-1, 2]), dict(point_ids=[1, 5]),
                       dict(delta_xyz=np.ones((2, 3))), dict(rgb=np.full((2, 3), np.nan)),
                       dict(rgb=np.ones((2, 3)) * 1.1), dict(rgb=np.zeros((1, 3)))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                apply_appearance(self.colors, self.identity, self.layer(**change))
            self.assertFalse(self.colors["shs"].any())

    def test_pose_cannot_replace_identity(self):
        self.pose["betas"] = [[99.] * 10]
        self.pose["jaw_pose"][0][0][0] = .25
        pose = read_pose(json.dumps(self.pose))
        self.assertNotIn("betas", pose)
        self.assertEqual(pose["jaw_pose"][0, 0], .25)
        self.assertEqual(pose["body_pose"].shape, (1, 21, 3))

    def test_malformed_or_nonfinite_pose(self):
        for change in (dict(body_pose=[]), dict(trans=[[[0, 0, float("inf")]]]), dict(unknown=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_pose(json.dumps({**self.pose, **change}))

    def test_sparse_profiles_keep_the_research_lock_intact(self):
        lock = load_lock()
        for count in (1, 2, 3, 4):
            profile = sparse_lock(lock, count)
            self.assertEqual(profile["views"], count)
            self.assertNotEqual(profile["id"], lock["id"])
            self.assertEqual(profile["checkpoint"], lock["checkpoint"])
        for bad in (True, 0, 5, 8, 1.5):
            with self.assertRaises(ValueError):
                sparse_lock(lock, bad)
        self.assertEqual(lock, load_lock())

    def test_synthetic_mirror_is_explicit_and_bound_to_one_donor(self):
        lock = load_lock()
        profile = sparse_lock(lock, 1, True)
        self.assertEqual(profile["views"], 2)
        self.assertNotEqual(profile["id"], sparse_lock(lock, 2)["id"])
        with self.assertRaises(ValueError):
            sparse_lock(lock, 2, True)
        donor = np.zeros((840, 504, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            mirror_control(donor, {"sha256": self.identity})
        donor[13, 2] = (10, 20, 30)
        reflected, ref = mirror_control(donor, {"sha256": self.identity})
        np.testing.assert_array_equal(reflected[13, -3], donor[13, 2])
        self.assertEqual(ref["source_sha256"], self.identity)
        self.assertEqual(ref["operation"], "horizontal_flip")


if __name__ == "__main__":
    unittest.main()
