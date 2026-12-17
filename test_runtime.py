"""Small portable-runtime regression fixture. No character data or network needed."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from examples.verify_runtime import scenarios, verify
from performance.runtime import Character, SCHEMA
from studio import sha256_file
from studio_character import write_buffers
from test_motion import skeleton


def fixture(root, count=4):
    joints, parents = skeleton()
    rest = {"rotation": np.zeros((55, 3)).tolist(), "translation": [0, 0, 0]}
    turn = {"rotation": [[0, .5, 0]] + rest["rotation"][1:], "translation": [.002, .004, 0]}
    clips = {name: {"fps": 1, "duration": 2, "frames": [rest, turn, rest]}
             for name in ("idle", "wave", "kick", "explain")}
    (root / "motion.json").write_text(json.dumps(clips), encoding="utf8")
    weights = np.arange(count, 0, -1, dtype=float)
    arrays = {"xyz": np.array([[.10, .05, .02], [.03, .11, -.12], [.2, .06, .1], [0., 0., 0.]]),
              "rgb": np.ones((4, 3)) * .75, "opacity": np.array([.001, .5, .9, 1.]),
              "covariance": np.tile([.001, .0001, 0., .001, .0002, .0008], (4, 1)),
              "bones": np.tile(np.arange(count, dtype="u1"), (4, 1)),
              "weights": np.tile(weights / weights.sum(), (4, 1)), "order": np.array([3, 1, 2, 0], "<u4")}
    channels = ["jawOpen", "mouthSmileLeft", "mouthSmileRight", "mouthInterior", "eyeBlinkLeft",
                "eyeBlinkRight", "browInnerUp", "cheekPuff", "faceTension", "eyeLookOutRight", "eyeLookInLeft"]
    for name in channels:
        arrays[name + ".ids"] = np.array([1], "<u4")
        arrays[name + ".xyz"] = np.array([[.004, -.001, 0.]])
        arrays[name + ".rgb"] = np.array([[.3, .01, -.02]])
    inventory = write_buffers(root / "character.bin", arrays)
    meta = {"schema": SCHEMA, "character_id": "fixture", "arrays": inventory, "controls": channels,
            "points": 4, "skin": {"influences": count},
            "parents": parents.tolist(), "joints": joints.tolist(), "levels": {"full": 4, "balanced": 2, "preview": 1},
            "sha256": {name: sha256_file(root / name) for name in ("motion.json", "character.bin")}}
    (root / "character.json").write_text(json.dumps(meta), encoding="utf8")


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        fixture(self.root)

    def test_invalid_controls(self):
        actor = Character.open(self.root)
        _, invalid = scenarios(actor)
        for key, arguments in invalid.items():
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError)):
                actor.sample(**arguments)

    def test_matrices_bypass_clips_and_preserve_identity(self):
        actor = Character.open(self.root)
        actor.clips.clear()
        matrices = np.tile(np.eye(3, 4), (55, 1, 1))
        matrices[:, 0, 3] = .25
        frame = actor.sample(matrices=matrices, face={"jawOpen": 1})
        self.assertIsNone(frame["ball"])
        self.assertEqual(frame["ballOpacity"], 0)
        np.testing.assert_allclose(frame["xyz"][1], [.284, .109, -.12], atol=1e-6)
        np.testing.assert_allclose(frame["rgb"][1], [1, .76, .73])
        np.testing.assert_allclose(actor.arrays["rgb"][1], [.75, .75, .75])

    @unittest.skipUnless(shutil.which("node"), "Node.js required for cross-runtime checks")
    def test_node_parity(self):
        for count in (4, 8, 12, 16):
            with self.subTest(influences=count):
                bundle = self.root / str(count)
                bundle.mkdir()
                fixture(bundle, count)
                report = verify(bundle, None, bundle)
                self.assertTrue(report["passed"], report)


if __name__ == "__main__":
    unittest.main()
