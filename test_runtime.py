"""Small portable-runtime regression fixture. No character data or network needed."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from examples.verify_runtime import scenarios, verify
from performance.runtime import Character, SCHEMA, sample_clip
from studio import sha256_file
from studio_character import remix, stage, write_buffers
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

    def with_expression(self):
        clip = Character.open(self.root).clips["wave"]
        clip["frames"][1]["face"] = {"jawOpen": .6, "eyeBlinkLeft": 1}
        motion = self.root / "take.json"
        motion.write_text(json.dumps({"take": clip}), encoding="utf8")
        out = self.root / "new"
        remix(self.root, out, motion, "Synthetic test")
        return Character.open(out)

    def test_embedded_expression_uses_body_clock(self):
        actor = self.with_expression()
        self.assertEqual(actor.meta["sha256"]["character.bin"], sha256_file(self.root / "character.bin"))
        self.assertEqual(sample_clip(actor.clips["take"], .5)["face"],
                         {"eyeBlinkLeft": .5, "jawOpen": .3})
        for t in (.5, 1.5, -.5, 2.5):
            expected = actor.sample("wave", t, face={"eyeBlinkLeft": .5, "jawOpen": .3})
            actual = actor.sample("take", t)
            for name in ("xyz", "rgb", "joints"):
                np.testing.assert_array_equal(actual[name], expected[name])
            neutral = actor.sample("take", t, face={})
            np.testing.assert_array_equal(neutral["rgb"], actor.sample("wave", t)["rgb"])
            self.assertFalse(np.array_equal(neutral["rgb"], actual["rgb"]))
        with self.assertRaisesRegex(ValueError, "Unknown initial action"):
            stage(self.root, self.root / "out.studio.html", action="other")
        stage(self.root / "new", self.root / "out.studio.html", action="take")
        self.assertIn('initialAction = "take"', (self.root / "out.studio.html").read_text(encoding="utf8"))

    def test_reject_malformed_recorded_expression_before_remix(self):
        clip = Character.open(self.root).clips["wave"]
        for bad in (None, [], {"jawOpen": True}, {"jawOpen": 1.2}, {"unknown": 0}):
            clip["frames"][1]["face"] = bad
            motion = self.root / "take.json"
            motion.write_text(json.dumps({"take": clip}), encoding="utf8")
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                remix(self.root, self.root / "bad", motion, "Synthetic test")
            self.assertFalse((self.root / "bad").exists())

    @unittest.skipUnless(shutil.which("node"), "Node required for cross-runtime check")
    def test_node_uses_same_recorded_face_and_override(self):
        actor = self.with_expression()
        script = """
const fs = require('node:fs'), assert = require('node:assert/strict');
const Studio = require('./performance/web/runtime.js');
const read = name => fs.readFileSync(process.argv[1] + '/' + name);
const clips = JSON.parse(read('motion.json'));
const make = () => new Studio(JSON.parse(read('character.json')),
                              Uint8Array.from(read('character.bin')).buffer, clips);
const actor = make();
const keys = ['take', -.5];
assert.deepEqual(actor.pose(...keys).face, {jawOpen:.3, eyeBlinkLeft:.5});
assert.deepEqual(actor.sample(...keys, {}).rgb, actor.sample('wave', -.5).rgb);
assert.notDeepEqual(actor.sample(...keys).rgb, actor.sample(...keys, {}).rgb);
console.log(JSON.stringify(Studio.point(actor.sample(...keys), 1)));
clips.take.frames[1].face = {jawOpen:true};
assert.throws(make);
"""
        result = subprocess.check_output(["node", "-e", script, str(self.root / "new")],
                                         cwd=Path(__file__).resolve().parent, text=True)
        frame = actor.sample("take", -.5)
        np.testing.assert_allclose(json.loads(result), frame["xyz"][frame["point_ids"] == 1][0], atol=1e-6)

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
