"""Exercise motion and interchange on a synthetic 55-joint skeleton."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from performance.gltf import write_glb
from performance.motion import (LIMIT_DEGREES, blend, forward, make_clips, retarget,
                                rotation_matrices, solve_contacts)


def skeleton():
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
               16, 17, 18, 19, 15, 15, 15]
    for wrist in (20, 21):
        for _ in range(5):
            parents.extend([wrist, len(parents), len(parents) + 1])
    xyz = np.zeros((55, 3))
    xyz[[3, 6, 9, 12, 15], 1] = [.12, .25, .34, .48, .62]
    for i, s in enumerate((1, -1)):
        xyz[1 + i] = [s*.07, -.075, 0]
        xyz[4 + i] = [s*.10, -.50, .01]
        xyz[7 + i] = [s*.10, -.93, 0]
        xyz[10 + i] = [s*.11, -.99, .13]
        xyz[13 + i] = [s*.05, .38, 0]
        xyz[16 + i] = [s*.18, .43, 0]
        xyz[18 + i] = [s*.48, .41, 0]
        xyz[20 + i] = [s*.73, .41, 0]
    return xyz, np.array(parents)


class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joints, cls.parents = skeleton()
        cls.clips = make_clips(cls.joints, cls.parents)

    def test_loops_limits_plants_and_ball(self):
        for name, clip in self.clips.items():
            frames = clip["frames"]
            self.assertAlmostEqual(clip["duration"], (len(frames)-1)/clip["fps"])
            for key in ("rotation", "translation"):
                np.testing.assert_allclose(frames[0][key], frames[-1][key], atol=1e-8)
            for frame in frames:
                xyz, world = forward(self.joints, self.parents, frame)
                for label, ankle in (("leftFoot", 7), ("rightFoot", 8)):
                    if label in frame["contacts"]:
                        np.testing.assert_allclose(xyz[ankle], frame["contacts"][label], atol=1e-6)
                        np.testing.assert_allclose(world[ankle], np.eye(3), atol=1e-6)
                for j, angle in LIMIT_DEGREES.items():
                    self.assertLessEqual(np.linalg.norm(frame["rotation"][j]), np.radians(angle))
            if name == "kick":
                strike = frames[clip["impactFrame"]]
                xyz, world = forward(self.joints, self.parents, strike)
                marker = xyz[8] + world[8] @ clip["toeOffset"]
                self.assertAlmostEqual(np.linalg.norm(marker - strike["ball"]), clip["ballRadius"])

    def test_external_targets_and_limits(self):
        frame = self.clips["idle"]["frames"][0]
        xyz, _ = forward(self.joints, self.parents, frame)
        goal = xyz[21] + [0., .08, .12]
        targets = {"rightHand": goal, **frame["contacts"]}
        solved, gaps = solve_contacts(self.joints, self.parents, frame, targets, stabilize=True)
        self.assertLess(max(gaps.values()), 1e-6)
        _, gaps = solve_contacts(self.joints, self.parents, solved, {"rightHand": [10, 10, 10]})
        self.assertGreater(gaps["rightHand"], 10)
        with self.assertRaises(ValueError):
            solve_contacts(self.joints, self.parents, frame, {"rightHand": [0, np.nan, 0]})

    def test_retarget_preserves_lengths_and_recovers_direction(self):
        tracks = {"pelvis": [0, .1, 0], "rightShoulder": [-.3, .4, 0],
                  "rightElbow": [-.4, .3, .25], "rightWrist": [-.45, .4, .40]}
        pose = retarget(self.joints, self.parents, tracks)
        xyz, _ = forward(self.joints, self.parents, pose)
        for start, end, shoulder, tip in ((17, 19, "rightShoulder", "rightElbow"),
                                          (19, 21, "rightElbow", "rightWrist")):
            vector = np.array(tracks[tip]) - tracks[shoulder]
            length = np.linalg.norm(self.joints[end] - self.joints[start])
            np.testing.assert_allclose(xyz[end] - xyz[start], length * vector/np.linalg.norm(vector))

    def test_crossfade_uses_shortest_arc(self):
        a, b = [{"rotation": np.zeros((55, 3)), "translation": [0., 0., 0.]} for _ in range(2)]
        a["rotation"][0, 1], b["rotation"][0, 1] = np.radians([179., -179.])
        middle = blend(a, b, .5)
        np.testing.assert_allclose(rotation_matrices(middle["rotation"][0]),
                                   np.diag([-1, 1, -1]), atol=1e-8)

    def test_glb_contains_bind_pose_and_all_animations(self):
        rest = {"joints": self.joints, "parents": self.parents, "rest_mesh_vertices": self.joints[:3],
                "mesh_faces": np.array([[0, 1, 2]]), "mesh_weights": np.eye(55)[:3]}
        with tempfile.TemporaryDirectory() as folder, patch(
            "performance.gltf._mesh_color", return_value=np.ones((3, 3))
        ):
            output = Path(folder) / "test.glb"
            write_glb(rest, self.clips, output, source_sha256="1"*64, attribution="Synthetic fixture")
            raw = output.read_bytes()
            magic, version, size, count, kind = struct.unpack("<4sIII4s", raw[:20])
            self.assertEqual((magic, version, size, kind), (b"glTF", 2, len(raw), b"JSON"))
            data = json.loads(raw[20:20+count])
            self.assertEqual([a["name"] for a in data["animations"]], list(self.clips))
            self.assertEqual(data["skins"][0]["joints"], list(range(55)))
            inverse = np.frombuffer(raw, dtype="<f4", offset=28+count, count=55*16).reshape(55, 4, 4)
            np.testing.assert_allclose(inverse[:, 3, :3], -self.joints, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
