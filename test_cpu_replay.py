"""Numerical controls for the optional CPU deformer and pinhole rasterizer."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from performance.runtime import Character, sample_clip
from test_runtime import fixture

if importlib.util.find_spec("numba"):
    from performance.cpu import render, sample


@unittest.skipUnless(importlib.util.find_spec("numba"), "Install requirements-replay.txt")
class CPUReplayTest(unittest.TestCase):
    def test_render_matches_analytical_projection(self):
        # Exercise off-axis perspective, scale, skew, tilted covariance,
        # overlapping splats and near/behind-camera clipping.
        frame = dict(xyz=np.array([[.03,.01,.13], [0,0,0], [0,0,-4]], np.float32),
                     rgb=np.eye(3, dtype=np.float32),
                     opacity=np.array([.95,.6,1], np.float32),
                     covariance=np.tile(np.array([[.008,.004,.001],
                                                   [.004,.003,.001],
                                                   [.001,.001,.002]], np.float32), (3,1,1)))
        K = np.array([[101,7,23],[0,91,19],[0,0,1.]])
        B = np.array([[1.6,0,-1.2],[0,2,0],[1.2,0,1.6]])
        b = np.array([.1,-.1,3.])
        actual, a = render(frame, K, B, b, 51, 43)
        uv = np.indices((43,51))[::-1].transpose(1,2,0)
        expected = np.zeros((43,51,3))
        trans = np.ones((43,51))
        for i in (1,0):
            p = K @ (B @ frame["xyz"][i] + b)
            c = p[:2]/p[2]
            J = (np.eye(3)[:2]-np.outer(c,[0,0,1])) @ K @ B / p[2]
            A = J @ frame["covariance"][i] @ J.T + .3*np.eye(2)
            s = np.einsum("...i,ij,...j->...",uv-c,np.linalg.inv(A),uv-c)
            alpha = frame["opacity"][i]*np.exp(-.5*s)
            alpha[alpha<1./255] = 0
            expected[...,i] = alpha*trans
            trans *= (1-alpha)
        err = max(float(np.max(abs(expected-actual))), float(np.max(abs(1-trans-a))))
        self.assertLess(err, 2e-6)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(a.dtype, np.float32)

    def test_full_lod_includes_face_and_matches_numpy(self):
        for count in (4, 16):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as folder:
                fixture(Path(folder), count)
                actor = Character.open(folder)
                pose = sample_clip(actor.clips["wave"], .65)
                pose["face"] = {"jawOpen": .35, "eyeBlinkLeft": .7}
                for override in (None, {}, {"mouthSmileLeft": .4}):
                    reference = actor.sample(pose=pose, face=override)
                    actual = sample(actor, pose, face=override)
                    for name in ("xyz", "rgb", "opacity", "joints", "point_ids", "covariance"):
                        np.testing.assert_allclose(actual[name], reference[name], atol=2e-7, rtol=1e-6)

    def test_invalid_camera_and_nonfinite_data(self):
        with tempfile.TemporaryDirectory() as folder:
            fixture(Path(folder))
            frame = Character.open(folder).sample()
            with self.assertRaises(ValueError):
                render(frame, np.zeros((3, 3)), np.eye(3), np.zeros(3), 4, 4)
            frame["xyz"][0, 0] = np.nan
            with self.assertRaises(ValueError):
                render(frame, np.eye(3), np.eye(3), np.zeros(3), 4, 4)

    def test_replay_uses_exposures_and_rejects_wrong_manifest(self):
        from examples.replay_take import replay
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root, 16)
            camera = root / "camera.json"
            spec = dict(matrices=[[[40, 0, 16], [0, 40, 12], [0, 0, 1]],
                                  np.eye(3).tolist(), [0, 0, 1]], width=32, height=24)
            camera.write_text(json.dumps(spec), encoding="utf8")
            report = replay(root, "wave", camera, root / "output")
            self.assertEqual(report["frames"], [1, 2])
            self.assertNotEqual(report["files"]["000001.png"], report["files"]["000002.png"])
            with self.assertRaises(ValueError):
                replay(root, "wave", camera, root / "bad", [3])
            spec["character"] = "different"
            camera.write_text(json.dumps(spec), encoding="utf8")
            with self.assertRaises(ValueError):
                replay(root, "wave", camera, root / "bad")
            self.assertFalse((root / "bad").exists())
