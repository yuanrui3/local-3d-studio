"""Portable playback. Only NumPy and a published character bundle are needed."""
import hashlib
import json
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import numpy as np

from .motion import forward

SCHEMA = "local-3d-studio/character-v1"
DTYPES = {"f32": "<f4", "u32": "<u4", "u8": "u1"}


def _numeric(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("Expected finite numeric rig data")
    return array


def transforms(joints, parents, pose):
    """Return rest-to-world skin matrices and the world-space joint positions."""
    if not isinstance(pose, Mapping):
        raise ValueError("Expected pose with rotation and translation")
    pose = {"rotation": _numeric(pose.get("rotation")), "translation": _numeric(pose.get("translation"))}
    world, rotation = forward(joints, parents, pose)
    shift = world - np.einsum("nij,nj->ni", rotation, joints)
    return np.concatenate((rotation, shift[:, :, None]), 2).astype("<f4"), world


def validate_face(face, controls=None):
    """Reject invalid recorded controls before interpolation or deformation."""
    if not isinstance(face, Mapping):
        raise ValueError("Expected named expression controls")
    for name, value in face.items():
        if (not isinstance(name, str) or (controls is not None and name not in controls)
                or isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1):
            raise ValueError(f"Unknown or out-of-range control: {name}")


def sample_clip(clip, seconds):
    """Interpolate dense, unwrapped local rotation vectors between samples."""
    if isinstance(seconds, bool) or not isinstance(seconds, Real) or not np.isfinite(seconds):
        raise ValueError("Nonfinite sample time")
    frames = clip["frames"]
    phase = (seconds % clip["duration"]) * clip["fps"]
    index = min(int(phase), len(frames)-2)
    weight = phase - index
    a, b = frames[index:index+2]
    pose = {key: np.asarray(a[key])*(1-weight) + np.asarray(b[key])*weight
            for key in ("rotation", "translation", "ball", "ballOpacity") if key in a and key in b}
    if "face" in a or "face" in b:
        left, right = a.get("face", {}), b.get("face", {})
        validate_face(left)
        validate_face(right)
        pose["face"] = {name: left.get(name, 0)*(1-weight) + right.get(name, 0)*weight
                        for name in sorted(left.keys() | right.keys())}
    return pose


class Character:
    """Load a character without importing a reconstruction network or body files."""

    @classmethod
    def open(cls, folder):
        root = Path(folder)
        meta = json.loads((root / "character.json").read_bytes())
        if meta["schema"] != SCHEMA:
            raise ValueError("Unsupported character schema")
        def read(name):
            data = (root / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != meta["sha256"][name]:
                raise ValueError(f"Character file fingerprint mismatch: {name}")
            return data
        data = read("character.bin")
        arrays = {}
        for key, desc in meta["arrays"].items():
            shape = desc["shape"]
            arrays[key] = np.frombuffer(data, dtype=DTYPES[desc["type"]],
                                        offset=desc["offset"], count=int(np.prod(shape))).reshape(shape)
        return cls(meta, arrays, json.loads(read("motion.json")))

    def __init__(self, meta, arrays, clips):
        self.meta, self.arrays, self.clips = meta, arrays, clips
        for clip in clips.values():
            for frame in clip["frames"]:
                if "face" in frame:
                    validate_face(frame["face"], meta["controls"])
        self.joints = _numeric(meta["joints"]).astype(float)
        self.parents = _numeric(meta["parents"])
        if (self.joints.shape != (55, 3) or self.parents.shape != (55,) or
                self.parents.dtype.kind not in "iu" or self.parents[0] != -1):
            raise ValueError("Expected a rooted SMPL-X skeleton")
        if any(not 0 <= p < i for i, p in enumerate(self.parents[1:], 1)):
            raise ValueError("Joint hierarchy is out of order")

    def sample(self, action="idle", seconds=0., face=None, *, pose=None, lod="full", matrices=None):
        """Use clip time, an external local pose, or 55 world skin matrices (3x4)."""
        if matrices is not None and pose is not None:
            raise ValueError("Supply pose or skin matrices, not both")
        if not isinstance(lod, str) or lod not in self.meta["levels"]:
            raise ValueError("Invalid level of detail")
        if matrices is None:
            if pose is None:
                pose = sample_clip(self.clips[action], seconds)
            matrices, joints = transforms(self.joints, self.parents, pose)
            if face is None and "face" in pose:
                face = pose["face"]
                validate_face(face, self.meta["controls"])
        else:
            matrices = _numeric(matrices).astype(np.float32, copy=False)
            if matrices.shape != (55, 3, 4) or not np.isfinite(matrices).all():
                raise ValueError("Expected 55 finite 3x4 rest-to-world transforms")
            joints = np.einsum("nij,nj->ni", matrices[:, :, :3], self.joints) + matrices[:, :, 3]
        arrays = self.arrays
        xyz, rgb = self._appearance(face)
        ids = arrays["order"][:self.meta["levels"][lod]]
        bones = arrays["bones"][ids]
        weights = arrays["weights"][ids]
        blended = np.zeros((len(ids), 3, 4), dtype=np.float32)
        for slot in range(bones.shape[1]):
            blended += matrices[bones[:, slot]] * weights[:, slot, None, None]
        linear = blended[:, :, :3]
        centers = np.einsum("nij,nj->ni", linear, xyz[ids]) + blended[:, :, 3]
        unique = arrays["covariance"][ids]
        covariance = unique[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
        covariance = linear @ covariance @ linear.transpose(0, 2, 1)
        return {"xyz": centers, "rgb": rgb[ids].clip(0, 1), "covariance": covariance,
                "opacity": arrays["opacity"][ids], "point_ids": ids, "joints": joints,
                "ball": None if pose is None else pose.get("ball"),
                "ballOpacity": 0 if pose is None else pose.get("ballOpacity", 0)}

    def _appearance(self, face):
        """Apply sparse edits in stable point order, prior to skinning."""
        arrays = self.arrays
        if face is None:
            face = {}
        validate_face(face, self.meta["controls"])
        xyz, rgb = arrays["xyz"].copy(), arrays["rgb"].copy()
        for name in sorted(face):
            if face[name]:
                ids = arrays[name + ".ids"]
                xyz[ids] += face[name] * arrays[name + ".xyz"]
                rgb[ids] += face[name] * arrays[name + ".rgb"]
        return xyz, rgb
