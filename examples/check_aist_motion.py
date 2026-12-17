"""Retarget an AIST++ sequence from cameras 1–8. Score camera 9 only after fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from performance.motion import JOINT_NAMES, forward, retarget


# COCO indices 5..16 in the 55-joint target order.
BODY = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])


def calibration(record):
    k, distortion, axis, translation = [
        np.array(record[field], dtype=float)
        for field in ("matrix", "distortions", "rotation", "translation")]
    rotation = cv2.Rodrigues(axis)[0]
    return k, distortion, axis, translation, rotation, -rotation.T @ translation


def triangulate(detections, cameras):
    rays, confidence = [], []
    for observation, (k, d, _, _, rotation, _) in zip(detections, cameras):
        flat = observation.reshape(-1, 3)
        xy = np.where(np.isfinite(flat[:, :2]), flat[:, :2], 0)
        rect = cv2.undistortPoints(xy[:, None, :], k, d).reshape(-1, 2)
        ray = np.c_[rect, np.ones(len(rect))] @ rotation
        rays.append(ray / np.linalg.norm(ray, axis=1, keepdims=True))
        valid = np.isfinite(flat).all(axis=1) & (flat[:, 2] >= .30)
        confidence.append(np.where(valid, flat[:, 2]**2, 0.))
    rays, confidence = np.array(rays), np.array(confidence)
    centers = np.array([cam[5] for cam in cameras])
    projector = np.eye(3) - rays[..., :, None] * rays[..., None, :]
    weight = confidence
    for _ in range(3):
        system = np.einsum("cn,cnij->nij", weight, projector)
        rhs = np.einsum("cn,cnij,cj->ni", weight, projector, centers)
        valid = (np.count_nonzero(weight, axis=0) >= 2) & (np.linalg.cond(system) < 1e8)
        positions = np.zeros_like(rhs)
        positions[valid] = np.linalg.solve(system[valid], rhs[valid, :, None])[..., 0]
        estimate = positions[None] - centers[:, None]
        estimate /= np.maximum(np.linalg.norm(estimate, axis=-1, keepdims=True), 1e-10)
        residual = np.linalg.norm(estimate - rays, axis=-1)
        weight = confidence * np.minimum(1, .015 / np.maximum(residual, 1e-10))
    positions[~valid] = np.nan
    return positions.reshape(detections.shape[1:3] + (3,))


def transfer(rest, observations):
    joints, parents = rest["joints"], rest["parents"]
    # Fix one size ratio from median donor leg lengths throughout the window.
    ratios = []
    for a, b in ((6, 8), (7, 9), (8, 10), (9, 11)):
        rig_length = np.linalg.norm(observations[:, a] - observations[:, b], axis=1)
        ratios.extend(rig_length / np.linalg.norm(joints[BODY[a]] - joints[BODY[b]]))
    scale = np.nanmedian(ratios)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("No reliable donor leg lengths")
    root = (observations[:, 6] + observations[:, 7]) / 2
    body = (observations - root[:, None]) / scale
    posed = np.full_like(body, np.nan)
    previous = None
    frames = []
    for i, sample in enumerate(body):
        if not np.isfinite(sample[[0, 1, 6, 7]]).all():
            frames.append(None)
            continue
        measured = {JOINT_NAMES[k]: p for k, p in zip(BODY, sample) if np.isfinite(p).all()}
        shoulders = (sample[0] + sample[1])/2
        measured.update(pelvis=np.zeros(3), spine1=.26*shoulders, spine2=.51*shoulders,
                        chest=.77*shoulders, leftCollar=.9*shoulders + .25*(sample[0]-shoulders),
                        rightCollar=.9*shoulders + .25*(sample[1]-shoulders))
        previous = retarget(joints, parents, measured, previous)
        points = forward(joints, parents, previous)[0]
        # COCO's hip midpoint and the SMPL-X pelvis joint have different origins.
        # Align the two corresponding hip midpoints in each body coordinate system.
        midpoint = (points[1] + points[2])/2
        posed[i] = points[BODY] - midpoint
        displacement = (root[i] - root[0])/scale
        target = (joints[1] + joints[2])/2 + displacement
        frames.append({**previous, "translation": (np.asarray(previous["translation"]) + target - midpoint).tolist()})
    return posed, root, scale, frames


def score(prediction, held, camera):
    k, distortion, axis, translation, rotation, _ = camera
    flat = prediction.reshape(-1, 3)
    target = held.reshape(-1, 3)
    eligible = (np.isfinite(target).all(axis=1) & (target[:, 2] >= .5) &
                (target[:, 0] >= 0) & (target[:, 0] < 1920) &
                (target[:, 1] >= 0) & (target[:, 1] < 1080))
    pixels = cv2.projectPoints(flat, axis, translation, k, distortion)[0].reshape(-1, 2)
    valid = np.isfinite(pixels).all(axis=1) & (flat @ rotation[2] + translation[2] > 0)
    error = np.where(valid, np.linalg.norm(pixels - target[:, :2], axis=1), np.inf)
    if not eligible.any():
        raise ValueError("No eligible held detections")
    return {"eligible": int(eligible.sum()), "missed": int((eligible & ~valid).sum()),
            "capped_mean_px": float(np.minimum(150., error[eligible]).mean())}


def evaluate(rest, observations, rig, motion_file=None):
    ordered = sorted(rig, key=lambda camera: camera["name"])
    if ([camera["name"] for camera in ordered] != [f"c{i:02d}" for i in range(1, 10)]
            or any(camera["size"] != [1920, 1080] for camera in ordered)):
        raise ValueError("Expected the nine calibrated AIST++ cameras")
    if observations.ndim != 4 or observations.shape[0] != 9 or observations.shape[2:] != (17, 3):
        raise ValueError("Expected an array with shape [9, frame count, 17, 3]")
    start = len(observations[0]) // 10
    window = observations[:, start:start+120, 5:17].astype(float)
    if window.shape[1] != 120:
        raise ValueError("Need 120 consecutive frames starting at 10% of the recording")
    donor = triangulate(window[:8], [calibration(c) for c in ordered[:8]])
    posed, pelvis, scale, frames = transfer(rest, donor)
    initial = np.flatnonzero(np.isfinite(posed).all(axis=(1, 2)))
    if not len(initial):
        raise ValueError("No usable donor pose")
    controls = {"triangulated": donor, "retargeted": posed*scale + pelvis[:, None],
                "first_pose": posed[initial[0]]*scale + pelvis[:, None],
                "reversed_time": posed[::-1]*scale + pelvis[:, None]}
    if motion_file:
        if any(frame is None for frame in frames):
            raise ValueError("Cannot export a complete take when required donor joints are missing")
        clip = {"aist": {"fps": 60, "duration": (len(frames)-1) / 60, "frames": frames}}
        with motion_file.open("x", encoding="utf-8") as output:
            json.dump(clip, output, allow_nan=False, separators=(",", ":"))
    return {"start": start, "stop_exclusive": start+120, "source_cameras": list(range(1, 9)),
            "held_camera": 9, "rig_units_per_metre": float(scale),
            "scores": {key: score(data, window[8], calibration(ordered[8]))
                       for key, data in controls.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rest", type=Path)
    parser.add_argument("observations", type=Path, help="AIST++ keypoints2d as an ordinary .npy file")
    parser.add_argument("rig", type=Path, help="Official camera setting JSON")
    parser.add_argument("--motion", type=Path, help="Optional new file for the measured 60 Hz clip")
    args = parser.parse_args()
    with np.load(args.rest, allow_pickle=False) as rest:
        report = evaluate(rest, np.load(args.observations, allow_pickle=False),
                          json.loads(args.rig.read_bytes()), args.motion)
    report["sha256"] = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                        for key, path in vars(args).items() if path}
    print(json.dumps(report, indent=2, allow_nan=False))
