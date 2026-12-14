"""Convert donor COCO-17 detections and an anchor SMPL-X skeleton into a camera sidecar."""

import argparse
import json
from pathlib import Path

import numpy as np


def prepare(rig, joints):
    joints = np.asarray(joints, dtype=float)
    if joints.ndim != 2 or joints.shape[1] != 3 or len(joints) < 22:
        raise ValueError("Supply SMPL-X joints_cam as a J-by-3 array in anchor camera coordinates")
    body_ids = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
    donors = rig["donors"]
    if set(rig["detections"]) != set(donors):
        raise ValueError("Provide detections for exactly the donor cameras")
    observations = {}
    for name in donors:
        detection = rig["detections"][name]
        coco = np.asarray(detection["keypoints"], dtype=float)
        if coco.shape != (17, 3) or not np.isfinite(coco).all():
            raise ValueError(f"{name}: expected COCO-17 keypoints as [x, y, confidence] rows")
        observations[name] = {
            "K": detection["K"], "xy": coco[5:17, :2].tolist(), "confidence": coco[5:17, 2].tolist(),
        }
    packet = {
        "schema": "local-3d-studio/cameras-v1", "donors": donors, "held": rig["held"],
        "anchor_root_depth": joints[0, 2], "anchor_body_joints": joints[body_ids].tolist(),
        "cameras": rig["cameras"], "observations": observations,
    }
    if "capture_center" in rig:
        packet["capture_center"] = rig["capture_center"]
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", required=True, type=Path, help="Calibrations, camera split, and donor COCO detections")
    parser.add_argument("--joints", required=True, type=Path, help="Anchor 3D SMPL-X camera-coordinate joint array in JSON")
    parser.add_argument("--out", required=True, type=Path, help="New JSON file for studio_cameras.py")
    args = parser.parse_args()
    packet = prepare(json.loads(args.rig.read_bytes()), json.loads(args.joints.read_bytes()))
    contents = json.dumps(packet, indent=2, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf8") as f:
        f.write(contents)
