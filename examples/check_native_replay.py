"""Generate a repeatable six-pose test or score its recorded native replay."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import studio
from studio_field import FIELD_SHAPES, POSE_SHAPES
from studio_native import verify_source


def controls():
    poses = {}
    for name in ("rest", "wave", "kick"):
        pose = {key: np.zeros(shape) for key, shape in POSE_SHAPES.items()}
        if name == "wave":
            pose["body_pose"][0, 0, 15, 2] = -.45
            pose["body_pose"][0, 0, 17, 2] = 1.24
            pose["leye_pose"][0, 0, 1] = pose["reye_pose"][0, 0, 1] = .24
            pose["jaw_pose"][0, 0, 0] = .24
            pose["expr"][0, 0, 0] = .75
        if name == "kick":
            pose["body_pose"][0, 0, 0, 0] = -.87
            pose["body_pose"][0, 0, 3, 0] = .46
            pose["body_pose"][0, 0, 15, 2] = -1.32
            pose["body_pose"][0, 0, 16, 2] = 1.31
        # Preserve the order written by the reference motion capture export.
        order = ("root_pose", "body_pose", "lhand_pose", "rhand_pose",
                 "jaw_pose", "leye_pose", "reye_pose", "expr", "trans")
        poses[name] = {key: pose[key].tolist() for key in order}
    return poses


def displacement(a, b):
    millimetres = np.linalg.norm(a - b, axis=1) * 1000
    return {"over_1mm": int((millimetres > 1).sum()), "median_mm": float(np.median(millimetres)),
            "mean_mm": float(millimetres.mean()), "max_mm": float(millimetres.max())}


def compare(source, sequence, control_dir, comparisons):
    record, _ = verify_source(source)
    receipt = json.loads((sequence / "sequence.json").read_bytes())
    if (receipt["character_id"] != record["character_id"] or receipt["checkpoint_loaded"]
            or receipt["layers"] or len(receipt["frames"]) != 6):
        raise ValueError("Expected six pristine, checkpoint-free poses of this character")
    for name, reference in controls().items():
        if json.loads((control_dir / f"{name}.json").read_bytes()) != reference:
            raise ValueError(f"Unexpected control data for {name}")
    result = {"character_id": record["character_id"], "points": record["point_count"],
              "checkpoint_loaded": False, "frames": [], "reconstructions": [],
              "warm_median_seconds": median(frame["pose_seconds"] for frame in receipt["frames"][1:]),
              "peak_cuda_bytes": receipt["peak_cuda_bytes"]}
    with np.load(source / "field.npz") as anchor, np.load(source / "rest.npz") as rest:
        names = ("anchor", "rest", "wave", "kick", "rest", "anchor")
        for frame, name in zip(receipt["frames"], names):
            pose_file = (source if name == "anchor" else control_dir) / f"{name}.json"
            prediction = sequence / frame["file"]
            if (studio.sha256_file(prediction) != frame["sha256"]
                    or studio.sha256_file(pose_file) != frame["pose_sha256"]):
                raise ValueError("Replay frame or its input pose changed")
            reference = anchor if name == "anchor" else rest
            with np.load(prediction) as posed:
                same = {key: bool(np.array_equal(reference[key], posed[key])) for key in FIELD_SHAPES}
                if not all(same[key] for key in ("scaling", "opacity", "shs")):
                    raise ValueError("Per-point appearance or scale changed")
                if name in ("wave", "kick") and same["xyz"]:
                    raise ValueError("Deformation controls did not move the character")
                result["frames"].append({"pose": name, "array_match": same,
                                         "relative_to": "anchor" if name == "anchor" else "rest",
                                         **displacement(reference["xyz"], posed["xyz"])})
        original = json.loads((source / "manifest.json").read_bytes())
        for other in comparisons:
            studio.verify(other, studio.load_lock())
            fit = json.loads((other / "manifest.json").read_bytes())
            if fit["images"] != original["images"] or fit["anchor_pose"] != original["anchor_pose"]:
                raise ValueError("Repeat fitting requires identical ordered inputs and anchor")
            with np.load(other / "field.npz") as comparison:
                result["reconstructions"].append({"field_sha256": fit["artifact"]["sha256"],
                                                 **displacement(anchor["xyz"], comparison["xyz"])})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="command", required=True)
    prepare = actions.add_parser("prepare")
    prepare.add_argument("directory", type=Path)
    score = actions.add_parser("score")
    score.add_argument("source", type=Path)
    score.add_argument("sequence", type=Path)
    score.add_argument("directory", type=Path)
    score.add_argument("--repeat-fit", type=Path, action="append", default=[])
    args = cli.parse_args()
    if args.command == "prepare":
        args.directory.mkdir(parents=True)
        for name, pose in controls().items():
            (args.directory / f"{name}.json").write_text(json.dumps(pose), encoding="utf-8")
    else:
        print(json.dumps(compare(args.source, args.sequence, args.directory, args.repeat_fit), indent=2))
