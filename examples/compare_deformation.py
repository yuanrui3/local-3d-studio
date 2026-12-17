"""Compare saved LHM++ replay with CPU playback of the same identified points.

Use the six-frame sequence from check_native_replay.py. No neural network,
fitting, registration, special camera, external body model or GPU is used here.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.check_native_replay import controls
from performance.motion import JOINT_NAMES
from performance.runtime import Character, transforms
from studio import sha256_file
from studio_native import read_pose, verify_source


def local_pose(raw):
    # The order in the JSON file differs from the order of the SMPL-X joints.
    order = ("root_pose", "body_pose", "jaw_pose", "leye_pose", "reye_pose", "lhand_pose", "rhand_pose")
    return {"rotation": np.concatenate([raw[key].reshape(-1, 3) for key in order]),
            "translation": raw["trans"].reshape(3)}


def distance(xyz, reference):
    return np.linalg.norm(xyz.astype(float) - reference, axis=1) * 1000


def stats(mm):
    median, p95, p99 = np.percentile(mm, [50, 95, 99])
    return {"points": len(mm), "mean_mm": float(mm.mean()), "median_mm": float(median),
            "p95_mm": float(p95), "p99_mm": float(p99), "max_mm": float(mm.max()),
            "above_1mm": int((mm > 1).sum()), "above_5mm": int((mm > 5).sum())}


def regions(mm, labels):
    return {name: stats(mm[mask]) for name, mask in labels.items() if mask.any()}


def skin_control(rest, order, matrices, count):
    """Analytic CPU control, separate from the packaged sampler being scored."""
    weights = rest["weights"]
    if count < weights.shape[1]:
        indices = order[:, :count]
        reduced = np.zeros_like(weights)
        np.put_along_axis(reduced, indices, np.take_along_axis(weights, indices, axis=1), axis=1)
        weights = reduced / reduced.sum(1, keepdims=True)
    blended = (weights @ matrices.reshape(55, 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", blended[:, :, :3], rest["xyz"]) + blended[:, :, 3]


def compare_actor(actor, rest, raw, reference, order):
    pose = local_pose(raw)
    sample = actor.sample(pose=pose, lod="full")
    ids = sample["point_ids"]
    if not np.array_equal(np.sort(ids), rest["point_ids"]):
        raise ValueError("Full LOD must include every native point exactly once")
    xyz = np.empty_like(reference)
    xyz[ids] = sample["xyz"]
    actual = distance(xyz, reference)
    matrices = transforms(actor.joints, actor.parents, pose)[0]
    labels = {key[3:]: value.astype(bool) for key, value in rest.items() if key.startswith("is_")}
    labels["outside_face"] = ~labels["face"]
    worst = int(actual.argmax())
    expressions = raw["expr"].ravel()
    result = {
        "native_expression_nonzero": {str(i): float(expressions[i]) for i in np.flatnonzero(expressions)},
        "portable_vs_native": stats(actual), "regions_portable_vs_native": regions(actual, labels),
        "worst_point": {"id": worst, "opacity": float(rest["opacity"][worst, 0]),
                        "dominant_bone": JOINT_NAMES[order[worst, 0]],
                        "rest_xyz_m": rest["xyz"][worst].tolist()},
        "analytic_vs_native": {},
    }
    for k in (4, 8, 12, 16, 55):
        prediction = skin_control(rest, order, matrices, k)
        residual = distance(prediction, reference)
        result["analytic_vs_native"][str(k)] = stats(residual)
        if k == 55:
            result["regions_dense_vs_native"] = regions(residual, labels)
            result["portable_vs_dense"] = stats(distance(xyz, prediction))
        if k == actor.meta["skin"]["influences"]:
            result["portable_vs_same_k_analytic"] = stats(distance(xyz, prediction))
    return result


def compare(source, package, control_dir, replay):
    actor = Character.open(package)
    record, _ = verify_source(source, expected_id=actor.meta["character_id"])
    sequence = json.loads((replay / "sequence.json").read_bytes())
    if (sequence["schema"] != "local-3d-studio/posed-sequence-v1" or sequence["checkpoint_loaded"]
            or sequence["character_id"] != record["character_id"] or sequence["layers"]
            or actor.meta["source"]["layers"] or len(sequence["frames"]) != 6
            or actor.meta["source"]["canonical_receipt_sha256"] != sha256_file(source / "canonical.json")):
        raise ValueError("Expected the same unedited identity in a six-frame native replay and portable package")
    with np.load(source / "rest.npz", allow_pickle=False) as data:
        rest = dict(data)
    if (not np.array_equal(actor.arrays["xyz"], rest["xyz"]) or
            not np.array_equal(actor.joints, rest["joints"]) or
            not np.array_equal(actor.parents, rest["parents"])):
        raise ValueError("Portable rest field or rig differs from source")
    order = np.argsort(-rest["weights"], axis=1, kind="stable")
    expected = controls()
    report = {
        "character_id": record["character_id"], "point_count": record["point_count"],
        "bundle_sha256": actor.meta["sha256"], "native_sequence_sha256": sha256_file(replay / "sequence.json"),
        "portable_skin": actor.meta["skin"],
        "scope": "Euclidean center error in mm across all canonical point IDs. No alignment or opacity filtering. "
                 "Native semantic masks can overlap. This measures replay agreement, not reconstruction accuracy.",
        "pose_convention": "SMPL-X local axis-angle radians, 55 joints, same fitted rest joints, root pivot and "
                           "translation in metres. Native anchor is the original input pose. All actions use "
                           "the saved native controls, not browser clips with the same names.",
        "expression_convention": "Jaw and both eyeballs are driven as joints. The portable expression layer is off. "
                                 "Native wave additionally uses expr[0]=0.75. No matching coefficient is assumed. "
                                 "Dense residuals can include this difference and numerical effects.",
        "analytic_control": "Top K weights from rest independently renormalized at K=4,8,12,16. "
                            "K=55 uses all original weights. These are CPU matrix calculations on the same rest "
                            "points, not additional packed runtime measurements.",
        "frames": {},
    }
    names = ("anchor", "rest", "wave", "kick", "rest", "anchor")
    for name, frame in zip(names, sequence["frames"]):
        pose_file = source / "anchor.json" if name == "anchor" else control_dir / f"{name}.json"
        field = replay / frame["file"]
        if sha256_file(pose_file) != frame["pose_sha256"] or sha256_file(field) != frame["sha256"]:
            raise ValueError(f"Changed native replay or input at {name}")
        if name in report["frames"]:
            if report["frames"][name]["native_sha256"] != frame["sha256"]:
                raise ValueError(f"Native repeat changed at {name}")
            continue
        data = pose_file.read_bytes()
        if name != "anchor" and json.loads(data) != expected[name]:
            raise ValueError(f"Unexpected reference control at {name}")
        with np.load(field, allow_pickle=False) as archive:
            reference = archive["xyz"]
        if reference.shape != rest["xyz"].shape or not np.isfinite(reference).all():
            raise ValueError(f"Invalid native point set at {name}")
        report["frames"][name] = {"native_sha256": frame["sha256"], "pose_sha256": frame["pose_sha256"],
                                  **compare_actor(actor, rest, read_pose(data), reference, order)}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "package", "control_dir", "replay"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = compare(args.source, args.package, args.control_dir, args.replay)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf8")
        print(json.dumps({k: v["portable_vs_native"] for k, v in report["frames"].items()}, indent=2))
    else:
        print(encoded, end="")
