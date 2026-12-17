"""Compare the NumPy and JavaScript character runtimes on a packaged actor.

Run with Python, NumPy and Node 18+. A second bundle enables real cross-package
substitution and two-identity occlusion checks. All scratch files are temporary.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from performance.runtime import Character, sample_clip, transforms


CAMERA = {"yaw": .67, "pitch": -.16, "target": [0, -.32, 0], "scale": 480, "size": 2048}
LIMITS = {"max_center_mm": .002, "max_joint_mm": .002, "max_rgb": 2e-6,
          "max_projected_center_px": .002, "max_projected_covariance_px2": .005,
          "max_render_rgb": 2e-6, "max_opacity": 1e-6, "max_ball_mm": .002,
          "ball_opacity_error": 1e-6}


def scenarios(c):
    rest = {"rotation": np.zeros((55, 3)).tolist(), "translation": [0, 0, 0]}
    external = sample_clip(c.clips["kick"], 1.7)
    matrices = transforms(c.joints, c.parents, external)[0].tolist()
    base = {"action": "idle", "seconds": 0., "face": {}, "lod": "full"}
    smile = {"jawOpen": .5, "mouthSmileLeft": .7, "mouthSmileRight": .62, "mouthInterior": .85}
    samples = [
        {"pose": rest},
        {"seconds": -.125},
        {"action": "wave", "seconds": 1.2345, "face": smile},
        {"action": "explain", "seconds": 2.287, "face": {"eyeBlinkLeft": 1, "eyeBlinkRight": .6,
                                                        "browInnerUp": .74, "cheekPuff": .4}},
        {"action": "kick", "seconds": 1.777, "face": {"faceTension": .8, "eyeLookOutRight": .6,
                                                      "eyeLookInLeft": .6, "jawOpen": .22}},
        {"action": "external", "matrices": matrices, "face": smile},
        {"action": "wave", "seconds": 1.2345, "face": smile, "lod": "balanced"},
        {"action": "wave", "seconds": 1.2345, "face": smile, "lod": "preview"},
        {"pose": rest},
    ]
    invalid = {
        "unknown_channel": {"face": {"invented": .4}},
        "large_channel": {"face": {"jawOpen": 1.01}},
        "negative_channel": {"face": {"eyeBlinkLeft": -.02}},
        "string_channel": {"face": {"jawOpen": "0.6"}},
        "null_channel": {"face": {"jawOpen": None}},
        "boolean_channel": {"face": {"jawOpen": True}},
        "invalid_lod": {"lod": "constructor"},
        "unknown_action": {"action": "missing"},
        "short_rotation": {"pose": {**rest, "rotation": [[1]] + rest["rotation"][1:]}},
        "short_translation": {"pose": {**rest, "translation": [0, 0]}},
        "short_matrices": {"matrices": matrices[:-1]},
        "conflicting_drivers": {"matrices": matrices, "pose": rest},
    }
    return [base | case for case in samples], {key: base | case for key, case in invalid.items()}


def invalid_packages(root, other, scratch):
    """Substitute original bytes from another verified actor, or corrupt one byte."""
    paths = {}
    for name in ("character.bin", "motion.json"):
        folder = scratch / name.replace(".", "_")
        folder.mkdir()
        for file in ("character.json", "character.bin", "motion.json"):
            if file != name:
                shutil.copyfile(root / file, folder / file)
            elif other is not None:
                shutil.copyfile(other / file, folder / file)
            else:
                data = bytearray((root / file).read_bytes())
                data[len(data) // 2] ^= 1
                (folder / file).write_bytes(data)
        paths["substituted_" + name] = str(folder)
    return paths


def rejected(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, TypeError, KeyError):
        return True
    return False


def maximum(values):
    return float(np.max(np.abs(values)))


def compare_projection(py, projected):
    """Independent projection of the posed 3D covariance onto the camera plane."""
    ok = py["opacity"].reshape(-1) >= .003
    if len(projected) != int(ok.sum()):
        raise ValueError("The test camera must contain all splats over the opacity cutoff")
    y, p = CAMERA["yaw"], CAMERA["pitch"]
    jac = CAMERA["scale"] * np.array([[np.cos(y), 0, -np.sin(y)],
                                     [np.sin(y)*np.sin(p), -np.cos(p), np.cos(y)*np.sin(p)]])
    uv = (py["xyz"][ok] - CAMERA["target"]) @ jac.T + CAMERA["size"] / 2
    cov = jac @ py["covariance"][ok] @ jac.T + .3 * np.eye(2)
    a, b, c = projected[:, 2:5].astype(float).T
    observed = np.stack((a*a, a*b, b*b+c*c), axis=1)
    return {"max_projected_center_px": maximum(uv - projected[:, :2]),
            "max_projected_covariance_px2": maximum(cov[:, [0, 0, 1], [0, 1, 1]] - observed),
            "max_render_rgb": maximum(py["rgb"][ok] - projected[:, 5:8]),
            "max_opacity": maximum(py["opacity"].reshape(-1)[ok] - projected[:, 8])}


def compare_frame(character, case, js, stream):
    start = time.perf_counter()
    py = character.sample(**case)
    elapsed = time.perf_counter() - start
    n = js["count"]
    ids = np.fromfile(stream, "<u4", n)
    points = np.fromfile(stream, "<f4", 6*n).reshape(n, 6)
    projected = np.fromfile(stream, "<f4", 9*js["visible"]).reshape(-1, 9)
    if not np.array_equal(ids, py["point_ids"]):
        raise ValueError("Different point identifiers or LOD ordering")
    distances = 1000 * np.linalg.norm(py["xyz"] - points[:, :3], axis=1)
    ball_error = 0.
    if (js["ball"] is None) != (py["ball"] is None):
        raise ValueError("Mismatched external prop state")
    if js["ball"] is not None:
        ball_error = float(1000 * np.linalg.norm(py["ball"] - js["ball"]))
    errors = {"max_center_mm": maximum(distances), "median_center_mm": float(np.median(distances)),
              "max_joint_mm": 1000 * maximum(np.linalg.norm(py["joints"] - js["joints"], axis=1)),
              "max_rgb": maximum(py["rgb"] - points[:, 3:]),
              "max_ball_mm": ball_error, "ball_opacity_error": float(abs(py["ballOpacity"] - js["ballOpacity"])),
              **compare_projection(py, projected)}
    summary = {"driver": "pose" if "pose" in case else "matrices" if "matrices" in case else "clip",
               **{k: case[k] for k in ("action", "seconds", "lod", "face")},
               "points": n, "projected": len(projected), **errors,
               "python_sample_ms": 1000*elapsed, "node_point_probe_ms": js["probe_ms"]}
    digest = hashlib.sha256()
    for key in ("point_ids", "xyz", "rgb", "covariance", "opacity", "joints"):
        digest.update(np.ascontiguousarray(py[key]))
    return summary, digest.hexdigest()


def verify(root, other, scratch):
    c = Character.open(root)
    actor2 = Character.open(other) if other is not None else c
    if other is not None and actor2.meta["character_id"] == c.meta["character_id"]:
        raise ValueError("Use a different character for the two-identity checks")
    cases, invalid = scenarios(c)
    packages = invalid_packages(root, other, scratch)
    checks = {key: rejected(Character.open, folder) for key, folder in packages.items()}
    checks.update({key: rejected(c.sample, **case) for key, case in invalid.items()})
    checks["nonfinite_rotation"] = rejected(c.sample, pose={
        "rotation": np.full((55, 3), np.nan), "translation": [0, 0, 0]})
    checks["nonfinite_expression"] = rejected(c.sample, face={"jawOpen": np.nan})
    checks["nonfinite_time"] = rejected(c.sample, seconds=np.inf)
    output = scratch / "probes.bin"
    config = {"root": str(root), "other": str(other) if other else None, "invalid_packages": packages,
              "invalid_controls": invalid, "samples": cases, "camera": CAMERA, "output": str(output)}
    result = subprocess.run(["node", str(Path(__file__).with_name("sample_runtime.cjs"))],
                            input=json.dumps(config), stdout=subprocess.PIPE, text=True, check=True)
    js = json.loads(result.stdout)
    if len(js["frames"]) != len(cases) or set(js["checks"]) != set(checks):
        raise ValueError("Runtime checks do not cover the same cases")
    rows, hashes = [], []
    with output.open("rb") as stream:
        for case, frame in zip(cases, js["frames"]):
            row, digest = compare_frame(c, case, frame, stream)
            rows.append(row)
            hashes.append(digest)
        if stream.read(1):
            raise ValueError("Unexpected bytes in probe stream")
    maxima = {key: max(row[key] for row in rows) for key in LIMITS}
    rest = {"python": hashes[0] == hashes[-1], "node": js["frames"][0]["hash"] == js["frames"][-1]["hash"]}
    depth_ok = all(item["overlap_pixels"] > 0 and item["wrong_front_pixels"] == item["order_changed_pixels"] == 0
                   for item in js["occlusion"])
    passed = (all(checks.values()) and all(js["checks"].values()) and all(rest.values()) and depth_ok
              and all(maxima[key] <= limit for key, limit in LIMITS.items()))
    return {"passed": passed, "character_id": c.meta["character_id"], "package_sha256": c.meta["sha256"],
            "skin_influences": c.arrays["bones"].shape[1],
            "second_character_id": actor2.meta["character_id"] if other else None,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "node": js["node"]},
            "scope": "Portable CPU parity. All selected IDs, uncropped. Projection skips opacity below 0.003. "
                     "Python sample includes covariance; Node point probe excludes projection. Neither measures FPS.",
            "point_comparisons": sum(r["points"] for r in rows), "camera": CAMERA,
            "tolerances": LIMITS, "maxima": maxima, "bitwise_rest_recovery": rest,
            "invalid_inputs_rejected": {"python": checks, "node": js["checks"]},
            "occlusion_scope": "CPU renderer, two tinted preview actors 2 m apart. Both draw orders, "
                               "isolated alpha >= 250/255. Tests opaque overlap, not interpenetration.",
            "occlusion": js["occlusion"], "samples": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("character", type=Path)
    cli.add_argument("--other", type=Path, help="A second character package for substitution and occlusion tests")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        report = verify(args.character, args.other, Path(folder))
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf8")
    print(encoded, end="")
    sys.exit(0 if report["passed"] else 1)
