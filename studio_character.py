"""Build a portable character and a self-contained offline stage from one canonical capture."""
import argparse
import base64
import json
from pathlib import Path
import tempfile
import shutil

import numpy as np

from performance.face import build_face
from performance.lod import visibility_order
from performance.runtime import Character, SCHEMA, validate_face
from studio import sha256_file
from studio_native import verify_source

ROOT = Path(__file__).resolve().parent


def packed_covariance(rest):
    """Six unique entries of R diag(scale²) Rᵀ in row-major order."""
    rotation = rest["rotation"].astype(float)
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    w, x, y, z = rotation.T
    basis = np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                      2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                      2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)
    basis *= rest["scaling"][:, None, :]
    covariance = basis @ basis.transpose(0, 2, 1)
    return covariance[:, (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]


def portable_arrays(rest, influences=16):
    if influences not in (4, 8, 12, 16):
        raise ValueError('Expected 4, 8, 12 or 16 influences')
    n = len(rest["xyz"])
    if not np.array_equal(rest["point_ids"], np.arange(n)):
        raise ValueError("Expected canonical point order in the rest field")
    weights = rest["weights"]
    if weights.shape != (n, 55) or weights.min() < -1e-6 or not np.allclose(weights.sum(1), 1, atol=1e-5):
        raise ValueError("Malformed skinning weights")
    bones = np.argsort(-weights, axis=1, kind="stable")[:, :influences]
    skin = np.take_along_axis(weights, bones, axis=1).clip(0)
    retained = skin.sum(1)
    skin /= retained[:, None]
    order = visibility_order(rest)
    data = {"xyz": rest["xyz"], "rgb": rest["shs"].reshape(-1, 3),
            "opacity": rest["opacity"].reshape(-1), "covariance": packed_covariance(rest),
            "bones": bones.astype("u1"), "weights": skin, "order": order.astype("<u4")}
    controls = build_face(rest)
    for name, (ids, xyz, rgb) in controls.items():
        data[name + ".ids"] = ids.astype("<u4")
        data[name + ".xyz"] = xyz
        data[name + ".rgb"] = rgb
    return data, sorted(controls), float(retained.mean())


def write_buffers(path, arrays):
    inventory = {}
    with path.open("xb") as dest:
        for name, array in arrays.items():
            dtype = {"u": "u8" if array.dtype.itemsize == 1 else "u32", "f": "f32"}[array.dtype.kind]
            a = np.ascontiguousarray(array, {"u8": "u1", "u32": "<u4", "f32": "<f4"}[dtype])
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite data in {name}")
            dest.write(bytes((-dest.tell()) % 4))
            inventory[name] = {"type": dtype, "shape": list(a.shape), "offset": dest.tell()}
            dest.write(a.tobytes())
    return inventory


def write_json(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf8")


def captured_inputs(directory):
    """Keep selected original hashes, frame numbers and coverage in the runtime receipt."""
    from PIL import Image
    import hashlib

    file = directory / "capture.json"
    report = json.loads(file.read_bytes())
    order = report["ordered_inputs"]
    if (report["schema"] != "local-3d-studio/observations-v1" or report["synthetic_views"]
            or not 1 <= len(order) <= 4 or order != [f"view-{i}.png" for i in range(len(order))]):
        raise ValueError("Expected one to four ordered measured observations")
    rows = {r["selected_file"]: r for r in report["candidates"] if "selected_file" in r}
    selected = []
    for name in order:
        row = rows[name]
        with Image.open(directory / name) as im:
            if im.mode != "RGB" or hashlib.sha256(im.tobytes()).hexdigest() != row["pixel_sha256"]:
                raise ValueError("Prepared observations differ from the recorded selection")
        selected.append({k: row[k] for k in ("source_sha256", "source_index", "frame", "bearing",
                                              "occlusion_warning", "pixel_sha256")})
    return [directory / name for name in order], {
        "report_sha256": sha256_file(file), "observations": selected,
        "missing_sectors": report["missing_sectors"], "pose": "estimated with Multi-HMR",
        "assumed_crop_fov_degrees": report["assumed_crop_fov_degrees"]}


def remix(directory, output, motion, attribution):
    """Substitute or append motion clips without changing a single character byte."""
    from performance.runtime import transforms

    actor = Character.open(directory)
    raw = motion.read_bytes()
    clips = json.loads(raw)
    if not isinstance(clips, dict) or not clips or output.exists():
        raise ValueError("Supply named motion clips and a new directory")
    for name, clip in clips.items():
        keys = clip["frames"]
        if (not name.isidentifier() or name in {"__proto__", "constructor", "prototype"}
                or len(keys) < 2 or not 0 < clip["fps"] <= 1000 or not clip["duration"] > 0
                or not np.isclose(clip["duration"]*clip["fps"], len(keys)-1, atol=1e-6, rtol=0)):
            raise ValueError("Expect timed, uniformly sampled, named motion clips")
        for frame in keys:
            transforms(actor.joints, actor.parents, frame)
            if "face" in frame:
                validate_face(frame["face"], actor.meta["controls"])
            if "ball" in frame and (np.shape(frame["ball"]) != (3,) or not np.isfinite(frame["ball"]).all()):
                raise ValueError("Invalid ball position")
            if not 0 <= frame.get("ballOpacity", 0.) <= 1:
                raise ValueError("Invalid ball opacity")
    actor.clips.update(clips)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "remix"
        folder.mkdir()
        shutil.copyfile(directory / "character.bin", folder / "character.bin")
        write_json(folder / "motion.json", actor.clips)
        actor.meta["sha256"]["motion.json"] = sha256_file(folder / "motion.json")
        actor.meta.setdefault("motion_sources", []).append({
            "sha256": sha256_file(motion), "clips": sorted(clips), "credit": attribution})
        write_json(folder / "character.json", actor.meta)
        Character.open(folder)
        folder.rename(output)


def bundle(source, output, credit, layers=(), inputs=None, capture=None, influences=16):
    from performance.motion import JOINT_NAMES, make_clips

    if output.exists():
        raise FileExistsError(output)
    observations = None
    if capture:
        if inputs is not None:
            raise ValueError("Use --capture or --images")
        inputs, observations = captured_inputs(capture)
    record, native = verify_source(source, images=inputs, anchor_pose=capture / "anchor.json" if capture else None)
    if observations and "experimental" not in record["schema"]:
        raise ValueError("Ordinary capture requires the experimental profile")
    del native
    receipt = json.loads((source / "manifest.json").read_bytes())
    if not all(credit.get(k) for k in ("name", "attribution", "terms")):
        raise ValueError("Supply a character name, attribution and terms")
    with np.load(source / "rest.npz", allow_pickle=False) as data:
        rest = dict(data)
    refinements = []
    for path in layers:
        from performance.identity import apply_layer
        with np.load(path, allow_pickle=False) as layer:
            if str(layer["character_id"]) != record["character_id"]:
                raise ValueError("Refinement belongs to a different character")
            rest = apply_layer(rest, layer)
            refinements.append({"sha256": sha256_file(path), "region": str(layer["region"]),
                                "attribution": str(layer["attribution"]) if "attribution" in layer else
                                "No additional attribution supplied. Check the layer source before reuse."})
    arrays, controls, retained = portable_arrays(rest, influences)
    clips = make_clips(rest["joints"], rest["parents"])
    n = len(rest["xyz"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        inventory = write_buffers(folder / "character.bin", arrays)
        write_json(folder / "motion.json", clips)
        meta = {
            "schema": SCHEMA, "character_id": record["character_id"], "credit": credit,
            "source": {"canonical_receipt_sha256": sha256_file(source / "canonical.json"),
                       "capture_profile": record["schema"],
                       "measured_views": record.get("measured_view_count", 4),
                       "synthetic_views": record.get("synthetic_view_count", 0),
                       "model_id": receipt["model_id"], "checkpoint": receipt["checkpoint_revision"],
                       "runner_sha256": receipt["runner_sha256"], "field": receipt["artifact"],
                       "anchor_pose": receipt["anchor_pose"], "images": receipt["images"],
                       "selection": observations, "ordered_inputs_rechecked": inputs is not None, "layers": refinements},
            "axes": "right-handed, metres, Y up, +Z anterior, +X subject left",
            "joint_names": JOINT_NAMES, "joints": rest["joints"].tolist(), "parents": rest["parents"].tolist(),
            "rig": "SMPL-X 55, zero rest pose, local rotation vectors in radians, root displacement in metres",
            "skin": {"influences": influences, "mean_retained_weight": retained},
            "controls": controls, "points": n, "levels": {"preview": n//4, "balanced": n//2, "full": n},
            "arrays": inventory, "appearance": "captured-light RGB [0,1], additive morph deltas",
            "sha256": {name: sha256_file(folder / name) for name in ("character.bin", "motion.json")},
        }
        write_json(folder / "character.json", meta)
        Character.open(folder).sample("idle", 0, lod="preview")
        folder.rename(output)
    return meta


def stage(folder, dest, partner=None, action="wave"):
    """Embed the same importable package so file:// playback requires no server."""
    def encode(directory):
        actor = Character.open(directory)
        if directory == folder and (not action.isidentifier() or action not in actor.clips):
            raise ValueError(f"Unknown initial action: {action}")
        return {name: base64.b64encode((directory / name).read_bytes()).decode("ascii")
                for name in ("character.json", "character.bin", "motion.json")}

    demo = ROOT / "performance" / "web"
    html = (demo / "stage.html").read_text(encoding="utf8")
    data = [encode(folder)] + ([encode(partner)] if partner else [])
    html = html.replace("/*STUDIO_STYLE*/", (demo / "stage.css").read_text(encoding="utf8"))
    html = html.replace("/*STUDIO_BUNDLE*/", json.dumps(data))
    html = html.replace("/*STUDIO_ACTION*/", json.dumps(action))
    for name in ("runtime", "renderer", "track", "director"):
        html = html.replace(f"/*STUDIO_{name.upper()}*/", (demo / f"{name}.js").read_text(encoding="utf8"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack")
    build.add_argument("source", type=Path)
    build.add_argument("--credit", type=Path, required=True, help="JSON with name, attribution and terms")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--images", type=Path, nargs="+", help="Recheck every original file in order")
    build.add_argument("--layer", type=Path, action="append", default=[])
    build.add_argument("--influences", type=int, choices=(4, 8, 12, 16), default=16)
    build.add_argument("--capture", type=Path, help="Verify the studio_capture directory and preserve selection")
    change = commands.add_parser("motion")
    change.add_argument("bundle", type=Path)
    change.add_argument("--clips", type=Path, required=True)
    change.add_argument("--credit", required=True, help="Source and terms of the motion")
    change.add_argument("--output", type=Path, required=True)
    web = commands.add_parser("stage")
    web.add_argument("bundle", type=Path)
    web.add_argument("--partner", type=Path, help="Embed a separate second character")
    web.add_argument("--action", default="wave", help="Initial clip name, including imported takes")
    web.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("bundle", type=Path)
    check.add_argument("--expected-id", help="Reject a different character, even if its package is valid")
    args = parser.parse_args()
    if args.command == "pack":
        data = bundle(args.source, args.output, json.loads(args.credit.read_bytes()), args.layer, args.images, args.capture, args.influences)
        print(data["character_id"])
    elif args.command == "motion":
        remix(args.bundle, args.output, args.clips, args.credit)
    elif args.command == "stage":
        stage(args.bundle, args.output, args.partner, args.action)
    else:
        character = Character.open(args.bundle)
        if args.expected_id is not None and args.expected_id != character.meta["character_id"]:
            parser.error("Unexpected character ID")
        print(json.dumps({"character_id": character.meta["character_id"], "files": character.meta["sha256"]}))


if __name__ == "__main__":
    main()
