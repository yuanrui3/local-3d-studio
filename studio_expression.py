"""Bake selected native FLAME responses into a separate private character package."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from performance.runtime import Character
from studio import sha256_file
from studio_character import write_buffers, write_json
from studio_field import POSE_SHAPES
from studio_native import NativeCharacter, make_deformer, read_pose, verify_source


SCHEMA = "local-3d-studio/private-flame-v1"
MIN_DELTA_M = 1e-6


def check_indices(indices):
    if (not 1 <= len(indices) <= 3 or any(type(i) is not int or not 0 <= i < 100 for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Choose one to three distinct expression indices from 0 through 99")


def channel(index, sign):
    return f"flame{index:03d}" + ("Positive" if sign > 0 else "Negative")


def signed_controls(expression, indices):
    values = np.asarray(expression).reshape(-1)
    if (values.shape != (100,) or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all() or np.any(np.abs(values) > 1)):
        raise ValueError("Expected 100 finite FLAME coefficients in [-1, 1]")
    if set(np.flatnonzero(values)) - set(indices):
        raise ValueError("An active FLAME coefficient was not baked")
    return {channel(i, values[i]): abs(float(values[i])) for i in indices if values[i] != 0}


def probe(native, index=None, sign=0):
    """Never load a performance frame when constructing basis directions."""
    pose = {key: np.zeros(shape, np.float32) for key, shape in POSE_SHAPES.items()}
    if index is not None:
        pose["expr"][0, 0, index] = sign
    data = json.dumps({key: value.tolist() for key, value in pose.items()}).encode()
    return native.pose(data)["xyz"]


def responses(native, rest, indices):
    check_indices(indices)
    zero = probe(native)
    if zero.shape != rest.shape or not np.allclose(zero, rest, atol=1e-6, rtol=0):
        raise ValueError("Native replay disagrees with the stored zero pose")
    arrays, counts = {}, {}
    for index in indices:
        for sign in (1, -1):
            name = channel(index, sign)
            delta = probe(native, index, sign) - zero
            if delta.shape != zero.shape or not np.isfinite(delta).all():
                raise ValueError("Invalid native expression response")
            ids = np.flatnonzero(np.linalg.norm(delta, axis=1) >= MIN_DELTA_M).astype("<u4")
            if not len(ids):
                raise ValueError(f"No measurable native deformation for {name}")
            counts[name] = len(ids)
            arrays[name + ".ids"] = ids
            arrays[name + ".xyz"] = delta[ids].astype("<f4")
            arrays[name + ".rgb"] = np.zeros((len(ids), 3), dtype="<f4")
    return arrays, counts


def validate_binding(source, actor):
    record, state = verify_source(source, expected_id=actor.meta["character_id"])
    if (actor.meta["source"]["canonical_receipt_sha256"] != sha256_file(source / "canonical.json")
            or record["point_count"] != actor.meta["points"]):
        raise ValueError("The portable actor references a different capture")
    with np.load(source / "rest.npz", allow_pickle=False) as rest:
        if (not np.array_equal(actor.arrays["xyz"], rest["xyz"])
                or not np.array_equal(actor.joints, rest["joints"])
                or not np.array_equal(actor.parents, rest["parents"])
                or not np.array_equal(np.sort(actor.arrays["order"]), rest["point_ids"])):
            raise ValueError("Require matching rest coordinates, rig and point order before baking")
    return state


def extend(package, actor, output, native, indices):
    return write_extended(package, actor, output, indices, *responses(native, actor.arrays["xyz"], indices))


def rebase(source, package, previous, output):
    """Reuse measurements for a new LOD or skin-weight budget of the same character."""
    actor, old = Character.open(package), Character.open(previous)
    validate_binding(source, actor)
    validate_binding(source, old)
    prior = old.meta["flame_basis"]
    if (prior["schema"] != SCHEMA or prior["character_id"] != actor.meta["character_id"]
            or old.meta["character_id"] != actor.meta["character_id"]
            or prior["minimum_displacement_m"] != MIN_DELTA_M):
        raise ValueError("The private response basis was baked for another identity or schema")
    indices = prior["indices"]
    check_indices(indices)
    extra, counts = {}, {}
    for name in (channel(i, sign) for i in indices for sign in (1, -1)):
        ids, xyz, rgb = (old.arrays[name + suffix] for suffix in (".ids", ".xyz", ".rgb"))
        if (ids.ndim != 1 or ids.dtype.kind != "u" or not len(ids) or len(np.unique(ids)) != len(ids)
                or np.any(ids >= actor.meta["points"]) or len(ids) != prior["point_counts"][name]
                or xyz.shape != (len(ids), 3) or rgb.shape != xyz.shape or not np.isfinite(xyz).all()
                or xyz.dtype.kind != "f" or rgb.dtype.kind != "f" or np.any(rgb != 0)):
            raise ValueError(f"Invalid stored response arrays for {name}")
        counts[name] = len(ids)
        extra.update({name + ".ids": ids, name + ".xyz": xyz, name + ".rgb": rgb})
    origin = {"basis_package_sha256": sha256_file(previous / "character.json"),
              "basis_binary_sha256": old.meta["sha256"]["character.bin"],
              "baker_sha256": prior["baker_sha256"], "repacker_sha256": sha256_file(__file__)}
    return write_extended(package, actor, output, indices, extra, counts, origin)


def write_extended(package, actor, output, indices, extra, counts, origin=None):
    if output.exists():
        raise FileExistsError(output)
    if "flame_basis" in actor.meta:
        raise ValueError("Start with an unextended character package")
    if set(extra) & set(actor.arrays) or set(counts) & set(actor.meta["controls"]):
        raise ValueError("A requested control already exists")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "character"
        folder.mkdir()
        arrays = write_buffers(folder / "character.bin", {**actor.arrays, **extra})
        shutil.copyfile(package / "motion.json", folder / "motion.json")
        meta = {**actor.meta, "arrays": arrays, "controls": actor.meta["controls"] + list(counts),
                "sha256": {**actor.meta["sha256"], "character.bin": sha256_file(folder / "character.bin")}}
        meta["flame_basis"] = {
            "schema": SCHEMA, "character_id": actor.meta["character_id"], "indices": indices,
            "probes": "zero pose, separate native +1 and -1 responses before portable skinning",
            "minimum_displacement_m": MIN_DELTA_M, "point_counts": counts,
            "parent_sha256": sha256_file(package / "character.json"),
            "parent_binary_sha256": actor.meta["sha256"]["character.bin"],
            **(origin or {"baker_sha256": sha256_file(__file__)}),
            "terms": "Private body-model derivative. Preserve all asset licenses. No redistribution implied."}
        write_json(folder / "character.json", meta)
        reloaded = Character.open(folder)
        if any(not np.array_equal(reloaded.arrays[k], value) for k, value in actor.arrays.items()):
            raise ValueError("A pre-existing character array changed")
        folder.rename(output)
    return meta["flame_basis"]


def score(source, package, replay, pose_file, frame_number):
    from examples.compare_deformation import distance, local_pose, stats

    actor = Character.open(package)
    validate_binding(source, actor)
    basis = actor.meta["flame_basis"]
    sequence = json.loads((replay / "sequence.json").read_bytes())
    if (basis["schema"] != SCHEMA or basis["character_id"] != actor.meta["character_id"]
            or sequence["schema"] != "local-3d-studio/posed-sequence-v1"
            or sequence["character_id"] != basis["character_id"] or sequence["checkpoint_loaded"]
            or sequence["layers"] or not 0 <= frame_number < len(sequence["frames"])):
        raise ValueError("Expected a matching unedited native replay")
    check_indices(basis["indices"])
    frame = sequence["frames"][frame_number]
    field = replay / f"{frame_number:06d}.npz"
    if (field.name != frame["file"] or sha256_file(field) != frame["sha256"]
            or sha256_file(pose_file) != frame["pose_sha256"]):
        raise ValueError("Native replay or motion file differs from the recorded frame")
    raw = read_pose(pose_file.read_bytes())
    pose = local_pose(raw)
    face = signed_controls(raw["expr"], basis["indices"])
    with np.load(field, allow_pickle=False) as data:
        target = data["xyz"]
    if target.shape != actor.arrays["xyz"].shape or not np.isfinite(target).all():
        raise ValueError("Invalid reference field")
    with np.load(source / "rest.npz", allow_pickle=False) as data:
        face_ids = data["is_face"].reshape(-1).astype(bool)
    result = {"basis": basis, "frame": frame, "controls": face, "skin": actor.meta["skin"],
              "source_sha256": sha256_file(source / "canonical.json"),
              "package_sha256": sha256_file(package / "character.json"),
              "scope": "Full-LOD center distance to native replay in mm, matched by ID without alignment"}
    for label, controls in (("pose_only", {}), ("pose_and_expression", face)):
        sample = actor.sample(pose=pose, face=controls, lod="full")
        ids = sample["point_ids"]
        if len(ids) != len(target):
            raise ValueError("Full LOD does not include the entire character")
        mm = distance(sample["xyz"], target[ids])
        result[label] = {"all": stats(mm), "face": stats(mm[face_ids[ids]]),
                         "outside_face": stats(mm[~face_ids[ids]])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    bake = commands.add_parser("bake")
    repack = commands.add_parser("rebase")
    repack.add_argument("--from-bake", type=Path, required=True)
    evaluate = commands.add_parser("score")
    for command in (bake, repack, evaluate):
        command.add_argument("source", type=Path)
        command.add_argument("package", type=Path)
        command.add_argument("--output", type=Path, required=True)
    for name in ("upstream", "human-models", "priors"):
        bake.add_argument("--" + name, type=Path, required=True)
    bake.add_argument("--indices", nargs="+", type=int, required=True)
    evaluate.add_argument("--replay", type=Path, required=True)
    evaluate.add_argument("--pose", type=Path, required=True)
    evaluate.add_argument("--frame", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.action == "bake":
        check_indices(args.indices)
        actor = Character.open(args.package)
        state = validate_binding(args.source, actor)
        renderer = make_deformer(args.upstream.resolve(), args.human_models.resolve(), args.priors.resolve())
        result = extend(args.package, actor, args.output, NativeCharacter(renderer, state), args.indices)
    elif args.action == "rebase":
        result = rebase(args.source, args.package, args.from_bake, args.output)
    else:
        result = score(args.source, args.package, args.replay, args.pose, args.frame)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8") as dest:
            json.dump(result, dest, indent=2, allow_nan=False)
            dest.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
