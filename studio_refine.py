"""Fit a reversible head, body or garment color layer from registered photographs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from performance.identity import project_photo, refine
from studio import sha256_file
from studio_native import verify_source


def posed_centers(source, record, row, root):
    if "sequence" in row:
        directory = root / row["sequence"]
        motion = json.loads((directory / "sequence.json").read_bytes())
        if (motion["schema"] != "local-3d-studio/posed-sequence-v1"
                or motion["character_id"] != record["character_id"]):
            raise ValueError("Motion belongs to a different character")
        frame = row["frame"]
        if type(frame) is not int or not 0 <= frame < len(motion["frames"]):
            raise ValueError("Invalid sequence frame")
        entry = motion["frames"][frame]
        path = directory / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError("The saved pose was modified")
    else:
        if "frame" in row:
            raise ValueError("Specify a native sequence for a frame number")
        path = source / "field.npz"
    with np.load(path, allow_pickle=False) as posed:
        return posed["xyz"], sha256_file(path)


def fit(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    record, _ = verify_source(args.source)
    with np.load(args.source / "rest.npz", allow_pickle=False) as data:
        rest = dict(data)
    views = json.loads(args.views.read_bytes())
    if args.placement:
        placement = json.loads(args.placement.read_bytes())
        if placement["field_sha256"] != record["files"]["field.npz"]["sha256"]:
            raise ValueError("Placement belongs to another reconstruction")
        names = placement["donors_used"]
        if set(names) & set(placement["held"]) or set(names) != set(views["donors"]):
            raise ValueError("Supply only the original placement donors")
        rows = [dict(views["donors"][k], id=k, w2c=placement["w2c_local"][k]) for k in names]
    else:
        if views["character_id"] != record["character_id"]:
            raise ValueError("The image registration belongs to another character")
        rows = views["observations"]
        if set(views.get("held", [])) & {row["id"] for row in rows}:
            raise ValueError("A held-out camera was included")
    if (args.region == "garment") != bool(args.selected):
        raise ValueError("Use --selected with the garment region only")
    selected = np.load(args.selected, allow_pickle=False) if args.selected else None
    protect = np.load(args.protect, allow_pickle=False) if args.protect else None
    observations, photos, poses = [], [], []
    for row in rows:
        path = args.views.parent / row["cutout"]
        with Image.open(path) as im:
            if im.mode != "RGBA":
                raise ValueError("Supply a high-resolution, lens-corrected RGBA cutout")
            rgba = np.array(im)
        digest = hashlib.sha256(rgba[:, :, :3].tobytes()).hexdigest()
        if digest in photos:
            raise ValueError("Duplicate observations cannot provide independent support")
        photos.append(digest)
        centers, pose_hash = posed_centers(args.source, record, row, args.views.parent)
        poses.append(pose_hash)
        depth = np.load(args.views.parent / row["depth"], allow_pickle=False) if "depth" in row else None
        observations.append(project_photo(rest, centers, rgba[:, :, :3], row["K"], row["w2c"],
                                          mask=rgba[:, :, 3] > 128, view_id=row["id"], region=args.region,
                                          selected=selected, depth=depth))
    layer = refine(rest, observations, character_id=record["character_id"], min_views=args.support,
                   max_change=args.max_change, protect=protect)
    layer.update(source_rgb_sha256=photos, posed_field_sha256=poses, registration_sha256=sha256_file(args.views),
                 gains=np.array([o["gain"] for o in observations]), attribution=args.credit)
    for name in ("selected", "protect", "placement"):
        if getattr(args, name):
            layer[name + "_sha256"] = sha256_file(getattr(args, name))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as dest:
        np.savez(dest, **layer)
    print(json.dumps({"region": args.region, "supported": len(layer["point_ids"]),
                      "character_id": record["character_id"], "sha256": sha256_file(args.output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--views", type=Path, required=True, help="Registered observations or the camera asset packet")
    parser.add_argument("--placement", type=Path, help="Use the original donors from this camera placement")
    parser.add_argument("--region", choices=["head", "body", "garment"], required=True)
    parser.add_argument("--selected", type=Path, help="Boolean NPY mask of the garment's canonical IDs")
    parser.add_argument("--protect", type=Path, help="Boolean NPY mask of immutable canonical IDs")
    parser.add_argument("--support", type=int, default=2)
    parser.add_argument("--max-change", type=float, default=.08)
    parser.add_argument("--credit", required=True, help="Attribution and terms of the observed material")
    parser.add_argument("--output", type=Path, required=True)
    fit(parser.parse_args())
