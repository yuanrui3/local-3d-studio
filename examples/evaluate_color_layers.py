"""Test immutable donor-only color edits against a saved four-camera placement.

Run render with the gsplat environment, then score and texture where the asset paths resolve.
All commands require new output directories. None calls the reconstruction model.

  python examples/evaluate_color_layers.py render --source SOURCE --capture CAPTURE \
      --baseline BASELINE --head HEAD.npz --body BODY.npz --out RENDERS
  python examples/evaluate_color_layers.py score --capture CAPTURE --assets ASSETS \
      --baseline BASELINE --archive ARCHIVED --reference PREVIOUS/scores.json \
      --renders RENDERS --out REPORT
  python examples/evaluate_color_layers.py texture --assets ASSETS --scores REPORT/scores.json \
      --reference PREVIOUS/scores.json --renders RENDERS --out DETAIL
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import sha256_file
from studio_cameras import render_held
from studio_native import apply_appearance, verify_source
from performance.identity import _rows, correspondence_id
from evaluate_character_views import measure, nearest_copy, read_image


CONDITIONS = {"base": (), "head": ("head",), "body": ("body",), "both": ("head", "body")}


def save(data, path):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inputs(args):
    capture = json.loads(args.capture.read_bytes())
    placement = json.loads((args.baseline / "placement.json").read_bytes())
    if (placement["capture_sha256"] != sha256_file(args.capture)
            or placement["donors_used"] != capture["donors"] or len(capture["donors"]) != 4
            or placement["held"] != capture["held"] or not capture["held"]
            or set(capture["donors"]).intersection(capture["held"])):
        raise ValueError("Expected disjoint held cameras and the original four-view placement")
    return capture, placement


def render(args, out):
    import torch
    import gsplat

    capture, placement = inputs(args)
    record, _ = verify_source(args.source)
    if placement["field_sha256"] != record["files"]["field.npz"]["sha256"]:
        raise ValueError("The saved placement was rendered from a different field")
    with np.load(args.source / "rest.npz", allow_pickle=False) as data:
        rest = dict(data)
    with np.load(args.source / "field.npz", allow_pickle=False) as data:
        field = dict(data)
    # verify_source checks that integer IDs match the original LHM++ order
    # and the native, rest and anchor point appearances agree exactly.
    head = _rows(rest, "head", None)
    receipt = {"character_id": record["character_id"], "correspondence": correspondence_id(rest),
               "placement_sha256": sha256_file(args.baseline / "placement.json"),
               "field_sha256": placement["field_sha256"], "donors": capture["donors"],
               "held": capture["held"], "gpu": torch.cuda.get_device_name(),
               "torch": str(torch.__version__), "gsplat": gsplat.__version__,
               "layers": {}, "rendered": {}}
    edits = {}
    for key in ("head", "body"):
        path = getattr(args, key)
        edits[key] = path.read_bytes()
        with np.load(path, allow_pickle=False) as layer:
            if (layer["region"].item() != key or layer["correspondence"].item() != receipt["correspondence"]
                    or list(layer["view_ids"]) != capture["donors"] or np.any(layer["delta_xyz"])):
                raise ValueError(f"Unmatched, non-donor or non-color {key} layer")
            ids = layer["point_ids"]
            if not np.all(head[ids] == (key == "head")):
                raise ValueError(f"Out-of-region point IDs for {key}")
            changed = np.max(np.abs(field["shs"][ids, 0] - layer["rgb"]), axis=1) > 1e-6
            receipt["layers"][key] = {"sha256": hashlib.sha256(edits[key]).hexdigest(),
                                      "supported": len(ids), "changed_over_1e-6": int(changed.sum())}
    for label, keys in {**CONDITIONS, "head_matte": ()}.items():
        target = out / label
        target.mkdir()
        candidate = {**field, "shs": field["shs"].copy()}
        for key in keys:
            apply_appearance(candidate, record["character_id"], edits[key])
        if label == "head_matte":
            # White body and background, black head. 1 - RGB is projected head opacity.
            candidate["shs"][:] = (~head)[:, None, None]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "field.npz"
            np.savez(path, **candidate)
            rows = render_held(capture, placement, path, target)
        for camera, row in rows.items():
            expected = placement["rendered"][camera]
            if row["alpha_sha256"] != expected["alpha_sha256"]:
                raise ValueError(f"Changed alpha for {label} on {camera}")
            if label == "base" and row["rgb_sha256"] != expected["rgb_sha256"]:
                raise ValueError(f"Failed to reproduce baseline on {camera}")
        receipt["rendered"][label] = rows
    save(receipt, out / "render.json")


def region_scores(photo, predictions, mask):
    if not mask.any():
        raise ValueError("Empty scoring mask")
    target = photo[mask].astype(float)
    scores = {}
    for label in CONDITIONS:
        rgb = predictions[label][0][mask].astype(float)
        residual = rgb - target
        scores[label] = {"rgb_mae": float(np.abs(residual).mean()),
                         "mean_signed_rgb": residual.mean(axis=0).tolist()}
    for row in scores.values():
        row["mae_delta_vs_base"] = row["rgb_mae"] - scores["base"]["rgb_mae"]
    return {"pixels": int(mask.sum()), "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            "scores": scores}


def texture(args, out):
    """Secondary diagnostic of texture energy and residuals, on interior pixels only."""
    import cv2

    original = json.loads(args.scores.read_bytes())
    assets = json.loads(args.assets.read_bytes())
    reference = json.loads(args.reference.read_bytes())
    if (sha256_file(args.reference) != original["reference_sha256"]
            or sha256_file(args.assets) != reference["assets_sha256"]):
        raise ValueError("Asset manifest changed")
    report = {"scores_sha256": sha256_file(args.scores),
              "method": "Luma minus Gaussian blur, sigma 1 sensor pixel, kernel 5x5. "
                        "Only centers whose entire kernel is in the fixed region contribute.",
              "limitations": "Exploratory texture check after visual inspection. High-frequency energy can "
                             "reflect details, noise or artifacts. Residuals also penalize misalignment.",
              "held": {}}
    for camera, expected in original["held"].items():
        files = assets["held"][camera]
        path = args.assets.parent / files["photo"]
        if sha256_file(path) != reference["held"][camera]["photo_sha256"]:
            raise ValueError("Photograph changed")
        images = {"photo": read_image(path, "RGB")}
        ref = read_image(args.assets.parent / files["mask"], "L") >= 128
        for label, views in original["render"]["rendered"].items():
            rgb, alpha = (args.renders / label / f"{camera}-{k}.png" for k in ("rgb", "alpha"))
            if sha256_file(rgb) != views[camera]["rgb_sha256"] or sha256_file(alpha) != views[camera]["alpha_sha256"]:
                raise ValueError("Render changed")
            images[label] = read_image(rgb, "RGB")
        alpha = read_image(alpha, "L")
        whole = ref & (alpha >= 128)
        head = whole & (2*(255 - images.pop("head_matte")[..., 0].astype(np.int16)) >= alpha)
        high = {}
        for label, image in images.items():
            y = image @ np.array([.2126, .7152, .0722], dtype=np.float32)
            high[label] = y - cv2.GaussianBlur(y, (5, 5), 1.)
        results = report["held"][camera] = {}
        for name, mask in (("whole", whole), ("head", head), ("body", whole & ~head)):
            if hashlib.sha256(mask.tobytes()).hexdigest() != expected["regions"][name]["mask_sha256"]:
                raise ValueError("Region changed")
            valid = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            results[name] = {"pixels": int(valid.sum()),
                             "energy_mae": {k: float(np.abs(v[valid]).mean()) for k, v in high.items()},
                             "residual_mae": {k: float(np.abs((v - high["photo"])[valid]).mean())
                                              for k, v in high.items() if k != "photo"}}
    save(report, out / "detail.json")


def score(args, out):
    capture, placement = inputs(args)
    assets = json.loads(args.assets.read_bytes())
    ref = json.loads(args.reference.read_bytes())
    renders = json.loads((args.renders / "render.json").read_bytes())
    if (ref["capture_sha256"] != placement["capture_sha256"]
            or ref["assets_sha256"] != sha256_file(args.assets)
            or renders["placement_sha256"] != sha256_file(args.baseline / "placement.json")):
        raise ValueError("Reference, capture or placement differs")
    report = {"render": renders, "reference_sha256": sha256_file(args.reference),
              "metric": "8-bit sRGB mean absolute error over pixels and channels, lower is better",
              "masks": {"whole": "reference foreground AND baseline alpha >= 128",
                        "head": "whole AND head contributes at least half of rendered alpha",
                        "body": "whole minus head",
                        "control": "original shared foreground of photo, nearest, archive and baseline"},
              "gate": "Require lower error in each intended region and no whole-foreground regression on every held view.",
              "limitations": ["One capture and one pose. The held cameras were used in prior studies.",
                              "A projected head mask includes hair. RGB accuracy cannot establish identity, expression or albedo accuracy.",
                              "Donor IDs are checked against the supplied layer metadata, not independently traced to pixels.",
                              "This diagnostic does not modify or approve a character."],
              "credit": ref["credit"], "held": {}}
    width, height = 242, 258
    plate = Image.new("RGB", (5*width+28, 72 + len(capture["held"])*height + 32), "#f4f5f4")
    draw = ImageDraw.Draw(plate)
    font = ImageFont.truetype(args.font, 16) if args.font else ImageFont.load_default()
    small = ImageFont.truetype(args.font, 13) if args.font else ImageFont.load_default()
    draw.text((14, 8), "Held head views    /    RGB error on the same foreground pixels", font=font, fill="#162b39")
    for j, title in enumerate(("Held photograph", "Original color", "Head only", "Body only", "Both layers")):
        draw.text((14+j*width, 40), title, font=font, fill="#245457")
    for i, camera in enumerate(capture["held"]):
        expected = ref["held"][camera]
        files = assets["held"][camera]
        raw = args.assets.parent / files["photo"]
        photo = read_image(raw, "RGB")
        matte = read_image(args.assets.parent / files["mask"], "L") >= 128
        if (sha256_file(raw) != expected["photo_sha256"]
                or hashlib.sha256(matte.tobytes()).hexdigest() != expected["mask_sha256"]):
            raise ValueError("The held reference pixels changed")
        nearest, mask, _ = nearest_copy(capture, assets["donors"], camera, args.assets.parent)
        predictions = {"nearest": (nearest, mask)}
        for label, folder in [("archived", args.archive), ("current", args.baseline),
                              *((key, args.renders / key) for key in (*CONDITIONS, "head_matte"))]:
            rgb_path, alpha_path = (folder / f"{camera}-{k}.png" for k in ("rgb", "alpha"))
            if label in ("archived", "current"):
                hashes = expected["rgb_alpha_sha256"][label]
            else:
                row = renders["rendered"][label][camera]
                hashes = {k: row[k+"_sha256"] for k in ("rgb", "alpha")}
                current = expected["rgb_alpha_sha256"]["current"]
                if hashes["alpha"] != current["alpha"] or (label == "base" and hashes != current):
                    raise ValueError("Changed alpha or failed baseline reproduction")
            if sha256_file(rgb_path) != hashes["rgb"] or sha256_file(alpha_path) != hashes["alpha"]:
                raise ValueError(f"Changed rendered pixels for {label} on {camera}")
            alpha = read_image(alpha_path, "L")
            predictions[label] = (read_image(rgb_path, "RGB"), alpha >= 128)
        head_weight = 255 - predictions.pop("head_matte")[0][..., 0].astype(np.int16)
        control = measure(photo, matte, predictions)
        if control["common_pixels"] != expected["common_pixels"] or any(
                abs(control["scores"][k]["common_rgb_mae"] - v["common_rgb_mae"]) > 1e-8
                for k, v in expected["scores"].items()):
            raise ValueError("Failed to reproduce archived control scores")
        whole = matte & predictions["base"][1]
        head = whole & (2*head_weight >= alpha)
        masks = {"whole": whole, "head": head, "body": whole & ~head}
        results = {key: region_scores(photo, predictions, m) for key, m in masks.items()}
        report["held"][camera] = {"regions": results, "control": control}
        ys, xs = np.where(head)
        pad = round(.12*max(np.ptp(xs), np.ptp(ys)))
        box = (int(xs.min())-pad, int(ys.min())-pad, int(xs.max())+pad+1, int(ys.max())+pad+1)
        for j, label in enumerate(("photo", *CONDITIONS)):
            image = photo if not j else predictions[label][0]
            panel = ImageOps.pad(Image.fromarray(image).crop(box), (width-8, height-32),
                                 Image.Resampling.LANCZOS, color="white")
            x, y = 14 + j*width, 66 + i*height
            plate.paste(panel, (x, y))
            caption = camera if not j else f"Head MAE  {results['head']['scores'][label]['rgb_mae']:.3f}"
            draw.text((x, y+height-29), caption, font=small, fill="#162b39")
    report["passes_gate"] = {
        label: all(row["regions"]["whole"]["scores"][label]["mae_delta_vs_base"] <= 0
                   and all(row["regions"][k]["scores"][label]["mae_delta_vs_base"] < 0 for k in keys)
                   for row in report["held"].values()) for label, keys in CONDITIONS.items() if keys}
    draw.text((14, plate.height-23), ref["credit"], font=small, fill="#414e54")
    plate.save(out / "heads.png")
    save(report, out / "scores.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, extras in (("render", ("source", "head", "body")),
                         ("score", ("assets", "archive", "reference", "renders"))):
        command = commands.add_parser(name)
        for key in ("capture", "baseline", "out", *extras):
            command.add_argument("--" + key, required=True, type=Path)
        if name == "score":
            command.add_argument("--font")
    detail = commands.add_parser("texture")
    for key in ("assets", "scores", "reference", "renders", "out"):
        detail.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as staging:
        folder = Path(staging) / "result"
        folder.mkdir()
        {"render": render, "score": score, "texture": texture}[args.command](args, folder)
        folder.rename(args.out)
    print(args.out)
