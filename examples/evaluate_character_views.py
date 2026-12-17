"""Compare held photographs with a calibrated 2D copy and two registered 3D fits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import sha256_file
from studio_cameras import camera_ids, intrinsics, sensor_map
from studio_native import verify_source


def bearing(spec, center):
    camera = -np.asarray(spec["R"]).T @ spec["t"]
    delta = camera - center
    return delta / np.linalg.norm(delta)


def camera_point(spec, center):
    xyz = np.asarray(spec["R"]) @ center + spec["t"]
    if xyz[2] <= 0:
        raise ValueError("The provided center must be in front of every camera")
    return xyz[:2] / xyz[2], xyz[2]


def nearest_copy(capture, donors, target_id, base):
    """Move and resize the nearest upright donor using calibration and a shared 3D center."""
    cameras = capture["cameras"]
    target = cameras[target_id]
    center = np.asarray(capture["capture_center"])
    direction = bearing(target, center)
    similarity = {k: float(bearing(cameras[k], center) @ direction) for k in capture["donors"]}
    name = max(similarity, key=similarity.get)
    src = donors[name]
    donor_file = base / src["cutout"]
    with Image.open(donor_file) as image:
        if image.mode != "RGBA":
            raise ValueError("Donor cutouts must be rectified RGBA images")
        rgba = np.asarray(image)
    k = intrinsics(src["K"])
    donor_uv, donor_z = camera_point(cameras[name], center)
    target_uv, target_z = camera_point(target, center)
    kt, grid, _, _ = sensor_map(target)
    invalid = grid[..., 0] < 0
    # Undo the render buffer's half-pixel convention before mapping into
    # the rectified donor. The photographed person stays fronto-parallel.
    uv = (grid - kt[:2, 2] + .5) / np.diag(kt)[:2]
    src_uv = donor_uv + (uv - target_uv) * (target_z / donor_z)
    mapping = (src_uv * np.diag(k)[:2] + k[:2, 2]).astype("f4")
    mapping[invalid] = -10
    alpha = rgba[..., 3:4] / 255.
    white = np.rint(rgba[..., :3] * alpha + 255 * (1 - alpha)).astype("uint8")
    rgb = cv2.remap(white, mapping, None, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    mask = cv2.remap(rgba[..., 3], mapping, None, cv2.INTER_LINEAR) >= 128
    return rgb, mask, {"camera": name, "separation_degrees": float(np.degrees(np.arccos(
        np.clip(similarity[name], -1, 1)))), "cutout_sha256": sha256_file(donor_file)}


def read_image(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def foreground_center(mask):
    y, x = np.where(mask)
    return np.array([x.mean(), y.mean()])


def measure(photo, ref, predictions):
    common = np.logical_and.reduce([ref, *(mask for _, mask in predictions.values())])
    union = np.logical_or.reduce([ref, *(mask for _, mask in predictions.values())])
    if common.sum() < 1:
        raise ValueError("No foreground is shared by the reference and all methods")
    target = np.where(ref[union, None], photo[union], 255).astype(np.float32)
    reference_center = foreground_center(ref)
    results = {}
    for label, (rgb, mask) in predictions.items():
        residual = rgb[common].astype(float) - photo[common]
        luma = residual @ np.array([.2126, .7152, .0722])
        bias = float(luma.mean())
        pred = np.where(mask[union, None], rgb[union], 255)
        results[label] = {
            "iou": float((ref & mask).sum() / (ref | mask).sum()),
            "center_delta_xy_px": (foreground_center(mask) - reference_center).tolist(),
            "common_rgb_mae": float(np.abs(residual).mean()),
            "union_rgb_mae": float(np.abs(pred - target).mean()),
            "signed_luma_bias": bias, "centered_luma_mae": float(np.abs(luma - bias).mean()),
        }
    y, x = np.where(union)
    h, w = union.shape
    pad = round(.05 * max(np.ptp(x), np.ptp(y)))
    box = [max(0, int(x.min())-pad), max(0, int(y.min())-pad),
           min(w, int(x.max())+pad+1), min(h, int(y.max())+pad+1)]
    return {"common_pixels": int(common.sum()), "union_pixels": int(union.sum()),
            "reference_pixels": int(ref.sum()), "display_crop_xyxy": box, "scores": results}


def mirror_study(paths, capture, capture_hash):
    """Require the same donor pose, anchor image, placement and held cameras."""
    control = None
    provenance, renders = {}, {}
    for name, measured, synthetic, source, views in zip(
            ("one", "mirror", "four"), (1, 1, 4), (0, 1, 0), paths[::2], paths[1::2]):
        record, _ = verify_source(source)
        manifest = json.loads((source / "manifest.json").read_bytes())
        placement = json.loads((views / "placement.json").read_bytes())
        if (record.get("measured_view_count", 4) != measured
                or record.get("synthetic_view_count", 0) != synthetic
                or placement["capture_sha256"] != capture_hash
                or placement["donors_used"] != capture["donors"] or len(capture["donors"]) != 4
                or placement["held"] != capture["held"]
                or placement["field_sha256"] != manifest["artifact"]["sha256"]):
            raise ValueError(f"Unexpected appearance or placement inputs for {name}")
        shared = (manifest["images"][0], manifest["anchor_pose"], placement["w2c_local"])
        if control is not None and control != shared:
            raise ValueError("Mirror experiment requires the same first image, pose and camera transforms")
        control = shared
        for camera in capture["held"]:
            for kind in ("rgb", "alpha"):
                if sha256_file(views / f"{camera}-{kind}.png") != placement["rendered"][camera][kind + "_sha256"]:
                    raise ValueError(f"Changed {camera} output for {name}")
        provenance[name] = {"character_id": record["character_id"], "model_id": record["model_id"],
                            "measured": measured, "synthetic": synthetic, "inputs": manifest["images"],
                            "anchor_pose": manifest["anchor_pose"], "field_sha256": placement["field_sha256"],
                            "placement_sha256": sha256_file(views / "placement.json")}
        renders[name] = views
    return renders, provenance


def evaluate(args, out):
    capture = json.loads(args.capture.read_bytes())
    assets = json.loads(args.assets.read_bytes())
    camera_ids(capture["held"] + capture["donors"])
    if any(set(assets[key]) != set(capture[key]) for key in ("donors", "held")):
        raise ValueError("Asset roster differs from the camera split")
    report = {"capture_sha256": sha256_file(args.capture), "assets_sha256": sha256_file(args.assets),
              "method": "nearest upright donor with center-and-scale transfer from calibrated pelvis depth",
              "channels": "8-bit sRGB, luma = 0.2126 R + 0.7152 G + 0.0722 B",
              "reference": args.mask_source, "credit": args.credit, "held": {}}
    columns = ("Held photograph", "Nearest 2D donor", args.archive_label, args.current_label)
    renders = {"archived": args.archive, "current": args.current}
    if args.mirror_study:
        columns = ("Held photograph", "1 measured", "1 measured + mirror", "4 measured")
        report["method"] = "measured vs horizontal reflection control at fixed four-donor placement"
        renders, report["conditions"] = mirror_study(args.mirror_study, capture, report["capture_sha256"])
    report["columns"] = columns
    # Split and nearest source are determined entirely by the rig and donors.
    width, height = 300, 450
    plate = Image.new("RGB", (width * 4 + 48, 95 + (height + 42) * len(capture["held"])), "#f5f6f4")
    draw = ImageDraw.Draw(plate)
    font = ImageFont.truetype(args.font, 18) if args.font else ImageFont.load_default()
    small = ImageFont.truetype(args.font, 14) if args.font else ImageFont.load_default()
    draw.text((16, 10), args.title, font=font, fill="#192d37")
    for j, name in enumerate(columns):
        draw.text((15 + j * (width + 6), 42), name, font=font, fill="#1a5155")
    for i, cam in enumerate(capture["held"]):
        predictions, donor = {}, None
        if not args.mirror_study:
            nearest, mask, donor = nearest_copy(capture, assets["donors"], cam, args.assets.parent)
            predictions["nearest"] = (nearest, mask)
        hashes = {}
        for label, directory in renders.items():
            rgb_path = directory / f"{cam}-rgb.png"
            alpha_path = directory / f"{cam}-alpha.png"
            predictions[label] = read_image(rgb_path, "RGB"), read_image(alpha_path, "L") >= 128
            hashes[label] = {"rgb": sha256_file(rgb_path), "alpha": sha256_file(alpha_path)}
        refs = assets["held"][cam]
        photo_path, mask_path = (args.assets.parent / refs[k] for k in ("photo", "mask"))
        photo, ref = read_image(photo_path, "RGB"), read_image(mask_path, "L") >= 128
        if any(rgb.shape != photo.shape or alpha.shape != ref.shape for rgb, alpha in predictions.values()):
            raise ValueError("Expected all rasters in the same sensor coordinates")
        row = measure(photo, ref, predictions)
        row.update(donor=donor, rgb_alpha_sha256=hashes, photo_sha256=sha256_file(photo_path),
                   mask_sha256=hashlib.sha256(ref.tobytes()).hexdigest())
        report["held"][cam] = row
        top = 70 + i * (height + 42)
        display = [photo, *(image for image, _ in predictions.values())]
        labels = [f"Camera {cam}"] + [f"IoU {scores['iou']:.3f}    RGB MAE {scores['common_rgb_mae']:.2f}"
                                      for scores in row["scores"].values()]
        for j, (raster, label) in enumerate(zip(display, labels)):
            crop = Image.fromarray(raster).crop(row["display_crop_xyxy"])
            panel = ImageOps.pad(crop, (width, height), Image.Resampling.LANCZOS, color="white")
            left = 14 + j * (width + 6)
            plate.paste(panel, (left, top))
            draw.text((left, top + height + 4), label, font=small, fill="#182c37")
    draw.text((15, plate.height - 22), args.credit, font=small, fill="#43535b")
    plate.save(out / "comparison.jpg", quality=94, subsampling=0)
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "assets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("archive", "current"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--archive-label", default="Archived four-view fit")
    parser.add_argument("--current-label", default="New canonical fit")
    parser.add_argument("--mirror-study", nargs=6, type=Path, metavar="DIR",
                        help="Three source/render directory pairs in order: one, one plus mirror, four")
    parser.add_argument("--font", help="Path to a TrueType font for the comparison plate")
    parser.add_argument("--title", required=True)
    parser.add_argument("--mask-source", required=True)
    parser.add_argument("--credit", required=True)
    args = parser.parse_args()
    if args.mirror_study and (args.archive or args.current):
        parser.error("Use the mirror study separately from --archive and --current")
    if not args.mirror_study and not (args.archive and args.current):
        parser.error("Supply both --archive and --current, or use --mirror-study")
    if args.out.exists():
        parser.error("Choose a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        subdir = Path(tmp) / "measurements"
        subdir.mkdir()
        evaluate(args, subdir)
        subdir.rename(args.out)
