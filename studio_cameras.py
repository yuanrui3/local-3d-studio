"""Place a posed Gaussian field from donor joints and render calibrated cameras."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy.optimize import least_squares


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array(value, shape, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numbers with shape {shape}")
    return result


def intrinsics(value):
    k = array(value, (3, 3), "K")
    if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] or k[1, 0]:
        raise ValueError("Use a zero-skew OpenCV pinhole calibration with positive focal lengths")
    return k


def camera_ids(names):
    if not isinstance(names, list) or not names or any(
        not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in names
    ) or len({name.casefold() for name in names}) != len(names):
        raise ValueError("Use distinct camera IDs containing letters, digits, underscores or hyphens")
    return names


def pelvis_center(observations, cameras):
    # Closest point to the four back-projected donor pelvis rays, in rig units.
    system = np.zeros((3, 3))
    target = np.zeros(3)
    for name, k, xy, weight in observations:
        if np.any(weight[6:8] == 0):
            raise ValueError(f"{name}: supply capture_center when either hip is occluded")
        r, t = cameras[name]
        pelvis = (xy[6] + xy[7]) / 2
        ray = r.T @ np.linalg.solve(k, [*pelvis, 1])
        ray /= np.linalg.norm(ray)
        projection = np.eye(3) - np.outer(ray, ray)
        system += projection
        target += projection @ (-r.T @ t)
    if np.linalg.cond(system) > 1e8:
        raise ValueError("Pelvis rays do not triangulate a stable center; supply capture_center")
    return np.linalg.solve(system, target)


def place(capture, sources):
    if capture.get("schema") != "local-3d-studio/cameras-v1":
        raise ValueError("Expected local-3d-studio/cameras-v1")
    donors = camera_ids(capture["donors"])
    held = camera_ids(capture["held"])
    camera_ids(donors + held)
    if len(donors) not in (1, 4) or (sources == "four" and len(donors) != 4):
        raise ValueError("Supply one anchor or four ordered donors for the selected placement")
    if set(capture["observations"]) != set(donors) or set(capture["cameras"]) != set(donors + held):
        raise ValueError("Supply camera calibration for the full split and joint observations for donors only")

    cameras = {}
    for name, spec in capture["cameras"].items():
        r = array(spec["R"], (3, 3), "R")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(r), 1, atol=1e-4):
            raise ValueError(f"{name}: expected a proper world-to-camera rotation")
        cameras[name] = (r, array(spec["t"], (3,), "t"))

    selected = donors[:1] if sources == "one" else donors
    anchor_r, anchor_t = cameras[donors[0]]
    anchor_center = -anchor_r.T @ anchor_t
    joints = array(capture["anchor_body_joints"], (12, 3), "anchor_body_joints")
    root_z = float(capture["anchor_root_depth"])
    if not np.isfinite(root_z) or root_z <= 0:
        raise ValueError("The anchor root must be in front of its camera")

    observations = []
    for name in selected:
        obs = capture["observations"][name]
        xy = array(obs["xy"], (12, 2), "xy")
        conf = np.clip(array(obs["confidence"], (12,), "confidence"), 0, 1)
        if not conf.any():
            raise ValueError(f"No visible donor joints in {name}")
        observations.append((name, intrinsics(obs["K"]), xy, np.sqrt(conf[:, None])))

    if "capture_center" in capture:
        center = array(capture["capture_center"], (3,), "capture_center")
        center_source = "provided"
    elif len(selected) == 4:
        center = pelvis_center(observations, cameras)
        center_source = "four_donor_pelvis_rays"
    else:
        raise ValueError("One-view placement needs an explicit capture_center in world coordinates")
    initial_scale = float((anchor_r @ center + anchor_t)[2] / root_z)
    if initial_scale <= 0:
        raise ValueError("The capture center must be in front of the anchor camera")

    def transform(params):
        scale = initial_scale * np.exp(params[0])
        translation = anchor_center + params[1:] * initial_scale
        return scale * (joints @ anchor_r) + translation, scale, translation

    def pixel_error(world, name, k, xy):
        r, t = cameras[name]
        projected = (world @ r.T + t) @ k.T
        return projected[:, :2] / np.maximum(1e-5, projected[:, 2:3]) - xy

    def residuals(params):
        world, _, _ = transform(params)
        errors = [(pixel_error(world, name, k, xy) * weight).ravel() for name, k, xy, weight in observations]
        return np.concatenate([*errors, [params[0] * 8], params[1:] * 4])

    solution = least_squares(residuals, np.zeros(4), bounds=([-.8, -2, -2, -2], [.8, 2, 2, 2]),
                             loss="soft_l1", f_scale=3)
    if not solution.success:
        raise RuntimeError(f"Placement did not converge: {solution.message}")
    world, scale, translation = transform(solution.x)
    matrices = {}
    for name in selected + held:
        r, t = cameras[name]
        matrix = np.eye(4)
        matrix[:3, :3] = r @ anchor_r.T
        matrix[:3, 3] = (r @ translation + t) / scale
        matrices[name] = matrix.tolist()
    return {
        "donors_used": selected, "held": held, "capture_center": center.tolist(), "center_source": center_source,
        "stage_init_scale": initial_scale, "unit_scale": scale,
        "world_translation": translation.tolist(), "w2c_local": matrices,
        "source_joint_mae_px": {name: float(np.linalg.norm(pixel_error(world, name, k, xy), axis=1).mean())
                                for name, k, xy, _ in observations},
    }


def sensor_map(spec):
    import cv2

    k = intrinsics(spec["K"])
    coeff = array(spec["D"], (5,), "D")
    width, height = spec["sensor_wh"]
    if any(type(size) is not int or size <= 0 for size in (width, height)):
        raise ValueError("sensor_wh must contain positive integer pixel dimensions")
    y, x = np.indices((height, width), dtype=np.float32)
    grid = np.stack([x, y], axis=-1)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 1e-8)
    undistorted = cv2.undistortPointsIter(grid.reshape(-1, 1, 2), k, coeff, None, k, criteria).reshape(grid.shape)
    focal = np.diag(k)[:2]
    ray = (undistorted - k[:2, 2]) / focal
    r2 = (ray * ray).sum(axis=2)
    k1, k2, p1, p2, k3 = coeff
    roots = np.roots([7 * k3, 5 * k2, 3 * k1, 1.])
    monotone_limit = min((r.real for r in roots if abs(r.imag) < 1e-7 and r.real > 0), default=np.inf)
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    x, y = ray[:, :, 0], ray[:, :, 1]
    corrected = np.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                          y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], axis=-1) * focal + k[:2, 2]
    valid = (r2 < monotone_limit) & (np.linalg.norm(corrected - grid, axis=2) <= .35)
    if not valid.any():
        raise ValueError("Calibration has no invertible sensor pixels")
    lo = np.floor(undistorted[valid].min(0)).astype(int) - 2
    hi = np.ceil(undistorted[valid].max(0)).astype(int) + 2
    render_k = k.copy()
    render_k[:2, 2] += .5 - lo
    sampling_map = np.ascontiguousarray(undistorted - lo, dtype=np.float32)
    sampling_map[~valid] = -10
    return render_k, sampling_map, (hi - lo + 1).tolist(), float(valid.mean())


def render_held(capture, placement, field, output):
    import cv2
    from PIL import Image
    import torch
    from gsplat import rasterization

    if not torch.cuda.is_available():
        raise RuntimeError("Rendering needs a CUDA-enabled PyTorch and gsplat installation")
    def tensor(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.float32)

    with np.load(field, allow_pickle=False) as archive:
        count = len(archive["xyz"])
        if count == 0:
            raise ValueError("The Gaussian field is empty")
        shapes = {"xyz": (count, 3), "rotation": (count, 4), "scaling": (count, 3),
                  "opacity": (count, 1), "shs": (count, 1, 3)}
        tensors = {}
        for key, shape in shapes.items():
            data = archive[key]
            if data.shape != shape or not np.isfinite(data).all():
                raise ValueError(f"Expected field.{key} with {shape} finite entries")
            tensors[key] = tensor(data)
    rendered = {}
    with torch.inference_mode():
        for name in placement["held"]:
            spec = capture["cameras"][name]
            k, mapping, wh, valid = sensor_map(spec)
            # Match the float32 camera-to-world round trip of the native LHM++ renderer.
            view = torch.linalg.inv(torch.linalg.inv(tensor(placement["w2c_local"][name])))
            rgb, alpha, _ = rasterization(
                means=tensors["xyz"], quats=tensors["rotation"], scales=tensors["scaling"],
                opacities=tensors["opacity"][:, 0], colors=tensors["shs"][:, 0],
                viewmats=view.contiguous()[None], Ks=tensor(k)[None], width=wh[0], height=wh[1],
                near_plane=.01, far_plane=100., eps2d=.3, render_mode="RGB",
                backgrounds=torch.ones((1, 3), device="cuda"), camera_model="pinhole",
            )
            record = {"sensor_wh": spec["sensor_wh"], "pinhole_wh": wh, "valid_lens_fraction": valid}
            for tag, pixels, border in (("rgb", rgb[0], (255, 255, 255)), ("alpha", alpha[0, :, :, 0], 0)):
                image = pixels.cpu().numpy()
                if not np.isfinite(image).all():
                    raise ValueError(f"{name}: nonfinite rendered {tag}")
                encoded = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
                result = cv2.remap(encoded, mapping, None, cv2.INTER_LINEAR, borderValue=border)
                path = output / f"{name}-{tag}.png"
                Image.fromarray(result).save(path)
                record[f"{tag}_sha256"] = sha256(path)
            rendered[name] = record
    return rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path, help="Prepared cameras-v1 JSON with donor joints")
    parser.add_argument("--sources", choices=["one", "four"], default="four", help="Donors used for placement")
    parser.add_argument("--field", type=Path, help="Optionally render this posed field.npz on the held cameras")
    parser.add_argument("--out", required=True, type=Path, help="New directory for the receipt and rendered PNGs")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must name a new directory")
    capture_bytes = args.capture.read_bytes()
    capture = json.loads(capture_bytes)
    result = place(capture, args.sources)
    result["schema"] = "local-3d-studio/placement-v1"
    result["capture_sha256"] = hashlib.sha256(capture_bytes).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as staging:
        output = Path(staging) / "result"
        output.mkdir()
        if args.field:
            result["field_sha256"] = sha256(args.field)
            result["rendered"] = render_held(capture, result, args.field, output)
        (output / "placement.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        output.rename(args.out)
    print(args.out / "placement.json")


if __name__ == "__main__":
    main()
