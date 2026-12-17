"""Incremental, correspondence-checked appearance and rest-shape updates."""
import hashlib

import numpy as np


def _field_hash(rest):
    digest = hashlib.sha256()
    for key in ("xyz", "shs", "opacity", "rotation", "scaling", "point_ids"):
        if key in rest:
            array = np.ascontiguousarray(rest[key])
            digest.update(f"{key}:{array.dtype.str}:{array.shape}".encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def correspondence_id(rest):
    """Fingerprint a realized rest field, retaining identity across approved layers."""
    current = _field_hash(rest)
    if "_base_correspondence" not in rest:
        return current
    if current != str(rest["_layer_result"]):
        raise ValueError("The layered field was reordered or changed outside the layer pipeline")
    return str(rest["_base_correspondence"])


def _rows(rest, region, selected):
    count = len(rest["xyz"])
    if selected is not None:
        mask = np.asarray(selected)
        if mask.shape != (count,) or mask.dtype != bool:
            raise ValueError("Use a Boolean canonical point mask for custom regions")
        return mask
    if region == "all":
        return np.ones(count, dtype=bool)
    if region == "head":
        pivot = np.asarray(rest["joints"])[23:25].mean(axis=0)
        xyz = np.asarray(rest["xyz"]) - pivot
        return (xyz[:, 1] > -.12) & (np.abs(xyz[:, 0]) < .15) & (np.abs(xyz[:, 2]) < .26)
    if region == "body":
        return ~_rows(rest, "head", None)
    raise ValueError("Supply a point mask for a garment or other custom region")


def project_photo(rest, posed_xyz, image, K, world_to_camera, *, mask, view_id,
                  region="head", selected=None, depth=None, tolerance=.004):
    """Sample one lens-corrected view in its fitted pose and expression.

    Camera units must be metres, axes are OpenCV, and the matte must exclude
    all occluders. The registered surface depth, if supplied, uses camera Z.
    """
    xyz = np.asarray(posed_xyz, dtype=float)
    k = np.asarray(K, dtype=float)
    pose = np.asarray(world_to_camera, dtype=float)
    image = np.asarray(image)
    mask = np.asarray(mask)
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or mask.shape != image.shape[:2] or mask.dtype != bool):
        raise ValueError("Expected an RGB uint8 image and a matching Boolean matte")
    if (xyz.shape != rest["xyz"].shape or k.shape != (3, 3) or pose.shape != (4, 4)
            or not all(np.isfinite(a).all() for a in (xyz, k, pose)) or not 0 < tolerance < .10
            or not isinstance(view_id, str) or not view_id):
        raise ValueError("Invalid pose, intrinsics, point correspondence, view ID or depth tolerance")
    camera = xyz @ pose[:3, :3].T + pose[:3, 3]
    uvw = camera @ k.T
    h, w = mask.shape
    valid = (camera[:, 2] > 0.) & (uvw[:, 2] > 1e-7) & (rest["opacity"].reshape(-1) > .1)
    points = np.flatnonzero(valid)
    u, v = np.rint(uvw[points, :2] / uvw[points, 2:]).astype(np.int64).T
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v, points = u[inside], v[inside], points[inside]
    z = camera[points, 2]
    # Resolve visibility against the *whole* subject before selecting a head
    # region. An arm in front of the face must still occlude its samples.
    nearest = np.full((h, w), np.inf, dtype=np.float32)
    np.minimum.at(nearest, (v, u), z)
    use = mask[v, u] & (z <= nearest[v, u] + tolerance)
    if depth is not None:
        if np.shape(depth) != (h, w):
            raise ValueError("Depth must match the corrected RGB image")
        reference = np.asarray(depth)[v, u]
        use &= (reference > 0) & (np.abs(z - reference) <= tolerance)
    use &= _rows(rest, region, selected)[points]
    ids = points[use]
    measured = image[v[use], u[use]].astype(float) / 255.
    base = rest["shs"].reshape(-1, 3)[ids]
    # Robust exposure / white balance from nonsaturated common samples.
    gray = ((base > .04) & (base < .94) & (measured > .04) & (measured < .94)).all(axis=1)
    gain = np.ones(3)
    if np.count_nonzero(gray) >= 30:
        gain = np.clip(np.median(measured[gray] / base[gray], axis=0), .67, 1.5)
    return {"view_id": view_id, "correspondence": correspondence_id(rest),
            "region": region, "point_ids": ids, "rgb": np.clip(measured / gain, 0., 1.),
            "gain": gain, "pixels": np.column_stack([u[use], v[use]])}


def _indices(values, n):
    ids = np.asarray(values)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or np.any(ids < 0) or np.any(ids >= n)):
        raise ValueError("Expected unique point IDs within this canonical field")
    return ids


def refine(rest, observations, *, character_id, min_views=2, max_change=.08,
           protect=None, max_displacement=.004):
    """Build an auditable sparse layer from observations of one realized field.

    Optionally attach `neutral_xyz` to each observation. These correspondences
    must already be expressed in the unmoving rest frame, with expression removed.
    """
    obs = list(observations)
    if not obs or min_views < 1 or not 0 <= max_change <= 1 or not 0 <= max_displacement <= .05:
        raise ValueError("Invalid refinement controls or empty observation set")
    if len({row["view_id"] for row in obs}) != len(obs):
        raise ValueError("Repeated views cannot independently support a correction")
    key = correspondence_id(rest)
    region = obs[0]["region"]
    n = len(rest["xyz"])
    base = rest["shs"].reshape(-1, 3)
    ids, colors, displacements = [], [], []
    for row in obs:
        if row["correspondence"] != key or row["region"] != region:
            raise ValueError("Mismatched realized field or region")
        index = _indices(row["point_ids"], n)
        rgb = np.asarray(row["rgb"], dtype=float)
        if rgb.shape != (len(index), 3) or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)):
            raise ValueError("Invalid observed RGB")
        delta = np.full_like(rgb, np.nan)
        if "neutral_xyz" in row:
            neutral = np.asarray(row["neutral_xyz"], dtype=float)
            if neutral.shape != rgb.shape or not np.isfinite(neutral).all():
                raise ValueError("Expected finite neutral 3D correspondences")
            delta = neutral - rest["xyz"][index]
        ids.append(index)
        colors.append(rgb)
        displacements.append(delta)
    ix = np.concatenate(ids)
    order = np.argsort(ix, kind="stable")
    points, starts, counts = np.unique(ix[order], return_index=True, return_counts=True)
    valid = counts >= min_views
    if protect is not None:
        valid &= ~_rows(rest, region, protect)[points]
    points, starts, counts = points[valid], starts[valid], counts[valid]
    if not len(points):
        raise ValueError("No unprotected observations meet the requested support")
    rgb = np.concatenate(colors)[order]
    delta = np.concatenate(displacements)[order]
    result = base[points].copy()
    movement = np.zeros((len(points), 3), dtype=np.float32)
    for size in np.unique(counts):
        rows = counts == size
        samples = starts[rows, None] + np.arange(size)
        # Keep the measured detail of a single medoid, never average different
        # eyes or hair strands into a color that no camera observed.
        captured = rgb[samples]
        med = np.median(captured, axis=1, keepdims=True)
        distance = np.linalg.norm(captured - med, axis=2)
        chosen = np.argmin(distance, axis=1)
        color = captured[np.arange(len(chosen)), chosen]
        source = result[rows]
        consistent = np.count_nonzero(distance < .14, axis=1) >= min_views
        result[rows] = source + np.clip(color - source, -max_change, max_change) * consistent[:, None]
        supported = np.isfinite(delta[samples]).all(axis=(1, 2)) & (size >= max(min_views, 2))
        if supported.any():
            differences = delta[samples[supported]]
            centers = np.median(differences, axis=1)
            spread = np.max(np.linalg.norm(differences - centers[:, None], axis=2), axis=1)
            norm = np.linalg.norm(centers, axis=1)
            scale = np.minimum(1., max_displacement / np.maximum(norm, 1e-12))
            movement[np.flatnonzero(rows)[supported]] = centers * (scale * (spread <= .004))[:, None]
    return {"character_id": str(character_id), "correspondence": key, "region": region,
            "point_ids": points.astype("i4"), "support": counts, "rgb": result.astype("f4"),
            "delta_xyz": movement, "view_ids": np.array([row["view_id"] for row in obs])}


def apply_layer(rest, layer):
    """Return a new calibrated rest field and leave the approved base untouched."""
    key = correspondence_id(rest)
    if str(layer["correspondence"]) != key:
        raise ValueError("Layer was authored on a different realized field")
    index = _indices(layer["point_ids"], len(rest["xyz"]))
    colors, delta = np.asarray(layer["rgb"]), np.asarray(layer["delta_xyz"])
    if (colors.shape != (len(index), 3) or delta.shape != colors.shape
            or not np.isfinite(delta).all() or not np.isfinite(colors).all()
            or np.any((colors < 0.) | (colors > 1.))):
        raise ValueError("Invalid layer dimensions, displacement or colors")
    out = dict(rest)
    out["shs"] = rest["shs"].copy()
    out["xyz"] = rest["xyz"].copy()
    out["shs"].reshape(-1, 3)[index] = colors
    out["xyz"][index] += delta
    out["_base_correspondence"] = key
    out["_layer_result"] = _field_hash(out)
    return out
