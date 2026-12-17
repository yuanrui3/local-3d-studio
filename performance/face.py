"""Sparse facial controls on an SMPL-X-aligned Gaussian rest field.

The control names follow the subject's left and right. Deltas are expressed
in rest metres and the same [0, 1] RGB space as the PixelShuffle field.
"""
import math

import numpy as np


def face_frame(rest):
    """Return local head axes and metric landmarks from a single rest fit."""
    joints = np.asarray(rest["joints"], dtype=float)
    if joints.ndim != 2 or joints.shape[0] < 25 or joints.shape[1] != 3:
        raise ValueError("Expected SMPL-X joints in metres")
    left, right = joints[23:25]
    distance = np.linalg.norm(left - right)
    if not 0.035 <= distance <= 0.095:
        raise ValueError("Expected SMPL-X eyeball centres in metres")
    origin = (left + right) / 2
    x = (left - right) / distance
    z = np.cross(x, [0., 1., 0.])
    z /= np.linalg.norm(z)
    axes = np.stack([x, np.cross(z, x), z], axis=1)
    scale = distance / 0.0632
    # Prefer the fitted SMPL-X static landmarks. The metric fallback works
    # with older packages which store only the two eyeball pivots.
    if "face_landmarks" in rest:
        lm = (np.asarray(rest["face_landmarks"]) - origin) @ axes / scale
        if lm.shape != (51, 3) or not np.isfinite(lm).all():
            raise ValueError("Expected 51 finite static facial landmarks")
        mouth = (lm[45] + lm[49]) / 2
        corners = (lm[37], lm[31])
        eyes = (lm[25:31].mean(axis=0), lm[19:25].mean(axis=0))
    else:
        mouth = np.array([0., -.066, .033])
        corners = [np.array([s * .024, -.068, .023]) for s in (1, -1)]
        eyes = [np.array([s * .032, 0., .011]) for s in (1, -1)]
    return origin, axes, scale, mouth, corners, eyes


def build_face(rest):
    """Build independent, additive morph targets, indexed into this rest field."""
    origin, axes, scale, mouth, corners, eyes = face_frame(rest)
    local = (np.asarray(rest["xyz"]) - origin) @ axes / scale
    crop = ((np.abs(local[:, 0]) < .093) & (local[:, 1] > -.135)
            & (local[:, 1] < .061) & (local[:, 2] > -.039))
    ids = np.flatnonzero(crop).astype(np.int32)
    if not len(ids):
        raise ValueError("No visible facial samples around the SMPL-X eyes")
    x, y, z = local[ids].T
    rgb = np.asarray(rest["shs"]).reshape(-1, 3)[ids]
    targets = {}

    def smooth(t):
        u = np.clip(t, 0., 1.)
        return u * u * (3. - 2. * u)

    def support(cx, cy, width, height):
        # Compact support avoids changes to the scalp, ears and back of head.
        return np.maximum(1. - ((x - cx) / width) ** 2 - ((y - cy) / height) ** 2, 0.) ** 2

    def add(name, weight, movement, tint=None):
        delta = np.column_stack(np.broadcast_arrays(*movement, x)[:3])
        delta = (delta * (weight * scale)[:, None]) @ axes.T
        color = np.zeros_like(delta) if tint is None else weight[:, None] * tint
        keep = (np.max(np.abs(delta), axis=1) > 1e-7) | (np.max(np.abs(color), axis=1) > 1e-5)
        targets[name] = (ids[keep], delta[keep].astype("f4"), color[keep].astype("f4"))

    front = smooth((z + .018) / .024)
    mx, my, mz = mouth
    dx = x - mx
    # Follow the neutral lip seam out to each commissure.
    seam = my + np.clip(np.abs(dx) / .024, 0., 1.) ** 2 * (
        np.where(dx > 0., corners[0][1], corners[1][1]) - my)
    dy = y - seam
    lips = front * support(mx, my, .043, .024)
    lower = smooth((.0015 - dy) / .003)
    jaw = smooth((.020 - dy) / .048) * smooth((.080 - np.abs(dx)) / .04) * smooth((z + .036) / .050)
    jaw = jaw * (1 - lips) + lower * lips
    cavity = np.zeros(len(ids), dtype=bool)
    if "is_cavity" in rest:
        cavity = np.asarray(rest["is_cavity"]).reshape(-1)[ids].astype(bool)
    cavity |= (abs(dx) < .021) & (abs(dy) < .005) & (z < mz - .001) & (z > mz - .022)
    # Rotate around the mandibular hinge; blend lower-lip participation at the seam.
    hinge = (np.asarray(rest["joints"])[22] - origin) @ axes / scale
    cy, cz = y - hinge[1], z - hinge[2]
    angle = .31
    down = cy * (math.cos(angle) - 1.) - cz * math.sin(angle)
    back = cy * math.sin(angle) + cz * (math.cos(angle) - 1.)
    add("jawOpen", jaw, (0., down, back))
    add("jawLeft", jaw, (.006, 0., 0.))
    add("jawRight", jaw, (-.006, 0., 0.))
    add("jawForward", jaw, (0., 0., .008))
    add("mouthClose", lips, (0., np.where(dy < 0, .012, -.006), .002))
    add("mouthPucker", lips, (-.56 * dx, -.25 * dy, .012))
    add("mouthFunnel", lips, (-.30 * dx, .006 * np.tanh(dy / .002), .009))
    add("mouthRollLower", lips * lower, (0., .003, -.004))
    add("mouthRollUpper", lips * (1. - lower), (0., -.003, -.004))
    add("mouthShrugUpper", lips * (1. - lower), (0., .004, .002))
    add("mouthShrugLower", lips * lower, (0., .006, .002))
    add("mouthLeft", lips, (.012, 0., 0.))
    add("mouthRight", lips, (-.012, 0., 0.))
    # The captured pose may contain very few interior samples. Darken the
    # sub-surface revealed by opening the lips, leaving external skin intact.
    throat = smooth((mz - z - .011) / .009) * smooth((z + .115) / .03)
    inner = np.maximum(cavity, throat * smooth(1.7 - (dx / .021)**2 - ((dy + .012) / .019)**2))
    add("mouthInterior", inner, (0., -.001, -.002), np.array([.070, .015, .022]) - rgb)
    add("browInnerUp", front * support(0., .018, .049, .029), (0., .009, .001))
    add("cheekPuff", front * support(abs(mx) + .036, -.04, .032, .033)
        + front * support(mx - .036, -.04, .032, .033), (.005 * np.sign(x), 0., .012))
    add("faceTension", front * support(mx, my + .007, .065, .037),
        (.12 * dx, -.22 * dy, -.001))

    for side, sign, corner, eye in zip(("Left", "Right"), (1., -1.), corners, eyes):
        cx, cy, _ = corner
        ex, ey, ez = eye
        half = smooth((sign * dx + .005) / .010)
        commissure = front * support(cx, cy, .028, .025)
        add("mouthSmile" + side, commissure, (.008 * sign, .012, -.002))
        add("mouthFrown" + side, commissure, (0., -.009, 0.))
        add("mouthDimple" + side, commissure, (.004 * sign, .001, -.004))
        add("mouthStretch" + side, commissure, (.009 * sign, -.002, 0.))
        add("mouthUpperUp" + side, lips * half * (1. - lower), (0., .007, .002))
        add("mouthLowerDown" + side, lips * half * lower, (0., -.009, -.001))
        add("mouthPress" + side, lips * half, (0., -.48 * dy, -.002))
        add("noseSneer" + side, front * support(sign * .014, -.035, .021, .031), (0., .007, .002))
        add("cheekSquint" + side, front * support(sign * .039, -.019, .032, .027), (0., .006, .003))
        brow = front * support(ex, ey + .021, .033, .020)
        add("browDown" + side, brow, (-.003 * sign, -.007, 0.))
        add("browOuterUp" + side, front * support(ex + .012 * sign, ey + .020, .031, .022),
            (0., .010, 0.))

        u, v = x - ex, y - ey
        lens = smooth((z - ez + .013) / .012)
        lid = lens * smooth(1.8 - (u / .017) ** 2 - (v / .011) ** 2)
        # Compress the lid band toward slightly below its neutral midline.
        add("eyeBlink" + side, lid, (0., -v - .0017, .0007))
        add("eyeWide" + side, lid, (0., .0038 * np.tanh(v / .002), 0.))
        add("eyeSquint" + side, lid, (0., -.53 * v + .001, .0004))
        iris = lens * smooth(1.5 - (u / .0085) ** 2 - (v / .0065) ** 2)
        for direction, vx, vy in (("In", -.0045 * sign, 0.), ("Out", .0045 * sign, 0.),
                                   ("Up", 0., .003), ("Down", 0., -.003)):
            # First-order rotation of an iris tangent to a 12 mm eyeball.
            add("eyeLook" + direction + side, iris, (vx, vy, -(vx * u + vy * v) / .012))
    return targets


def deform_face(rest, targets, controls):
    """Apply a frame's weights from the same undeformed rest state every time."""
    xyz = np.asarray(rest["xyz"], dtype="f4").copy()
    rgb = np.asarray(rest["shs"], dtype="f4").reshape(-1, 3).copy()
    for name, amount in controls.items():
        if not math.isfinite(amount) or not 0 <= amount <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
        indices, movement, tint = targets[name]
        xyz[indices] += movement * amount
        rgb[indices] += tint * amount
    return xyz, rgb.clip(0., 1.)


def measured_controls(scores, targets, *, neutral=None, gain=None):
    """Map an ARKit dictionary or MediaPipe face_blendshapes[0] to a frame."""
    if not hasattr(scores, "items"):
        scores = {item.category_name: item.score for item in scores}
    neutral, gain = neutral or {}, gain or {}
    controls = {}
    for key, value in scores.items():
        if key not in targets:
            continue
        weight = (float(value) - float(neutral.get(key, 0))) * float(gain.get(key, 1))
        if not math.isfinite(weight):
            raise ValueError(f"Nonfinite measured weight for {key}")
        controls[key] = min(1., max(0., weight))
    if not controls:
        raise ValueError("No recognized facial controls in capture")
    return controls


def aperture(landmarks):
    """Inner lip gap as a fraction of outer eye span in the projected image."""
    points = np.asarray(landmarks, dtype=float)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 2:
        raise ValueError("Expected 468 or 478 pixel-coordinate MediaPipe facial landmarks")
    points = points[:, :2]
    eyes = points[263] - points[33]
    width2 = eyes @ eyes
    if not np.isfinite(points).all() or width2 < 1e-10:
        raise ValueError("Invalid face or coincident eye corners")
    # Project onto the image axis perpendicular to the eyes to remove roll.
    normal = np.array([-eyes[1], eyes[0]])
    return float(abs((points[14] - points[13]) @ normal) / width2)


def calibrated_jaw(gap, calibration):
    """Invert the avatar's measured rendered opening response.

    The samples are (jaw weight, inter-eye-normalized rendered gap). Use a
    frontal jaw-only sweep of the destination character in a fixed camera.
    """
    samples = np.asarray(calibration, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 2 or len(samples) < 2:
        raise ValueError("Supply at least two calibrated jaw weights and rendered gaps")
    weights, rendered = samples.T
    if (not np.isfinite(samples).all() or not math.isfinite(gap) or gap < 0
            or weights[0] != 0 or weights[-1] != 1 or np.any(np.diff(weights) <= 0)
            or np.any(rendered < 0)):
        raise ValueError("Expected increasing weights from 0 to 1 and finite, nonnegative gaps")
    # Drop downward excursions and repeated measurements from detector noise.
    keep = np.r_[True, np.diff(np.maximum.accumulate(rendered)) > 0]
    if keep.sum() < 2:
        raise ValueError("The calibrated rig did not produce a measurable opening")
    return float(np.interp(gap, rendered[keep], weights[keep]))


def capture_frame(result, image_wh, targets, *, neutral_gap=0., full_gap=.27, neutral=None, calibration=None):
    """Read a single unmirrored MediaPipe result with metric mouth calibration.

    Both gap parameters are dimensionless. Estimate them on the driving
    performer's separate neutral and open-mouth calibration samples.
    """
    if len(result.face_landmarks) != 1 or len(result.face_blendshapes) != 1:
        raise ValueError("Select one face and request MediaPipe blendshape output")
    dimensions = np.asarray(image_wh, dtype=float)
    if dimensions.shape != (2,) or not np.isfinite(dimensions).all() or np.min(dimensions) <= 0:
        raise ValueError("Expected positive image width and height")
    if not math.isfinite(full_gap) or not 0 <= neutral_gap < full_gap:
        raise ValueError("Open-mouth calibration must exceed neutral")
    xy = np.array([(p.x, p.y) for p in result.face_landmarks[0]]) * dimensions
    controls = measured_controls(result.face_blendshapes[0], targets, neutral=neutral)
    gap = aperture(xy)
    if calibration is not None:
        controls["jawOpen"] = calibrated_jaw(gap, calibration)
    else:
        controls["jawOpen"] = float(np.clip((gap - neutral_gap) / (full_gap - neutral_gap), 0., 1.))
    controls["mouthInterior"] = min(1., 3. * controls["jawOpen"])
    return controls
