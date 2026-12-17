"""SMPL-X motion in metres, Y up, facing +Z. Rotations are local rotation vectors."""
from math import cos, pi, sin

import numpy as np


JOINT_NAMES = [
    "pelvis", "leftHip", "rightHip", "spine1", "leftKnee", "rightKnee", "spine2",
    "leftAnkle", "rightAnkle", "chest", "leftFoot", "rightFoot", "neck",
    "leftCollar", "rightCollar", "head", "leftShoulder", "rightShoulder",
    "leftElbow", "rightElbow", "leftWrist", "rightWrist", "jaw", "leftEye", "rightEye",
] + [f"{side}{digit}{segment}" for side in ("left", "right")
     for digit in ("Index", "Middle", "Pinky", "Ring", "Thumb") for segment in range(1, 4)]

# An ankle or wrist socket is the controlled endpoint. A local marker can represent
# the sole, palm, fingertip, or an engine's grip attachment relative to the socket.
CHAINS = {"leftFoot": (1, 4, 7), "rightFoot": (2, 5, 8),
          "leftHand": (16, 18, 20), "rightHand": (17, 19, 21)}
LIMIT_DEGREES = {1: 125, 2: 125, 3: 38, 4: 155, 5: 155, 6: 38, 7: 65, 8: 65,
                 9: 42, 12: 55, 13: 38, 14: 38, 15: 65, 16: 170, 17: 170,
                 18: 165, 19: 165, 20: 100, 21: 100}


def _values(value, shape):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite array with shape {shape}")
    return value


def _skeleton(joints, parents):
    joints = _values(joints, (55, 3))
    parents = np.asarray(parents)
    if (parents.shape != (55,) or parents.dtype.kind not in "iu" or parents[0] != -1 or
            np.any(parents[1:] < 0) or np.any(parents[1:] >= np.arange(1, 55))):
        raise ValueError("Expected topologically ordered SMPL-X parents")
    for upper, middle, end in CHAINS.values():
        if parents[middle] != upper or parents[end] != middle:
            raise ValueError("Limb parent order differs from SMPL-X")
    return joints, parents


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-10:
        raise ValueError("Direction has zero length")
    return vector / length


def rotation_matrices(vectors):
    """Batch Rodrigues formula, including the analytic zero-angle limit."""
    vectors = np.asarray(vectors, dtype=np.float64)
    x, y, z = np.moveaxis(vectors, -1, 0)
    cross = np.zeros(vectors.shape[:-1] + (3, 3))
    cross[..., 0, 1], cross[..., 0, 2] = -z, y
    cross[..., 1, 0], cross[..., 1, 2] = z, -x
    cross[..., 2, 0], cross[..., 2, 1] = -y, x
    theta = np.linalg.norm(vectors, axis=-1)[..., None, None]
    return np.eye(3) + np.sinc(theta / pi) * cross + .5 * np.sinc(theta / (2*pi))**2 * (cross @ cross)


def _log(rotation):
    """Principal rotation vector of an individual orthogonal transform."""
    vector = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
                       rotation[1, 0] - rotation[0, 1]]) / 2
    angle = np.arctan2(np.linalg.norm(vector), (np.trace(rotation) - 1) / 2)
    if angle < 1e-8:
        return vector
    if pi - angle < 1e-6:
        axis = _unit((rotation + np.eye(3))[:, np.argmax(np.diag(rotation))])
        return angle * (-axis if axis @ vector < 0 else axis)
    return angle * _unit(vector)


def _swing(source, target):
    source, target = _unit(source), _unit(target)
    axis = np.cross(source, target)
    sine = np.linalg.norm(axis)
    if sine < 1e-9:
        if source @ target > 0:
            return np.eye(3)
        axis = np.cross(source, np.eye(3)[np.argmin(abs(source))])
    return rotation_matrices(_unit(axis) * np.arctan2(sine, source @ target))


def _forward(joints, parents, local, translation):
    points = np.empty_like(joints)
    world = np.empty_like(local)
    points[0], world[0] = joints[0] + translation, local[0]
    for index in range(1, 55):
        parent = parents[index]
        points[index] = points[parent] + world[parent] @ (joints[index] - joints[parent])
        world[index] = world[parent] @ local[index]
    return points, world


def forward(joints, parents, frame):
    """Return world-space joint centers and world-space joint rotations."""
    joints, parents = _skeleton(joints, parents)
    local = rotation_matrices(_values(frame["rotation"], (55, 3)))
    return _forward(joints, parents, local, _values(frame["translation"], (3,)))


def limit_rotation(vectors, limits=LIMIT_DEGREES):
    """Apply a conservative maximum swing/twist magnitude to each specified bone."""
    result = _values(vectors, (55, 3)).copy()
    for joint, degrees in limits.items():
        magnitude = np.linalg.norm(result[joint])
        if not 0 <= degrees <= 180:
            raise ValueError("Limits must be in [0, 180] degrees")
        if magnitude > np.radians(degrees):
            result[joint] *= np.radians(degrees) / magnitude
    return result


def _frame(local, translation):
    return {"rotation": np.array([_log(r) for r in local]).tolist(),
            "translation": translation.tolist()}


def blend(first, second, fraction):
    """Shortest-arc rotation interpolation. Re-apply active locks after a crossfade."""
    if not 0 <= fraction <= 1:
        raise ValueError("Blend fraction must be in [0, 1]")
    start, end = [rotation_matrices(_values(f["rotation"], (55, 3))) for f in (first, second)]
    increment = np.array([_log(r) for r in start.transpose(0, 2, 1) @ end])
    a, b = [_values(f["translation"], (3,)) for f in (first, second)]
    return _frame(start @ rotation_matrices(fraction * increment), a + fraction * (b - a))


def retarget(joints, parents, measured, previous=None):
    """Retarget sparse named 3-D landmarks by direction, preserving target bone lengths.

    The measured positions must already be in the Studio coordinate frame. Two or
    more non-collinear children constrain twist. A single child keeps prior twist.
    """
    joints, parents = _skeleton(joints, parents)
    samples = {JOINT_NAMES.index(name): _values(p, (3,)) for name, p in measured.items()}
    local = np.broadcast_to(np.eye(3), (55, 3, 3)).copy()
    translation = np.zeros(3)
    if previous is not None:
        local = rotation_matrices(_values(previous["rotation"], (55, 3)))
        translation = _values(previous["translation"], (3,))
    if 0 in samples:
        translation = samples[0] - joints[0]
    world = np.empty_like(local)
    for j in range(55):
        base = world[parents[j]] if j else np.eye(3)
        children = [k for k in samples if k and parents[k] == j]
        if j in samples and children:
            source = np.array([_unit(joints[k] - joints[j]) for k in children])
            target = np.array([base.T @ _unit(samples[k] - samples[j]) for k in children])
            u, singular, vt = np.linalg.svd(target.T @ source)
            if singular[1] > .02:
                local[j] = (u * [1, 1, np.linalg.det(u @ vt)]) @ vt
            else:
                local[j] = _swing(local[j] @ source[0], target[0]) @ local[j]
        world[j] = base @ local[j]
    return _frame(local, translation)


def _hinge(root, target, pole, length_a, length_b):
    """Project to the reachable annulus, then intersect the two bone spheres."""
    delta = target - root
    distance = np.linalg.norm(delta)
    if min(length_a, length_b) <= 1e-8:
        raise ValueError("Zero-length limb")
    axis = _unit(delta) if distance > 1e-9 else np.array([0., -1., 0.])
    reach = np.clip(distance, abs(length_a - length_b) + 1e-8, length_a + length_b)
    tangent = pole - axis * (pole @ axis)
    if np.linalg.norm(tangent) < 1e-8:
        other = np.eye(3)[np.argmin(abs(axis))]
        tangent = other - axis * (other @ axis)
    along = (length_a**2 - length_b**2 + reach**2) / (2 * reach)
    height = np.sqrt(max(0., length_a**2 - along**2))
    return root + along * axis + height * _unit(tangent), root + reach * axis


def _apply_target(joints, parents, local, points, world, name, target):
    upper, middle, end = CHAINS[name]
    basis = world[parents[upper]]
    position = _values(target["position"], (3,))
    marker = _values(target.get("offset", [0, 0, 0]), (3,))
    orientation = world[end]
    if "orientation" in target:
        orientation = rotation_matrices(_values(target["orientation"], (3,)))
    side = 1 if name.startswith("left") else -1
    pole = [side*.18, 0, 1] if end < 10 else [side*.45, -.75, -.35]
    bend = _values(target.get("pole", pole), (3,))
    first, second = joints[middle] - joints[upper], joints[end] - joints[middle]
    elbow, tip = _hinge(points[upper], position - orientation @ marker, bend,
                        np.linalg.norm(first), np.linalg.norm(second))
    a = _swing(world[upper] @ first, elbow - points[upper]) @ world[upper]
    b = _swing(a @ local[middle] @ second, tip - elbow) @ a @ local[middle]
    local[upper], local[middle], local[end] = basis.T @ a, a.T @ b, b.T @ orientation


def balance(points, support):
    """Horizontal correction to the support capsule using a segment-weighted COM proxy."""
    if not support:
        raise ValueError("Balance requires a planted foot")
    center = (.46 * (points[0] + points[9]) / 2 + .08 * points[15]
              + .10 * points[[18, 19]].mean(axis=0)
              + .36 * points[[1, 2, 4, 5, 4, 5, 7, 8]].mean(axis=0))
    support_centers = np.array([_values(goal, (3,)) for goal in support])
    a, b = support_centers[[0, -1]][:, [0, 2]]
    line = b - a
    offset = center[[0, 2]] - a - [0., .035]
    nearest = line * np.clip(offset @ line / max(1e-10, line @ line), 0., 1.)
    error = nearest - offset
    error *= max(0., 1 - .072 / max(1e-9, np.linalg.norm(error)))
    return np.array([error[0], 0., error[1]])


def solve_contacts(joints, parents, frame, targets, *, stabilize=False, limits=LIMIT_DEGREES):
    """Fit external world-space targets. Return a new frame and marker residuals in metres."""
    joints, parents = _skeleton(joints, parents)
    if set(targets) - CHAINS.keys():
        raise ValueError("Unknown hand or foot target")
    translation = _values(frame["translation"], (3,)).copy()
    local = rotation_matrices(limit_rotation(frame["rotation"], limits))
    contacts = {k: v if isinstance(v, dict) else {"position": v} for k, v in targets.items()}
    support = [v["position"] for k, v in contacts.items() if k.endswith("Foot") and v.get("plant", True)]
    for step in range(3 if stabilize and support else 1):
        points, world = _forward(joints, parents, local, translation)
        if step:
            translation += balance(points, support)
            points, world = _forward(joints, parents, local, translation)
        # The four chains are disjoint, so they can use a single FK pass.
        for name, target in contacts.items():
            _apply_target(joints, parents, local, points, world, name, target)
    result = _frame(local, translation)
    result["rotation"] = limit_rotation(result["rotation"], limits).tolist()
    points, world = forward(joints, parents, result)
    residuals = {}
    for name, target in contacts.items():
        end = CHAINS[name][-1]
        position = points[end] + world[end] @ target.get("offset", [0, 0, 0])
        residuals[name] = float(np.linalg.norm(position - target["position"]))
    return result, residuals


def _smooth(value):
    value = min(1., max(0., value))
    return value**3 * (10 + value * (6 * value - 15))


def _window(t, start, rise_end, fall_start, end):
    return _smooth((t - start) / (rise_end - start)) * _smooth((end - t) / (end - fall_start))


def _arm(local, joints, side, amount, wave, roll, swing, spread):
    """Control the upper arm, forearm and palm in chest space with independent twist."""
    left = side > 0
    collar, upper, elbow, wrist = (13, 16, 18, 20) if left else (14, 17, 19, 21)
    local[collar] = rotation_matrices([0., -side*.08*amount, side*(.14*wave - .06)])
    upper_axis = np.array([side * (.28 + .26*amount + .29*wave + spread),
                           -.94 + .60*wave, -.08 + .26*amount + swing])
    # A curved wrist path keeps the hand in front while the elbow folds.
    pitch = .335 + amount*1.34 + wave*1.21 + swing
    lower_axis = np.array([side*(.04 + amount*.31 - .26*wave + roll + spread*.48),
                           -cos(pitch), sin(pitch)])
    upper_world = _swing(joints[elbow] - joints[upper], upper_axis)
    forearm = _swing(upper_world @ (joints[wrist] - joints[elbow]), lower_axis) @ upper_world
    # The template's palm faces down. Spread the rotation toward an open palm
    # between forearm pronation and the wrist instead of twisting just the hand.
    direction = _unit(lower_axis)
    palm = np.array([-side*(1 - .93*amount), .49*amount - .45*wave,
                     .10 + .28*amount + .65*wave])
    base = forearm @ [0., -1., 0.]
    base = _unit(base - (direction @ base)*direction)
    goal = _unit(palm - (direction @ palm)*direction)
    twist = np.arctan2(direction @ np.cross(base, goal), base @ goal)
    forearm = rotation_matrices(.58 * twist * direction) @ forearm
    hand = rotation_matrices(.42 * twist * direction) @ forearm
    hand = rotation_matrices([-.13 * amount + .15*wave, side*.06*amount, -roll*.72]) @ hand
    local[upper] = local[collar].T @ upper_world
    local[elbow], local[wrist] = upper_world.T @ forearm, forearm.T @ hand
    base_index = 25 if left else 40
    for finger in range(4):
        for segment in range(3):
            curl = (.17, .31, .14)[segment] * (1 - .84*amount) * (1 + finger*.09)
            spread = (finger - 1.5) * .055 * amount if segment == 0 else 0.
            local[base_index + 3*finger + segment] = rotation_matrices([0., side*spread, -side*curl])


def _kick_path(t, strike):
    """Lift, draw back, swing through at nonzero speed, then recover."""
    # Cubic Hermite with a shared nonzero tangent at the impact key.
    keys = [(0., [0., 0., 0.]), (.20, [0., 0., 0.]), (.405, [-.036, .20, -.29]),
            (.53, strike), (.63, [-.015, .215, .426]), (.88, [0., 0., 0.]),
            (1., [0., 0., 0.])]
    for (start, first), (end, second) in zip(keys, keys[1:]):
        if t <= end:
            u = (t - start)/(end - start)
            dt = end - start
            step = u*u*(3 - 2*u)
            velocity = np.array([0., 0., 4.2])
            tangent = u*(1-u)**2 if start == .53 else u*u*(u-1) if end == .53 else 0.
            return np.asarray(first)*(1-step) + np.asarray(second)*step + dt*tangent*velocity
    return np.zeros(3)


def _action(joints, parents, name, t, duration, stance):
    phase = 2*pi*t
    engage = _window(t, .04, .27, .69, .97)
    wave = engage if name == "wave" else 0.
    explain = engage if name == "explain" else 0.
    kick = _window(t, .02, .23, .86, .99) if name == "kick" else 0.
    pulse = sin(phase*2) * sin(pi*t)**2
    turn = .048*pulse + .125*wave - .09*explain
    shift = .009*pulse
    if name == "kick":
        shift += kick*(stance["leftFoot"][0] - joints[0, 0] + .013)
        turn += kick * (-.14 + .36*_window(t, .405, .615, .69, .87))
    follow_through = kick * _window(t, .39, .61, .70, .89)
    translation = np.array([shift, -.016 + .003*sin(phase) - .045*kick, .023*kick - .053*follow_through])
    local = np.tile(np.eye(3), (55, 1, 1))
    local[0] = rotation_matrices([0., turn*.4, -.014*pulse])
    local[3] = rotation_matrices([.035*kick, turn*.32, -.058*kick])
    local[6] = rotation_matrices([.053*kick - .095*follow_through - .018*pulse, turn*.24, .016*wave])
    local[9] = rotation_matrices([-.025*wave - .028*explain, turn*.24, .02*pulse])
    local[12] = rotation_matrices([.11*kick - .05*wave, -.33*turn, -.05*wave])
    local[15] = rotation_matrices([.21*kick + .085*explain*sin(phase*2.5),
                                   -.72*turn + .118*explain*sin(phase), .052*explain])
    for side in (1, -1):
        greeting = wave if side < 0 else 0.
        gesture = explain * (.84 + .15*side*sin(phase*1.6))
        roll = greeting*.34*sin((t-.32)*5.5*2*pi)
        swing = side*(.032*pulse + kick*(.26 - .58*_window(t, .36, .595, .70, .89)))
        _arm(local, joints, side, greeting + gesture, greeting, roll, swing, kick*.43)
    points, world = _forward(joints, parents, local, translation)
    targets = {key: xyz.copy() for key, xyz in stance.items()}
    if name == "kick":
        toe_offset = joints[11] - joints[8] + [0., 0., .068]
        floor = min(joints[10, 1], joints[11, 1]) - .039
        strike = np.array([0., floor + .11 - stance["rightFoot"][1] - toe_offset[1], .175])
        targets["rightFoot"] += _kick_path(t, strike)
        ball = stance["rightFoot"] + strike + toe_offset + [0., 0., .11]
        elapsed = max(0., t - .53) * duration
        ball[2] += 3.8 * elapsed / (1. + .32*elapsed)
    for key, target in targets.items():
        # Let the toe drop on the way back and lift in the follow-through.
        # Preserve the exact strike orientation and both planted-foot orientations.
        pitch = 0.
        if name == "kick" and key == "rightFoot":
            pitch = (.50*_window(t, .22, .37, .405, .53) -
                     .29*_window(t, .53, .625, .70, .86))
        _apply_target(joints, parents, local, points, world, key,
                      {"position": target, "orientation": [pitch, 0., 0.]})
    result = _frame(local, translation)
    result["contacts"] = {key: target.tolist() for key, target in stance.items()
                          if key == "leftFoot" or name != "kick" or t <= .20 or t >= .88}
    if name == "kick":
        result["ball"] = ball.tolist()
        result["ballOpacity"] = _window(t, 0., .09, .84, .99)
    return result


def make_clips(joints, parents):
    """Build deterministic loopable acting and football clips for this character."""
    joints, parents = _skeleton(joints, parents)
    stance = {"leftFoot": joints[7] + [.045, 0., 0.], "rightFoot": joints[8] - [.045, 0., 0.]}
    clips = {}
    for name, steps in (("idle", 120), ("wave", 96), ("explain", 114), ("kick", 100)):
        duration = steps / 30
        frames = [_action(joints, parents, name, i/steps, duration, stance) for i in range(steps + 1)]
        clips[name] = {"fps": 30, "duration": duration, "frames": frames}
        if name == "kick":
            clips[name].update(impactFrame=53, ballRadius=.11,
                               toeOffset=(joints[11] - joints[8] + [0., 0., .068]).tolist())
    return clips


def _foot_markers(rest):
    xyz, weights = rest["xyz"], rest["weights"]
    opaque = rest["opacity"].reshape(-1) > .6
    feet = {}
    for label, ankle in (("leftFoot", 7), ("rightFoot", 8)):
        points = np.flatnonzero(opaque & (weights[:, ankle] + weights[:, ankle + 3] > .8))
        if not len(points):
            raise ValueError(f"No high-confidence skinning markers for {label}")
        feet[label] = points[xyz[points, 1] <= np.quantile(xyz[points, 1], .10)]
    return feet


def measure_clips(rest, clips):
    """Body-only playback diagnostics on the realized character, with negative controls."""
    joints, parents = _skeleton(rest["joints"], rest["parents"])
    xyz, weights = rest["xyz"], rest["weights"]
    feet = _foot_markers(rest)
    metrics = {"sole_splats": {key: len(value) for key, value in feet.items()}, "actions": {}}
    for name, clip in clips.items():
        frames = clip["frames"]
        offsets, corrupted, ankle, support = [], [], [], []
        initial = {}
        for i, frame in enumerate(frames):
            points, world = forward(joints, parents, frame)
            shift = points - np.einsum("nij,nj->ni", world, joints)
            support.append(np.linalg.norm(balance(points, list(frame["contacts"].values()))))
            # A 20 mm peak lateral pelvis slip leaves the original targets unchanged.
            slip = .020 * sin(pi*i/(len(frames)-1))**2
            for foot, goal in frame["contacts"].items():
                indices = feet[foot]
                ankle.append(np.linalg.norm(points[CHAINS[foot][-1]] - goal))
                blended = (weights[indices] @ world.reshape(55, 9)).reshape(-1, 3, 3)
                centers = np.einsum("nij,nj->ni", blended, xyz[indices]) + weights[indices] @ shift
                if foot not in initial:
                    initial[foot] = centers
                # Include touchdown after a swing to catch failure to return to the same location.
                delta = (centers - initial[foot])[:, [0, 2]]
                offsets.extend(np.linalg.norm(delta, axis=1))
                corrupted.extend(np.linalg.norm(delta + [slip, 0.], axis=1))
        vectors = np.asarray([frame["rotation"] for frame in frames])
        rotations = rotation_matrices(vectors)
        change = rotations[1:] @ rotations[:-1].transpose(0, 1, 3, 2)
        steps = np.arccos(np.clip((np.trace(change, axis1=2, axis2=3)-1)/2, -1, 1))
        metrics["actions"][name] = {
            "frames": len(frames), "planted_ankle_max_mm": float(1000*max(ankle)),
            "sole_slip_p95_mm": float(1000*np.percentile(offsets, 95)),
            "sole_slip_max_mm": float(1000*max(offsets)),
            "corrupt_sole_slip_p95_mm": float(1000*np.percentile(corrupted, 95)),
            "max_local_step_deg": float(np.degrees(steps.max())),
            "loop_rotation_error": float(abs(rotations[-1] - rotations[0]).max()),
            "balance_proxy_miss_max_mm": float(1000*max(support)),
            "limit_violations": sum(int(np.count_nonzero(np.linalg.norm(vectors[:, j], axis=1) >
                                                           np.radians(limit) + 1e-8))
                                    for j, limit in LIMIT_DEGREES.items()),
        }

    kick = clips["kick"]
    strike = kick["frames"][kick["impactFrame"]]
    points, world = forward(joints, parents, strike)
    marker = points[8] + world[8] @ kick["toeOffset"]
    radius = kick["ballRadius"]
    centers = (rest["opacity"].ravel() > .6) & (weights[:, 8] + weights[:, 11] > .8)
    blended = (weights[centers] @ world.reshape(55, 9)).reshape(-1, 3, 3)
    foot = (np.einsum("nij,nj->ni", blended, xyz[centers]) +
            weights[centers] @ (points - np.einsum("nij,nj->ni", world, joints)))
    for kind, perturbation in (("strike", 0.), ("corrupt_strike", .05)):
        ball = np.array(strike["ball"]) + [0., 0., perturbation]
        metrics[kind] = {
            "toe_marker_gap_mm": float(1000*(np.linalg.norm(marker - ball) - radius)),
            "nearest_splat_center_gap_mm": float(1000*(np.linalg.norm(foot - ball, axis=1).min() - radius)),
        }

    pose = clips["idle"]["frames"][0]
    points, world = forward(joints, parents, pose)
    grip = np.array([-.065, 0., 0.])
    position = points[21] + world[21] @ grip + [.01, .025, .08]
    goals = {"rightHand": {"position": position, "offset": grip}, **pose["contacts"]}
    _, residuals = solve_contacts(joints, parents, pose, goals)
    metrics["hand_contact"] = {
        "before_mm": float(1000*np.linalg.norm(position - points[21] - world[21] @ grip)),
        "after_mm": 1000*residuals["rightHand"],
        "max_ankle_residual_mm": 1000*max(residuals["leftFoot"], residuals["rightFoot"]),
    }
    return metrics


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Measure the four procedural actions on a Studio rest field")
    parser.add_argument("rest")
    args = parser.parse_args()
    with np.load(args.rest, allow_pickle=False) as archive:
        clips = make_clips(archive["joints"], archive["parents"])
        print(json.dumps(measure_clips(archive, clips), indent=2, allow_nan=False))
