"""Select nested portable point budgets without changing canonical point IDs."""
import numpy as np


def visibility_order(rest):
    """Rank hand points first, then favor broad splats visible from six rest views.

    A 4 mm grid accumulates optical depth along each axis, in both directions.
    This is a center-ray heuristic in rest metres, not a camera measurement.
    A floor on the score keeps occluded splats eligible for later poses.
    """
    xyz = rest["xyz"]
    opacity = rest["opacity"].reshape(-1)
    radii = np.sort(rest["scaling"], axis=1)
    importance = opacity * np.sqrt(radii[:, 1] * radii[:, 2])
    cells = np.floor(xyz / .004).astype(np.int64)
    cells -= cells.min(axis=0)
    visibility = np.zeros(len(xyz), dtype=np.float64)
    for axis in range(3):
        u, v = cells[:, (axis+1) % 3], cells[:, (axis+2) % 3]
        ray = u * (v.max()+1) + v
        for direction in (-1, 1):
            order = np.lexsort((direction * xyz[:, axis], ray))
            first = np.r_[True, np.diff(ray[order]) != 0]
            prefix = np.r_[0., np.cumsum(opacity[order], dtype=np.float64)[:-1]]
            start = np.maximum.accumulate(np.where(first, prefix, 0.))
            visibility[order] += np.exp(-1.7 * (prefix - start))
    score = importance * (.1 + visibility / 6)
    score[rest["is_face"].reshape(-1).astype(bool)] *= 4
    hands = rest["is_lhand"].reshape(-1).astype(bool) | rest["is_rhand"].reshape(-1).astype(bool)
    score[hands] = np.inf
    return np.argsort(-score, kind="stable").astype("<u4")
