"""Full-detail CPU skinning and calibrated perspective Gaussian rendering.

Preserve the v1 playback order, expression deltas, transforms and 16-slot LBS.
No mesh/body model is loaded. Each call reads the current character arrays.
"""
import math

import numpy as np
from numba import njit, prange

from .runtime import transforms, validate_face


@njit(inline="always")
def _dot(a, b, c, x, y, z):
    # On Windows the reference's final (contiguous) NumPy matmul uses
    # two fused multiply-adds. Emulate single-rounding without fastmath
    # elsewhere, especially on centers, which determine visibility order.
    p = np.float32(np.float64(b)*y + a*x)
    return np.float32(np.float64(c)*z + p)


@njit(inline="always")
def _row(xyz, cov, i, k, u, v, w, tx, x, y, z, xx, xy, xz, yy, yz, zz,
         a, b, c, d, e, f, g, h, j):
    xyz[i,k] = (u*x + v*y + w*z) + tx
    # Compute one row of the transformed covariance, (A @ S) @ A.T.
    r = u*xx + v*xy + w*xz
    s = u*xy + v*yy + w*yz
    t = u*xz + v*yz + w*zz
    cov[i,k,0] = _dot(r, s, t, a, b, c)
    cov[i,k,1] = _dot(r, s, t, d, e, f)
    cov[i,k,2] = _dot(r, s, t, g, h, j)


@njit(cache=True, nogil=True, parallel=True)
def _skin(ids, xyz, rgb, opacity, cov, bones, weights, mats):
    n = len(ids)
    points = np.empty((n,3), np.float32)
    tensors = np.empty((n,3,3), np.float32)
    colors = np.empty((n,3), np.float32)
    alpha = np.empty(n, np.float32)
    for i in prange(n):
        q = ids[i]
        # Keep matrix entries in registers. Slot order and float32 rounding
        # match Character.sample, including for near-coincident Gaussians.
        a = b = c = d = e = f = g = h = j = tx = ty = tz = np.float32(0.)
        for slot in range(16):
            wt = weights[q,slot]
            if wt != 0.:
                bone = bones[q,slot]
                a += wt*mats[bone,0,0]
                b += wt*mats[bone,0,1]
                c += wt*mats[bone,0,2]
                tx += wt*mats[bone,0,3]
                d += wt*mats[bone,1,0]
                e += wt*mats[bone,1,1]
                f += wt*mats[bone,1,2]
                ty += wt*mats[bone,1,3]
                g += wt*mats[bone,2,0]
                h += wt*mats[bone,2,1]
                j += wt*mats[bone,2,2]
                tz += wt*mats[bone,2,3]
        x, y, z = xyz[q,0], xyz[q,1], xyz[q,2]
        xx, xy, xz = cov[q,0], cov[q,1], cov[q,2]
        yy, yz, zz = cov[q,3], cov[q,4], cov[q,5]
        _row(points,tensors,i,0,a,b,c,tx,x,y,z,xx,xy,xz,yy,yz,zz,a,b,c,d,e,f,g,h,j)
        _row(points,tensors,i,1,d,e,f,ty,x,y,z,xx,xy,xz,yy,yz,zz,a,b,c,d,e,f,g,h,j)
        _row(points,tensors,i,2,g,h,j,tz,x,y,z,xx,xy,xz,yy,yz,zz,a,b,c,d,e,f,g,h,j)
        for k in range(3):
            colors[i,k] = min(max(rgb[q,k], 0.), 1.)
        alpha[i] = opacity[q]
    return points, colors, tensors, alpha


def sample(model, pose, face=None):
    """Full-detail sample for a local pose. Pass face={} for a neutral override."""
    if face is None and "face" in pose:
        face = pose["face"]
        validate_face(face, model.meta["controls"])
    arrays = model.arrays
    bones, weights = arrays["bones"], arrays["weights"]
    if bones.ndim != 2 or bones.shape[1] != 16:
        return model.sample(pose=pose, face=face, lod="full")
    matrices, joints = transforms(model.joints, model.parents, pose)
    xyz, rgb = model._appearance(face)
    ids = arrays["order"][:model.meta["levels"]["full"]]
    cov, opacity = arrays["covariance"], arrays["opacity"]
    n = len(xyz)
    if (xyz.shape != (n,3) or rgb.shape != (n,3) or cov.shape != (n,6)
            or bones.shape != (n,16) or weights.shape != bones.shape or opacity.shape != (n,)
            or ids.ndim != 1 or ids.dtype.kind != "u" or bones.dtype.kind != "u"
            or (n and bones.max() >= len(matrices)) or (len(ids) and ids.max() >= n)):
        raise ValueError("Invalid full-LOD point arrays or indices")
    points, colors, tensors, alpha = _skin(ids, xyz, rgb, opacity, cov, bones, weights, matrices)
    return {"xyz": points, "rgb": colors, "covariance": tensors, "opacity": alpha,
            "point_ids": ids, "joints": joints, "ball": pose.get("ball"),
            "ballOpacity": pose.get("ballOpacity", 0)}


@njit(cache=True, nogil=True)
def _project(xyz, cov, opacity, rgb, P, t, w, h):
    # Rows contain only valid, visible footprints. Keep depth in double precision
    # to avoid reordering nearly coincident points under a change of units.
    table = np.empty((len(xyz), 12), np.float32)
    depths = np.empty(len(xyz), np.float64)
    count = 0
    for i in range(len(xyz)):
        a = min(opacity[i], 1.)
        if not a >= 1./255:
            continue
        x = xyz[i, 0]
        y = xyz[i, 1]
        z = xyz[i, 2]
        d = P[2,0]*x + P[2,1]*y + P[2,2]*z + t[2]
        if not d > 1.e-6:
            continue
        iz = 1./d
        u = (P[0,0]*x + P[0,1]*y + P[0,2]*z + t[0])*iz
        v = (P[1,0]*x + P[1,1]*y + P[1,2]*z + t[1])*iz

        # Jacobian of homogeneous division composed with K and the full
        # world-to-camera linear map, including any scale or reflection.
        p = (P[0,0]-u*P[2,0])*iz
        q = (P[0,1]-u*P[2,1])*iz
        r = (P[0,2]-u*P[2,2])*iz
        l = (P[1,0]-v*P[2,0])*iz
        m = (P[1,1]-v*P[2,1])*iz
        n = (P[1,2]-v*P[2,2])*iz
        c00 = cov[i,0,0]
        c01 = cov[i,0,1]
        c02 = cov[i,0,2]
        c11 = cov[i,1,1]
        c12 = cov[i,1,2]
        c22 = cov[i,2,2]
        h0 = c00*p + c01*q + c02*r
        h1 = c01*p + c11*q + c12*r
        h2 = c02*p + c12*q + c22*r
        xx = h0*p + h1*q + h2*r + .3
        xy = h0*l + h1*m + h2*n
        yy = ((c00*l + c01*m + c02*n)*l + (c01*l + c11*m + c12*n)*m
              + (c02*l + c12*m + c22*n)*n + .3)
        det = xx*yy - xy*xy
        if not (det > 0 and yy > 0 and math.isfinite(det)):
            continue
        # Tight support at the actual 1/255 alpha cutoff.
        limit = math.log(a*255.)
        ry = math.sqrt(2.*limit*yy)
        rx = math.sqrt(2.*limit*xx)
        if u+rx < 0 or v+ry < 0 or u-rx > w-1 or v-ry > h-1:
            continue
        # Completing the square for the conic gives, at fixed y:
        # center_x=u+xy/yy*(y-v), variance_x=det/yy.
        j = count
        depths[j] = d
        table[j,0] = u
        table[j,1] = v
        table[j,2] = .5/yy
        table[j,3] = xy/yy
        table[j,4] = 2.*det/yy
        table[j,5] = limit
        table[j,6] = math.ceil(max(v-ry, 0.))
        table[j,7] = math.floor(min(v+ry, h-1.))
        table[j,8] = a
        table[j,9] = rgb[i,0]
        table[j,10] = rgb[i,1]
        table[j,11] = rgb[i,2]
        count += 1
    return table[:count], depths[:count]


@njit(cache=True, nogil=True)
def _bins(table, order, h, tile):
    # Depth-stable per-strip lists avoid atomics when blending in parallel.
    strips = (h+tile-1)//tile
    counts = np.zeros(strips, np.int32)
    for j in range(len(table)):
        for k in range(int(table[j,6])//tile, int(table[j,7])//tile+1):
            counts[k] += 1
    offsets = np.empty(strips+1, np.int32)
    offsets[0] = 0
    for k in range(strips):
        offsets[k+1] = offsets[k]+counts[k]
        counts[k] = offsets[k]
    ids = np.empty(offsets[-1], np.int32)
    for j in order:
        for k in range(int(table[j,6])//tile, int(table[j,7])//tile+1):
            ids[counts[k]] = j
            counts[k] += 1
    return ids, offsets


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _blend(table, order, w, h):
    tile = 16
    ids, offsets = _bins(table, order, h, tile)
    trans = np.empty((h,w), np.float32)
    image = np.empty((h,w,3), np.float32)
    for k in prange(len(offsets)-1):
        y0, y1 = k*tile, min(h,(k+1)*tile)
        for y in range(y0,y1):
            for x in range(w):
                trans[y,x] = 1
                image[y,x,0] = 0
                image[y,x,1] = 0
                image[y,x,2] = 0
        for idx in range(offsets[k],offsets[k+1]):
            j = ids[idx]
            u, v = table[j,0], table[j,1]
            inv_y, slope = table[j,2], table[j,3]
            var_x, limit = table[j,4], table[j,5]
            inv_x = np.float32(1.)/var_x
            a = table[j,8]
            r, g, b = table[j,9], table[j,10], table[j,11]
            for y in range(max(y0, int(table[j,6])), min(y1,int(table[j,7])+1)):
                dy = np.float32(y)-v
                row_power = dy*dy*inv_y
                if row_power > limit:
                    continue
                center = u+slope*dy
                radius = math.sqrt((limit-row_power)*var_x)
                left = max(0, math.ceil(center-radius))
                right = min(w-1, math.floor(center+radius))
                for x in range(left, right+1):
                    before = trans[y,x]
                    if before <= 0:
                        continue
                    dx = np.float32(x)-center
                    alpha = min(np.float32(.999), a*math.exp(-row_power - dx*dx*inv_x))
                    after = before*(np.float32(1.)-alpha)
                    if after < np.float32(1.e-4):
                        # Sign marks a terminated pixel. Preserve its last weight.
                        trans[y,x] = -before
                        continue
                    trans[y,x] = after
                    weight = alpha*before
                    image[y,x,0] += weight*r
                    image[y,x,1] += weight*g
                    image[y,x,2] += weight*b
        for y in range(y0,y1):
            for x in range(w):
                trans[y,x] = np.float32(1.)-abs(trans[y,x])
    return image, trans


def render(frame, K, B, b, width=800, height=1280):
    """Project a Studio sample with cam = B @ xyz + b, z positive.

    K has OpenCV pixel centers (top left pixel centered at 0,0). Pass the
    intrinsic for the desired output size, with any crop offset subtracted.
    Returns premultiplied RGB (H,W,3) and alpha (H,W), both float32 in [0,1].
    For an RGB background use foreground + (1-alpha[...,None])*background.
    """
    w, h = int(width), int(height)
    if w < 1 or h < 1:
        raise ValueError("Image dimensions must be positive")
    K = np.asarray(K, dtype=np.float64).reshape(3,3)
    if not np.allclose(K[2], [0., 0., 1.]) or K[0,0] <= 0 or K[1,1] <= 0:
        raise ValueError("Expected a pinhole camera with positive focal lengths")
    P = K @ np.asarray(B, dtype=np.float64).reshape(3,3)
    t = K @ np.asarray(b, dtype=np.float64).reshape(3)
    if not (np.isfinite(P).all() and np.isfinite(t).all()):
        raise ValueError("Invalid camera")
    xyz = np.ascontiguousarray(frame['xyz'], dtype=np.float32).reshape(-1,3)
    n = len(xyz)
    cov = np.ascontiguousarray(frame['covariance'], dtype=np.float32).reshape(n,3,3)
    opacity = np.ascontiguousarray(frame['opacity'], dtype=np.float32).reshape(n)
    rgb = np.ascontiguousarray(frame['rgb'], dtype=np.float32).reshape(n,3)
    if (not all(np.isfinite(x).all() for x in (xyz, cov, opacity, rgb))
            or np.any(opacity < 0) or np.any(opacity > 1)):
        raise ValueError("Expected finite Gaussians with opacity in [0, 1]")
    table, depths = _project(xyz, cov, opacity, rgb, P, t, w, h)
    return _blend(table, np.argsort(depths, kind="stable"), w, h)
