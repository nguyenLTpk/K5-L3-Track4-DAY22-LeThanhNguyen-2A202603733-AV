"""Vendored from AI20K-AV-SIM (tác giả: anh Mậu Dũng, MIT licence), python/avsim/realdata/ground.py.

RANSAC ground plane and BEV voxel down-sampling. ``ransac_ground_js`` is the original
function (same random draws as the browser viewer, renamed here); ``ransac_ground`` is
TODO 2 of the Day 22 lab (plain NumPy RNG, compared to the original within tolerance)."""
from __future__ import annotations

import math

import numpy as np

from .jsrng import JsRng

__all__ = ["ransac_ground", "ransac_ground_js", "voxel_down_2d", "plane_z", "solve3"]


def solve3(A, b):
    """Cramer's rule for a 3x3 system (same formulas as JavaScript); None if singular."""
    def det(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    D = det(A)
    if abs(D) < 1e-12:
        return None
    out = []
    for c in range(3):
        M = [[b[i] if j == c else A[i][j] for j in range(3)] for i in range(3)]
        out.append(det(M) / D)
    return out


def ransac_ground_js(xyz, iters: int = 100, dist: float = 0.15, seed=1, max_range: float = 30, sample: int = 3000, min_normal_z: float = 0.95):
    """Provided reference: RANSAC + least squares with the same sampling as JavaScript.

    Returns:
        dict ``{normal [a, b, c], d, inliers, candidates, height (n,) float32}``.
    """
    p = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n = len(p)
    pd = p.astype(np.float64)
    near = np.nonzero(pd[:, 0] * pd[:, 0] + pd[:, 1] * pd[:, 1] <= max_range * max_range)[0]
    stride = max(1, len(near) // sample)
    m = -(-len(near) // stride) if len(near) else 0
    cand = pd[near[np.arange(m) * stride]] if m else np.zeros((0, 3))
    cx, cy, cz = cand[:, 0], cand[:, 1], cand[:, 2]
    rng = JsRng(seed)
    best, best_count = None, -1
    if m >= 3:
        for _ in range(iters):
            i0, i1, i2 = int(rng.next() * m), int(rng.next() * m), int(rng.next() * m)
            if i0 == i1 or i1 == i2 or i0 == i2:
                continue
            ux, uy, uz = cx[i1] - cx[i0], cy[i1] - cy[i0], cz[i1] - cz[i0]
            vx, vy, vz = cx[i2] - cx[i0], cy[i2] - cy[i0], cz[i2] - cz[i0]
            a, b, c = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            L = math.sqrt(a * a + b * b + c * c)
            if L < 1e-9:
                continue
            a, b, c = a / L, b / L, c / L
            if c < 0:
                a, b, c = -a, -b, -c
            if c < min_normal_z:
                continue
            d = -(a * cx[i0] + b * cy[i0] + c * cz[i0])
            cnt = int(np.count_nonzero(np.abs(a * cx + b * cy + c * cz + d) <= dist))
            if cnt > best_count:
                best_count, best = cnt, (float(a), float(b), float(c), float(d))
    if best is None:
        zs = np.sort(cz)
        z0 = float(zs[int(len(zs) * 0.05)]) if len(zs) else 0.0
        best, best_count = (0.0, 0.0, 1.0, -z0), 0
    a, b, c, d = best
    inl = np.abs(a * cx + b * cy + c * cz + d) <= dist
    if np.count_nonzero(inl) >= 3:
        x, y, z = cx[inl], cy[inl], cz[inl]
        # Sequential sums (cumsum) to follow the JavaScript summation order.
        S = lambda v: float(np.cumsum(v)[-1])  # noqa: E731
        A = [[S(x * x), S(x * y), S(x)], [S(x * y), S(y * y), S(y)], [S(x), S(y), float(len(x))]]
        sol = solve3(A, [S(x * z), S(y * z), S(z)])
        if sol:
            pp, qq, rr = sol
            L = math.sqrt(pp * pp + qq * qq + 1)
            na, nb, nc = -pp / L, -qq / L, 1 / L
            if nc >= min_normal_z:
                a, b, c, d = na, nb, nc, -rr / L
    height = (a * pd[:, 0] + b * pd[:, 1] + c * pd[:, 2] + d).astype(np.float32)
    return {"normal": [a, b, c], "d": d, "inliers": best_count, "candidates": m, "height": height}


def ransac_ground(xyz, iters: int = 100, dist: float = 0.15, seed=1, max_range: float = 30, sample: int = 3000,
                  min_normal_z: float = 0.95):
    """TODO 2. Fit the ground plane ``a x + b y + c z + d = 0`` (unit normal, c > 0).

    Steps:
      1. candidates = points with ``x^2 + y^2 <= max_range^2``, then every ``stride``-th of
         them, ``stride = max(1, len(near) // sample)``;
      2. ``rng = np.random.default_rng(seed)``; repeat ``iters`` times: pick 3 distinct
         candidates, normal = cross(p1 - p0, p2 - p0), normalise, flip so c > 0, skip if
         degenerate or ``c < min_normal_z`` (too steep), count candidates with
         ``|a x + b y + c z + d| <= dist``; keep the plane with the most inliers;
      3. if no plane was found: horizontal plane at the 5th percentile of candidate z
         (``inliers`` = 0 in that case);
      4. least-squares refit ``z = p x + q y + r`` on the inliers of the best plane
         (needs >= 3 inliers; keep it only if the refit normal still has c >= min_normal_z):
         normal = (-p, -q, 1) / L, d = -r / L, ``L = sqrt(p^2 + q^2 + 1)``;
      5. ``height`` = signed distance of EVERY input point to the plane, float32.

    Returns:
        dict ``{normal [a, b, c], d, inliers (count of best RANSAC plane), candidates (m), height (n,) float32}``.
    """
    p = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    pd = p.astype(np.float64)
    # 1. candidates: points within max_range in BEV, then every stride-th one (same rule as ransac_ground_js)
    near = np.nonzero(pd[:, 0] ** 2 + pd[:, 1] ** 2 <= max_range * max_range)[0]
    stride = max(1, len(near) // sample)
    cand = pd[near[::stride]]
    m = len(cand)

    # 2. RANSAC hypotheses. All draws come from one seeded generator, so the result is deterministic;
    #    the `iters` planes are scored together with one (iters, m) matrix product instead of a Python loop.
    best, best_count = None, 0
    if m >= 3:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, m, size=(iters, 3))
        distinct = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
        p0, p1, p2 = cand[idx[:, 0]], cand[idx[:, 1]], cand[idx[:, 2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        L = np.linalg.norm(nrm, axis=1)
        ok = distinct & (L > 1e-9)  # skip repeated or collinear samples
        nrm = nrm / np.where(ok, L, 1.0)[:, None]
        nrm = np.where(nrm[:, 2:3] < 0, -nrm, nrm)  # orient the normal upwards (c > 0)
        ok &= nrm[:, 2] >= min_normal_z  # skip planes that are too steep to be the road
        if ok.any():
            nrm, p0 = nrm[ok], p0[ok]
            d = -np.einsum("ij,ij->i", nrm, p0)
            counts = np.count_nonzero(np.abs(nrm @ cand.T + d[:, None]) <= dist, axis=1)
            k = int(np.argmax(counts))  # first plane with the most inliers
            best_count = int(counts[k])
            best = (float(nrm[k, 0]), float(nrm[k, 1]), float(nrm[k, 2]), float(d[k]))

    # 3. fallback: horizontal plane at the 5th percentile of the candidate heights
    if best is None:
        z0 = float(np.percentile(cand[:, 2], 5)) if m else 0.0
        best, best_count = (0.0, 0.0, 1.0, -z0), 0
    a, b, c, d = best

    # 4. least-squares refit z = p x + q y + r on the inliers of the best plane (also after the fallback);
    #    with fewer than 3 candidates there is nothing to fit and the fallback plane is returned as is
    if m >= 3:
        inl = np.abs(a * cand[:, 0] + b * cand[:, 1] + c * cand[:, 2] + d) <= dist
        if np.count_nonzero(inl) >= 3:
            q = cand[inl]
            A = np.column_stack([q[:, 0], q[:, 1], np.ones(len(q))])
            (pp, qq, rr), *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
            Ln = math.sqrt(pp * pp + qq * qq + 1)
            if 1 / Ln >= min_normal_z:  # keep the refit only if it is still a road-like plane
                a, b, c, d = -pp / Ln, -qq / Ln, 1 / Ln, -rr / Ln

    # 5. signed distance of every input point to the plane
    height = (a * pd[:, 0] + b * pd[:, 1] + c * pd[:, 2] + d).astype(np.float32)
    return {"normal": [float(a), float(b), float(c)], "d": float(d), "inliers": best_count, "candidates": m,
            "height": height}


def plane_z(g, x, y):
    """z of the plane at (x, y)."""
    a, b, c = g["normal"]
    return -(a * x + b * y + g["d"]) / c


def voxel_down_2d(xyz, voxel: float, mask=None):
    """BEV pillar centroids sorted by cell key (same keys as JavaScript).

    Returns:
        dict ``{n, x, y, z, count}``.
    """
    p = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    if mask is not None:
        p = p[np.asarray(mask, bool)]
    pd = p.astype(np.float64)
    inv = 1.0 / voxel
    key = (np.floor(pd[:, 0] * inv) + 32768) * 65536 + (np.floor(pd[:, 1] * inv) + 32768)
    uniq, inv_idx = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv_idx, minlength=len(uniq)).astype(np.int32)
    sx = np.bincount(inv_idx, weights=pd[:, 0], minlength=len(uniq))
    sy = np.bincount(inv_idx, weights=pd[:, 1], minlength=len(uniq))
    sz = np.bincount(inv_idx, weights=pd[:, 2], minlength=len(uniq))
    return {"n": len(uniq), "x": sx / cnt, "y": sy / cnt, "z": sz / cnt, "count": cnt}
