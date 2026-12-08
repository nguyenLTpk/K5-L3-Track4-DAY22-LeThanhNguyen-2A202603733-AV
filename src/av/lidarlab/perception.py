"""Vendored from AI20K-AV-SIM (tác giả: anh Mậu Dũng, MIT licence), python/avsim/realdata/perception.py.

Clustering, L-shape boxes, BEV IoU and the detection pipeline. Day 22 lab changes:
TODO 3 (``dbscan``), TODO 4 (``fit_lshape``), TODO 5 (``iou_bev``), TODO 6
(``evaluate_detections``); added ``fit_aabb``, the ``box``/``ground_method`` options
and an optional Patchwork++ ground step in ``run_pipeline``."""
from __future__ import annotations

import math
import time

import numpy as np

from .ground import plane_z, ransac_ground
from .hungarian import hungarian
from .nn import Grid2D

__all__ = ["cluster_grid", "dbscan", "fit_lshape", "fit_aabb", "bev_corners", "iou_bev", "points_in_box", "run_pipeline",
           "evaluate_detections", "visible_labels", "PIPELINE_DEFAULTS"]

PIPELINE_DEFAULTS = {
    "max_range": 50.0, "ego_len": 5.0, "ego_wid": 2.4,
    "ground": {"iters": 300, "dist": 0.15, "seed": 1, "max_range": 30},  # av-sim uses 100; see README (RANSAC iterations)
    "h_min": 0.25, "h_max": 3.5,
    "cluster": "grid", "grid": {"cell": 0.3, "reach": 1, "min_pts": 8}, "dbscan": {"eps": 0.5, "min_pts": 4, "min_cluster": 8},
    "lshape": {"criterion": "closeness"}, "box_fit": "lshape", "ground_method": "ransac",
    "box": {"min_len": 0.3, "max_len": 12.0, "max_wid": 3.2, "min_hgt": 0.8, "max_hgt": 3.8, "max_area": 36.0},
}


def _finalize(label, min_pts):
    """Renumber clusters by first appearance and drop small ones (in place)."""
    lab = label
    valid = lab >= 0
    if not valid.any():
        return {"label": lab, "members": [], "n": 0}
    ids, first, counts = np.unique(lab[valid], return_index=True, return_counts=True)
    pos = np.nonzero(valid)[0]
    order = np.argsort(pos[first], kind="stable")
    remap = {}
    k = 0
    for oi in order:
        if counts[oi] >= min_pts:
            remap[int(ids[oi])] = k
            k += 1
    lut = np.full(int(ids.max()) + 1, -1, np.int64)
    for a, b in remap.items():
        lut[a] = b
    new = np.where(valid, lut[np.where(valid, lab, 0)], -1)
    members = [np.nonzero(new == c)[0].astype(np.int32) for c in range(k)]
    return {"label": new.astype(np.int32), "members": members, "n": k}


def cluster_grid(xyz, mask, cell=0.3, reach=1, min_pts=5):
    """Connected components of occupied BEV cells (8-neighbourhood dilated by ``reach``)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    n = len(p)
    m = np.asarray(mask, bool)
    inv = 1.0 / cell
    ix = np.floor(p[:, 0] * inv).astype(np.int64)
    iy = np.floor(p[:, 1] * inv).astype(np.int64)
    key = (ix + 32768) * 65536 + (iy + 32768)
    sel = np.nonzero(m)[0]
    label = np.full(n, -1, np.int64)
    if not len(sel):
        return _finalize(label, min_pts)
    ukeys, inv_idx = np.unique(key[sel], return_inverse=True)
    ncell = len(ukeys)
    cx = ukeys // 65536 - 32768
    cy = ukeys % 65536 - 32768
    parent = np.arange(ncell)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if not dx and not dy:
                continue
            nk = (cx + dx + 32768) * 65536 + (cy + dy + 32768)
            pos = np.minimum(np.searchsorted(ukeys, nk), ncell - 1)
            hit = np.nonzero(ukeys[pos] == nk)[0]
            for c, o in zip(hit, pos[hit]):
                ra, rb = find(c), find(o)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    roots = np.array([find(c) for c in range(ncell)])
    label[sel] = roots[inv_idx]
    return _finalize(label, min_pts)


def dbscan(xyz, mask, eps=0.5, min_pts=4, min_cluster=5):
    """TODO 3. DBSCAN in bird's-eye view (x, y only) over the points where ``mask`` is True.

    A point is a *core* point if it has at least ``min_pts`` neighbours within ``eps``
    (the point itself counts). Visit masked points in index order; each unvisited core
    point starts a new cluster that grows (breadth-first) through the neighbours of core
    points; non-core neighbours become border points of that cluster; the rest is noise
    (-1). Build ``label`` (one int per INPUT point, -1 for unmasked/noise) and finish with
    ``return _finalize(label, min_cluster)``, which renumbers clusters and drops those with
    fewer than ``min_cluster`` points. Neighbour search: ``Grid2D(xs, ys, cell=eps)`` and
    ``radius_padded(eps)`` (see nn.py), or ``scipy.spatial.cKDTree.query_ball_point``.

    Implementation: the clusters of DBSCAN are exactly the connected components of the graph whose
    nodes are the core points and whose edges join core points closer than ``eps``; border points
    then join the cluster of one core neighbour (here: the one with the smallest index, which is the
    core point the index-order breadth-first search reaches first). This gives the same partition as
    the breadth-first search without a Python loop over points.
    """
    from scipy.sparse import coo_matrix  # noqa: PLC0415
    from scipy.sparse.csgraph import connected_components  # noqa: PLC0415
    from scipy.spatial import cKDTree  # noqa: PLC0415

    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    label = np.full(len(p), -1, np.int64)
    sel = np.nonzero(np.asarray(mask, bool))[0]
    if not len(sel):
        return _finalize(label, min_cluster)
    q = p[sel, :2]  # BEV only
    k = len(q)
    pairs = cKDTree(q).query_pairs(eps, output_type="ndarray")  # all i < j with distance <= eps
    i, j = (pairs[:, 0], pairs[:, 1]) if len(pairs) else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    n_nb = 1 + np.bincount(i, minlength=k) + np.bincount(j, minlength=k)  # the point itself counts
    core = n_nb >= min_pts
    # clusters of core points = connected components of the core-core graph
    cc = core[i] & core[j]
    g = coo_matrix((np.ones(int(cc.sum())), (i[cc], j[cc])), shape=(k, k))
    _, comp = connected_components(g, directed=False)
    local = np.where(core, comp, -1)
    # border points: non-core points with at least one core neighbour take that neighbour's cluster
    src = np.r_[i, j]
    dst = np.r_[j, i]
    b = ~core[src] & core[dst]
    if b.any():
        first_core = np.full(k, k, np.int64)
        np.minimum.at(first_core, src[b], dst[b])  # smallest-index core neighbour of each border point
        border = first_core < k
        local[border] = comp[first_core[border]]
    label[sel] = local  # noise stays -1
    return _finalize(label, min_cluster)


def fit_lshape(xs, ys, step=math.pi / 180, criterion="closeness", d0=0.01):
    """TODO 4. Search-based L-shape rectangle fit (Zhang et al. 2017, closeness criterion).

    For each heading ``theta = k * step`` in [0, pi/2) (``n = round((pi/2) / step)`` values):
    project the points on ``e1 = (cos, sin)`` and ``e2 = (-sin, cos)`` -> c1, c2;
    closeness: ``d1 = min(max(c1) - c1, c1 - min(c1))``, same for d2,
    ``score = sum(1 / max(min(d1, d2), d0))``. Take the FIRST theta with the highest score;
    the rectangle spans [min, max] of c1 and c2 at that theta. Centre = the middle of both
    ranges rotated back to x, y. ``len`` is the longer side; if the e2 extent is longer,
    swap and add pi/2 to yaw; finally keep yaw in (-pi/2, pi/2] (subtract pi if larger).
    ``criterion="area"`` (smallest area) is a bonus; the tests only use "closeness".

    Returns:
        ``{x, y, len, wid, yaw, score}`` (floats).

    Bonus B criteria (Zhang et al. 2017): ``"area"`` scores ``-(extent1 * extent2)`` (smallest rectangle wins);
    ``"variance"`` assigns every point to its nearer edge and scores ``-(var(d1 on edge 1) + var(d2 on edge 2))``
    (points that hug two straight edges give small variances).
    """
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    n = int(_js_round((math.pi / 2) / step))
    theta = np.arange(n) * step
    cs, sn = np.cos(theta), np.sin(theta)
    c1 = xs[:, None] * cs[None, :] + ys[:, None] * sn[None, :]   # projection on e1 = (cos, sin), shape (pts, n)
    c2 = -xs[:, None] * sn[None, :] + ys[:, None] * cs[None, :]  # projection on e2 = (-sin, cos)
    mn1, mx1, mn2, mx2 = c1.min(0), c1.max(0), c2.min(0), c2.max(0)
    d1 = np.minimum(mx1 - c1, c1 - mn1)  # distance of each point to the nearer e1 edge
    d2 = np.minimum(mx2 - c2, c2 - mn2)
    if criterion == "closeness":
        score = np.sum(1.0 / np.maximum(np.minimum(d1, d2), d0), axis=0)
    elif criterion == "area":
        score = -(mx1 - mn1) * (mx2 - mn2)
    elif criterion == "variance":
        on1 = d1 < d2  # points closer to an e1 edge than to an e2 edge
        on2 = ~on1

        def masked_var(d, m):
            cnt = m.sum(0)
            mean = np.where(cnt > 0, (d * m).sum(0) / np.maximum(cnt, 1), 0.0)
            return np.where(cnt > 0, (((d - mean) ** 2) * m).sum(0) / np.maximum(cnt, 1), 0.0)

        score = -(masked_var(d1, on1) + masked_var(d2, on2))
    else:
        raise ValueError(f"unknown L-shape criterion: {criterion}")
    k = int(np.argmax(score))  # first theta with the best score
    ext1, ext2 = float(mx1[k] - mn1[k]), float(mx2[k] - mn2[k])
    m1, m2 = float(mn1[k] + mx1[k]) / 2, float(mn2[k] + mx2[k]) / 2
    c, s = float(cs[k]), float(sn[k])
    x, y = c * m1 - s * m2, s * m1 + c * m2  # centre rotated back to the vehicle frame
    length, width, yaw = ext1, ext2, float(theta[k])
    if ext2 > ext1:  # len is the longer side
        length, width, yaw = ext2, ext1, yaw + math.pi / 2
    if yaw > math.pi / 2:
        yaw -= math.pi
    return {"x": float(x), "y": float(y), "len": length, "wid": width, "yaw": yaw, "score": float(score[k])}


def fit_aabb(xs, ys):
    """Provided baseline: axis-aligned box (yaw 0) around the points, for the L-shape comparison."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    ex, ey = float(xs.max() - xs.min()), float(ys.max() - ys.min())
    x, y = float(xs.min() + xs.max()) / 2, float(ys.min() + ys.max()) / 2
    if ey > ex:
        return {"x": x, "y": y, "len": ey, "wid": ex, "yaw": math.pi / 2, "score": 0.0}
    return {"x": x, "y": y, "len": ex, "wid": ey, "yaw": 0.0, "score": 0.0}


def _js_round(x):
    return math.floor(x + 0.5)


def bev_corners(b):
    """Counter-clockwise BEV corners of a box dict."""
    c, s, hl, hw = math.cos(b["yaw"]), math.sin(b["yaw"]), b["len"] / 2, b["wid"] / 2
    return [(b["x"] + c * u - s * v, b["y"] + s * u + c * v) for u, v in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _clip(subject, clip):
    """TODO 5a. Sutherland-Hodgman: clip polygon ``subject`` by the CONVEX polygon ``clip``.

    Both are lists of (x, y) in counter-clockwise order. For each clip edge a -> b keep the
    part of the current polygon on the LEFT of the edge (cross product >= 0), adding the
    intersection point whenever a polygon edge crosses the clip edge. Returns the list of
    vertices of the intersection (may be empty).
    """
    out = [tuple(v) for v in subject]
    nc = len(clip)
    for e in range(nc):
        if not out:
            break
        ax, ay = clip[e]
        bx, by = clip[(e + 1) % nc]

        def side(pt):  # > 0: left of a -> b (inside a CCW convex polygon), < 0: right
            return (bx - ax) * (pt[1] - ay) - (by - ay) * (pt[0] - ax)

        poly, out = out, []
        for k in range(len(poly)):
            cur, prev = poly[k], poly[k - 1]
            sc, sp = side(cur), side(prev)
            if sc >= 0:
                if sp < 0:  # entering: add the crossing point, then the vertex
                    t = sp / (sp - sc)
                    out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif sp >= 0:  # leaving: add only the crossing point
                t = sp / (sp - sc)
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
    return out


def _poly_area(poly):
    """Shoelace area (absolute value) of a simple polygon."""
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for k in range(len(poly)):
        x0, y0 = poly[k - 1]
        x1, y1 = poly[k]
        s += x0 * y1 - x1 * y0
    return abs(s) / 2


def iou_bev(a, b) -> float:
    """TODO 5b. BEV IoU of two rotated rectangles (dicts with x, y, len, wid, yaw).

    intersection polygon = ``_clip(bev_corners(a), bev_corners(b))``; its area by the
    shoelace formula (0 if fewer than 3 vertices); ``IoU = inter / (area_a + area_b - inter)``.
    Optional speed-up: return 0 early when the centres are far apart.
    """
    # two rectangles cannot overlap when their centres are farther apart than the sum of the half diagonals
    reach = (math.hypot(a["len"], a["wid"]) + math.hypot(b["len"], b["wid"])) / 2
    if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > reach:
        return 0.0
    inter = _poly_area(_clip(bev_corners(a), bev_corners(b)))
    union = a["len"] * a["wid"] + b["len"] * b["wid"] - inter
    return float(inter / union) if union > 0 else 0.0


def points_in_box(xyz, b, margin=0.0):
    """Boolean mask of points inside a 3D box (z = centre)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    dx, dy, dz = p[:, 0] - b["x"], p[:, 1] - b["y"], p[:, 2] - b["z"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= b["len"] / 2 + margin) & (np.abs(v) <= b["wid"] / 2 + margin) & (np.abs(dz) <= b["hgt"] / 2 + margin)


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = dict(base[k], **v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def patchwork_ground(xyz):
    """Optional ground step with Patchwork++ (``pip install pypatchworkpp``, BSD-2).

    Returns the same keys as :func:`ransac_ground` (the plane is a least-squares fit to the
    Patchwork++ ground points, used for box z and ``height``) plus ``nonground`` (bool mask).
    Raises ImportError with an install hint when the package is missing.
    """
    try:
        import pypatchworkpp  # noqa: PLC0415 - optional dependency
    except ImportError as exc:
        raise ImportError("Patchwork++ is optional: pip install pypatchworkpp (then rerun with --ground patchwork)") from exc
    p = np.asarray(xyz, np.float32).reshape(-1, 3)
    pp = pypatchworkpp.patchworkpp(pypatchworkpp.Parameters())
    pts = np.zeros((len(p), 4), np.float32)
    pts[:, :3] = p
    pp.estimateGround(pts)
    gi = np.asarray(pp.getGroundIndices(), np.int64)
    nonground = np.ones(len(p), bool)
    nonground[gi] = False
    q = p[gi].astype(np.float64)
    if len(q) >= 3:
        A = np.column_stack([q[:, 0], q[:, 1], np.ones(len(q))])
        (a1, b1, c1), *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
    else:
        a1 = b1 = 0.0
        c1 = float(np.percentile(p[:, 2], 5)) if len(p) else 0.0
    L = math.sqrt(a1 * a1 + b1 * b1 + 1)
    normal, d = [-a1 / L, -b1 / L, 1 / L], -c1 / L
    pd = p.astype(np.float64)
    height = (normal[0] * pd[:, 0] + normal[1] * pd[:, 1] + normal[2] * pd[:, 2] + d).astype(np.float32)
    return {"normal": normal, "d": d, "inliers": int(len(gi)), "candidates": int(len(p)), "height": height, "nonground": nonground}


def run_pipeline(xyz, **opts):
    """crop -> ground -> height filter -> clustering -> box fit -> size filter.

    Options (see ``PIPELINE_DEFAULTS``): ``cluster`` "grid"|"dbscan", ``box_fit`` "lshape"|"aabb",
    ``ground_method`` "ransac"|"patchwork", ``ground_result`` (a precomputed ground dict, to
    reuse one ground fit across a sweep). Returns detections, stages (name, count, ms) and masks."""
    o = _merge(PIPELINE_DEFAULTS, opts)
    p32 = np.asarray(xyz, np.float32).reshape(-1, 3)
    p = p32.astype(np.float64)
    n = len(p)
    stages = []
    t = [time.perf_counter()]
    t_start = t[0]

    def lap(name, count):
        t1 = time.perf_counter()
        stages.append({"name": name, "count": int(count), "ms": (t1 - t[0]) * 1000})
        t[0] = t1

    lap("input", n)
    kept = (p[:, 0] ** 2 + p[:, 1] ** 2 <= o["max_range"] ** 2) & ~((np.abs(p[:, 0]) < o["ego_len"] / 2) & (np.abs(p[:, 1]) < o["ego_wid"] / 2))
    lap("crop", kept.sum())
    if o.get("ground_result") is not None:
        g = o["ground_result"]
    elif o["ground_method"] == "patchwork":
        g = patchwork_ground(p32)
    else:
        g = ransac_ground(p32, **o["ground"])
    h = g["height"]
    ground = kept & (h < o["h_min"])
    obj = kept & (h >= o["h_min"]) & (h <= o["h_max"])
    if "nonground" in g:  # Patchwork++ decides ground per point; the plane only gives box z
        obj = kept & g["nonground"] & (h <= o["h_max"])
        ground = kept & ~g["nonground"]
    lap("ground", obj.sum())
    cl = dbscan(p32, obj, **o["dbscan"]) if o["cluster"] == "dbscan" else cluster_grid(p32, obj, **o["grid"])
    lap("cluster", cl["n"])
    raw = []
    for k, idx in enumerate(cl["members"]):
        r = fit_aabb(p[idx, 0], p[idx, 1]) if o["box_fit"] == "aabb" else fit_lshape(p[idx, 0], p[idx, 1], **o["lshape"])
        zg = plane_z(g, r["x"], r["y"])
        hgt = max(0.1, float(p32[idx, 2].max()) - zg)
        raw.append({"x": r["x"], "y": r["y"], "z": zg + hgt / 2, "len": max(r["len"], 0.1), "wid": max(r["wid"], 0.1), "hgt": hgt,
                    "yaw": r["yaw"], "points": int(len(idx)), "cluster": k})
    lap("boxes", len(raw))
    bo = o["box"]
    dets = [d for d in raw if bo["min_len"] <= d["len"] <= bo["max_len"] and d["wid"] <= bo["max_wid"]
            and bo["min_hgt"] <= d["hgt"] <= bo["max_hgt"] and d["len"] * d["wid"] <= bo["max_area"]]
    lap("filter", len(dets))
    return {"detections": dets, "raw_boxes": raw, "ground": {"normal": g["normal"], "d": g["d"]}, "stages": stages,
            "masks": {"kept": kept, "ground": ground, "object": obj}, "label": cl["label"], "height": h,
            "total_ms": (time.perf_counter() - t_start) * 1000}


def evaluate_detections(dets, gts, max_dist=2.0, min_iou=0.0, max_range=math.inf):
    """TODO 6. Match detections to ground truth and score them.

    1. keep detections D and labels G whose centre is within ``max_range`` of the origin;
    2. cost[i][j] = BEV centre distance hypot(dx, dy); use ``math.inf`` (forbidden) when the
       distance is > ``max_dist`` or (if ``min_iou > 0``) ``iou_bev < min_iou``;
    3. ``hungarian(cost)["pairs"]`` gives the optimal one-to-one matches (inf pairs dropped);
    4. tp = list of ``{"det": det index, "gt": gt index, "iou": iou_bev, "dist": distance}``
       (indices into the ORIGINAL lists); fp = unmatched detection indices in D;
       fn = unmatched label indices in G;
    5. precision = TP / (TP + FP), recall = TP / (TP + FN), mean_iou = mean IoU over TP
       (each 0.0 when its denominator is 0).

    Returns:
        ``{"tp", "fp", "fn", "precision", "recall", "mean_iou"}``.
    """
    D = [i for i, d in enumerate(dets) if math.hypot(d["x"], d["y"]) <= max_range]
    G = [j for j, g in enumerate(gts) if math.hypot(g["x"], g["y"]) <= max_range]
    pairs = []
    if D and G:
        dx = np.array([dets[i]["x"] for i in D])[:, None] - np.array([gts[j]["x"] for j in G])[None, :]
        dy = np.array([dets[i]["y"] for i in D])[:, None] - np.array([gts[j]["y"] for j in G])[None, :]
        dist = np.hypot(dx, dy)
        cost = np.where(dist <= max_dist, dist, math.inf)  # gate: farther than max_dist is forbidden
        if min_iou > 0:
            for r, c in zip(*np.nonzero(np.isfinite(cost))):
                if iou_bev(dets[D[r]], gts[G[c]]) < min_iou:
                    cost[r, c] = math.inf
        if np.isfinite(cost).any():
            pairs = hungarian(cost.tolist())["pairs"]  # optimal one-to-one assignment, forbidden pairs dropped
    tp = [{"det": D[r], "gt": G[c], "iou": iou_bev(dets[D[r]], gts[G[c]]), "dist": float(dist[r, c])} for r, c in pairs]
    used_d = {m["det"] for m in tp}
    used_g = {m["gt"] for m in tp}
    fp = [i for i in D if i not in used_d]
    fn = [j for j in G if j not in used_g]
    ntp = len(tp)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": ntp / (ntp + len(fp)) if ntp + len(fp) else 0.0,
            "recall": ntp / (ntp + len(fn)) if ntp + len(fn) else 0.0,
            "mean_iou": float(sum(m["iou"] for m in tp) / ntp) if ntp else 0.0}


def visible_labels(xyz, labels, min_points=5):
    """Labels with at least ``min_points`` LiDAR points inside; returns ``(visible, counts)``."""
    counts = [int(points_in_box(xyz, b).sum()) for b in labels]
    return [b for b, c in zip(labels, counts) if c >= min_points], counts
