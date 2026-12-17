"""Mesh builders: road ribbons, extruded buildings with Nigerian-style roofs, water, ground.

All inputs are 2D points in tile-local metres (x east, z north); output vertices are (x, y, z).
"""
from __future__ import annotations
import math
import numpy as np
import mapbox_earcut as earcut

UP = np.array([0.0, 1.0, 0.0])


def orient(pos: np.ndarray, idx: np.ndarray, want) -> np.ndarray:
    """Flip triangles whose normal points away from `want` ((3,) or (M,3))."""
    idx = np.asarray(idx, dtype=np.int64).reshape(-1, 3)
    if len(idx) == 0:
        return idx
    t = pos[idx]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    w = np.broadcast_to(np.asarray(want, dtype=np.float64), n.shape)
    bad = (n * w).sum(1) < 0
    idx = idx.copy()
    idx[bad] = idx[bad][:, ::-1]
    return idx


def triangulate(rings: list[np.ndarray]) -> np.ndarray:
    """Earcut a polygon (exterior + holes), returns (M,3) indices into the concatenated rings."""
    verts = np.concatenate(rings).astype(np.float64)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    tri = earcut.triangulate_float64(verts, ends)
    return np.asarray(tri, dtype=np.int64).reshape(-1, 3)


def clean_ring(coords) -> np.ndarray:
    a = np.asarray(coords, dtype=np.float64)[:, :2]
    if len(a) > 1 and np.allclose(a[0], a[-1]):
        a = a[:-1]
    if len(a) < 3:
        return a
    keep = np.ones(len(a), bool)
    d = np.linalg.norm(np.diff(np.vstack([a, a[:1]]), axis=0), axis=1)
    keep[1:] &= d[:-1] > 0.05
    return a[keep]


def ring_area(a: np.ndarray) -> float:
    x, z = a[:, 0], a[:, 1]
    return 0.5 * float(np.dot(x, np.roll(z, -1)) - np.dot(np.roll(x, -1), z))


# ---------------------------------------------------------------- roads

def ribbon(line: np.ndarray, width: float, y: float, offset: float = 0.0):
    """Flat strip along a polyline. `offset` shifts it sideways (+ = right of travel direction)."""
    p = np.asarray(line, dtype=np.float64)[:, :2]
    if len(p) < 2:
        return None
    d = np.diff(p, axis=0)
    ln = np.linalg.norm(d, axis=1)
    keep = np.concatenate([[True], ln > 0.01])
    p = p[keep]
    if len(p) < 2:
        return None
    d = np.diff(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    right = np.stack([d[:, 1], -d[:, 0]], axis=1)  # right of travel in x-east/z-north
    n = np.zeros_like(p)
    n[0], n[-1] = right[0], right[-1]
    if len(p) > 2:
        m = right[:-1] + right[1:]
        ml = np.linalg.norm(m, axis=1, keepdims=True)
        ml[ml < 1e-6] = 1
        m /= ml
        cos = (m * right[:-1]).sum(1, keepdims=True)
        n[1:-1] = m / np.clip(cos, 0.35, None)  # miter, limited on sharp bends
    half = width / 2
    left_pts = p + n * (offset - half)
    right_pts = p + n * (offset + half)
    k = len(p)
    pos = np.zeros((2 * k, 3))
    pos[0::2, 0], pos[0::2, 2] = left_pts[:, 0], left_pts[:, 1]
    pos[1::2, 0], pos[1::2, 2] = right_pts[:, 0], right_pts[:, 1]
    pos[:, 1] = y
    i = np.arange(k - 1) * 2
    idx = np.concatenate([np.stack([i, i + 2, i + 1], 1), np.stack([i + 1, i + 2, i + 3], 1)])
    return pos, orient(pos, idx, UP)


def dashes(line: np.ndarray, width: float, y: float, dash=3.0, gap=6.0, offset=0.0):
    """Painted dashed line along a polyline (centre line)."""
    p = np.asarray(line, dtype=np.float64)[:, :2]
    seg = np.diff(p, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    total = float(ln.sum())
    if total < dash:
        return None
    cum = np.concatenate([[0], np.cumsum(ln)])
    out_pos, out_idx, base = [], [], 0
    s = gap / 2
    while s + dash < total:
        a, b = s, s + dash
        pts = [np.array([np.interp(a, cum, p[:, 0]), np.interp(a, cum, p[:, 1])])]
        for j in range(1, len(p) - 1):
            if a < cum[j] < b:
                pts.append(p[j])
        pts.append(np.array([np.interp(b, cum, p[:, 0]), np.interp(b, cum, p[:, 1])]))
        r = ribbon(np.array(pts), width, y, offset)
        if r:
            out_pos.append(r[0]); out_idx.append(r[1] + base); base += len(r[0])
        s += dash + gap
    if not out_pos:
        return None
    return np.concatenate(out_pos), np.concatenate(out_idx)


# ---------------------------------------------------------------- buildings

def extrude(rings: list[np.ndarray], height: float, base: float = 0.0):
    """Walls (flat-shaded quads) + flat roof. rings[0] exterior, rest holes. Returns walls, roof."""
    wall_pos, wall_idx, k = [], [], 0
    for ri, r in enumerate(rings):
        a = r
        b = np.roll(r, -1, axis=0)
        for (x0, z0), (x1, z1) in zip(a, b):
            q = np.array([[x0, base, z0], [x1, base, z1], [x1, base + height, z1], [x0, base + height, z0]])
            out = np.array([z1 - z0, 0.0, -(x1 - x0)])  # right of edge direction
            if (ring_area(r) > 0) == (ri == 0):
                pass  # CCW exterior / CW hole: outward is right of travel
            else:
                out = -out
            idx = orient(q, np.array([[0, 1, 2], [0, 2, 3]]), out)
            wall_pos.append(q); wall_idx.append(idx + k); k += 4
    flat = triangulate(rings)
    verts = np.concatenate(rings)
    roof_pos = np.column_stack([verts[:, 0], np.full(len(verts), base + height), verts[:, 1]])
    roof_idx = orient(roof_pos, flat, UP)
    walls = (np.concatenate(wall_pos), np.concatenate(wall_idx)) if wall_pos else None
    return walls, (roof_pos, roof_idx)


def wall_normals(pos, idx):
    """Flat normals for quads built by extrude (4 verts each)."""
    n = np.zeros_like(pos)
    t = pos[idx]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fn /= np.clip(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9, None)
    for k in range(3):
        n[idx[:, k]] = fn
    return n


def hip_roof(rect: np.ndarray, eave: float, rise: float, overhang: float = 0.4):
    """Hipped zinc roof over a rectangle (4 corners in order). Common on Nigerian bungalows."""
    c = rect.mean(0)
    e = rect - c
    e = c + e * (1 + overhang / max(1.0, np.linalg.norm(e, axis=1).mean()))
    l0 = np.linalg.norm(e[1] - e[0]); l1 = np.linalg.norm(e[2] - e[1])
    if l0 >= l1:
        axis = (e[1] - e[0]) / l0; half = (l0 - l1) / 2
    else:
        axis = (e[2] - e[1]) / l1; half = (l1 - l0) / 2
    r0 = c - axis * half; r1 = c + axis * half
    top = eave + rise
    pts = np.array([[*e[0]], [*e[1]], [*e[2]], [*e[3]]])
    v = [[p[0], eave, p[1]] for p in pts] + [[r0[0], top, r0[1]], [r1[0], top, r1[1]]]
    pos = np.array(v, dtype=np.float64)
    # Pair each eave corner with the nearer ridge end to build 4 faces (2 trapezoids, 2 triangles).
    near = [4 if np.linalg.norm(p - r0) < np.linalg.norm(p - r1) else 5 for p in pts]
    tris = []
    for i in range(4):
        j = (i + 1) % 4
        a, b = near[i], near[j]
        if a == b:
            tris.append([i, j, a])
        else:
            tris += [[i, j, b], [i, b, a]]
    tris = np.array(tris)
    # Flat-shade: duplicate vertices per triangle, orient up/outward.
    fp = pos[tris].reshape(-1, 3)
    fi = np.arange(len(fp)).reshape(-1, 3)
    centre = np.array([c[0], eave, c[1]])
    want = (fp[fi].mean(1) - centre) * np.array([1, 0, 1]) + np.array([0, 2.0, 0])
    fi = orient(fp, fi, want)
    return fp, fi


def min_rect(ring: np.ndarray):
    """Minimum-area bounding rectangle (rotating calipers over hull edges)."""
    from shapely.geometry import Polygon
    mr = Polygon(ring).minimum_rotated_rectangle
    if mr.geom_type != "Polygon":
        return None, 0.0
    return np.asarray(mr.exterior.coords)[:4], mr.area


# ---------------------------------------------------------------- flat things

def flat_polygon(rings: list[np.ndarray], y: float):
    tri = triangulate(rings)
    v = np.concatenate(rings)
    pos = np.column_stack([v[:, 0], np.full(len(v), y), v[:, 1]])
    return pos, orient(pos, tri, UP)


def quad(x0, z0, x1, z1, y):
    pos = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], dtype=np.float64)
    return pos, orient(pos, np.array([[0, 1, 2], [0, 2, 3]]), UP)


def box(cx, cz, w, d, h, y=0.0, yaw=0.0):
    """Closed box, flat shaded. w along x, d along z before yaw (radians)."""
    hw, hd = w / 2, d / 2
    corners = np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]])
    cs, sn = math.cos(yaw), math.sin(yaw)
    rc = corners @ np.array([[cs, -sn], [sn, cs]]).T + [cx, cz]
    walls, roof = extrude([rc], h, y)
    bottom = (roof[0] * [1, 0, 1] + [0, y, 0], orient(roof[0] * [1, 0, 1] + [0, y, 0], roof[1], -UP))
    return walls, roof, bottom
