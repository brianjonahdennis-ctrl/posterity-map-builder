"""Real building types for named places (Hydra, 2026-12-16: "a church should be a church building, a school
too, markets etc."). Overture places (CDLA Permissive 2.0) give a name, a category and a point; the point is
matched to the building outline it sits on (or the nearest within MATCH_M), and that building is drawn as
its type instead of a plain block:

  church     cream walls, steep gable roof, bell tower with a pyramid spire and a cross
  mosque     white walls, flat roof, green dome, slender minaret with a small dome
  school     long cream blocks, zinc hip roof, low boundary wall around the plot, flagpole
  market     no walls: rows of stalls on posts under rusty corrugated roofs over the footprint
  hospital   white walls, flat roof, a blue board with a white H on posts (no Red Cross emblem: protected)
  fuel       canopy on columns over pump islands, small kiosk; generic colours, no brand
  generic    anything else keeps the normal building

All geometry is plain triangles in the tile's local metres, flat shaded, coloured per vertex, added to the
tile's "props" part (one draw call). Names travel in the road file ("pl") for signs and mission pins.
"""
from __future__ import annotations

import math

import numpy as np

from . import meshes as M

MATCH_M = 25.0

CHURCH_WORDS = ("church", "cathedral", "chapel", "parish", "assembly", "ministr", "redeemed", "winners",
                "deeper life", "baptist", "methodist", "anglican", "catholic", "pentecostal", "christ apostolic",
                "cherubim", "seraphim", "celestial", "evangel")
MOSQUE_WORDS = ("mosque", "masjid", "jumu", "jama'at", "jamaat", "islamic centre", "islamic center", "juma")
MARKET_WORDS = (" market", "market ", "kasuwa", "oja ", "ọja")


def classify(name: str | None, category: str | None) -> str | None:
    n = f" {(name or '').lower()} "
    c = (category or "").lower()
    if any(w in n for w in MOSQUE_WORDS) or "mosque" in c:
        return "mosque"
    if c == "christian_place_of_worship" or any(w in n for w in CHURCH_WORDS) and c in ("religious_organization", ""):
        return "church"
    if c in ("market", "farmers_market") or any(w in n for w in MARKET_WORDS):
        return "market"
    if c in ("hospital", "primary_care_or_general_clinic", "health_care", "pediatric_clinic") \
            or " hospital" in n or " clinic" in n:
        return "hospital"
    if c == "gas_station" or " filling station" in n or " petrol station" in n:
        return "fuel"
    if c in ("elementary_school", "high_school", "middle_school", "preschool", "place_of_learning", "education",
             "specialty_school", "college_university") or " school" in n or " college" in n:
        return "school"
    return None


# ------------------------------------------------------------------------------------------- colours (linear-ish 0..1)

CREAM = (0.86, 0.80, 0.66)
WHITE = (0.90, 0.90, 0.87)
STONE = (0.62, 0.58, 0.52)
GREEN_DOME = (0.10, 0.42, 0.24)
GOLD = (0.78, 0.62, 0.22)
ROOF_RED = (0.48, 0.17, 0.12)
ZINC = (0.55, 0.56, 0.56)
RUST = (0.45, 0.25, 0.14)
WOOD = (0.35, 0.24, 0.15)
DARK = (0.12, 0.12, 0.12)
BLUE = (0.10, 0.28, 0.62)
CANOPY = (0.85, 0.85, 0.82)
CANOPY_BAND = (0.12, 0.45, 0.30)
METAL = (0.40, 0.40, 0.42)


class Mesh:
    """Small triangle soup with per-vertex colour; flat shaded on add."""

    def __init__(self):
        self.pos, self.idx, self.col = [], [], []
        self.n = 0

    def add(self, pos, idx, colour):
        pos = np.asarray(pos, dtype=np.float64); idx = np.asarray(idx, dtype=np.int64).reshape(-1, 3)
        if len(pos) == 0 or len(idx) == 0:
            return
        # flat shading: one vertex per triangle corner
        p = pos[idx].reshape(-1, 3)
        self.pos.append(p); self.idx.append(np.arange(len(p)).reshape(-1, 3) + self.n)
        self.col.append(np.tile(np.asarray(colour, dtype=np.float64), (len(p), 1)))
        self.n += len(p)

    def box(self, cx, cz, w, d, h, y, yaw, colour):
        walls, roof, bottom = M.box(cx, cz, w, d, h, y, yaw)
        for part in (walls, roof):
            if part:
                self.add(part[0], part[1], colour)

    def prism(self, ring, y0, y1, colour, cap=True):
        """Vertical walls on a ring (tile-local x,z) from y0 to y1, optional flat top."""
        walls, roof = M.extrude([np.asarray(ring)], y1 - y0, y0)
        if walls:
            self.add(walls[0], walls[1], colour)
        if cap:
            self.add(roof[0], roof[1], colour)

    def cylinder(self, cx, cz, r, y0, y1, colour, sides=10, cap=True):
        a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
        ring = np.column_stack([cx + r * np.cos(a), cz + r * np.sin(a)])
        self.prism(ring, y0, y1, colour, cap)

    def pyramid(self, cx, cz, r, y0, h, colour, sides=4, rot=math.pi / 4):
        a = np.linspace(0, 2 * math.pi, sides, endpoint=False) + rot
        base = [[cx + r * math.cos(t), y0, cz + r * math.sin(t)] for t in a]
        pos = np.array(base + [[cx, y0 + h, cz]])
        idx = [[i, sides, (i + 1) % sides] for i in range(sides)]
        idx = M.orient(pos, np.array(idx), _outward(pos, np.array(idx), [cx, y0, cz]))
        self.add(pos, idx, colour)

    def dome(self, cx, cz, r, y0, colour, sides=14, rings=5):
        """Hemisphere (slightly raised onion profile) on a short drum."""
        pts, idx = [], []
        for j in range(rings + 1):
            phi = (math.pi / 2) * j / rings
            rr = r * math.cos(phi) * (1.0 + 0.12 * math.sin(phi * 2))
            yy = y0 + r * 1.1 * math.sin(phi)
            for i in range(sides):
                t = 2 * math.pi * i / sides
                pts.append([cx + rr * math.cos(t), yy, cz + rr * math.sin(t)])
        for j in range(rings):
            for i in range(sides):
                a = j * sides + i; b = j * sides + (i + 1) % sides
                c = (j + 1) * sides + (i + 1) % sides; d = (j + 1) * sides + i
                idx += [[a, b, c], [a, c, d]]
        pos = np.array(pts); idx = np.array(idx)
        idx = M.orient(pos, idx, _outward(pos, idx, [cx, y0, cz]))
        self.add(pos, idx, colour)

    def gable(self, rect, eave, rise, colour, overhang=0.5):
        """Gable roof along the rectangle's long axis: two slopes + two triangular ends."""
        e = np.asarray(rect, dtype=np.float64)
        c = e.mean(0)
        l0 = np.linalg.norm(e[1] - e[0]); l1 = np.linalg.norm(e[2] - e[1])
        if l0 < l1:
            e = np.roll(e, -1, axis=0); l0, l1 = l1, l0
        ax = (e[1] - e[0]) / max(l0, 1e-6); sd = (e[3] - e[0]) / max(l1, 1e-6)
        h0 = c - ax * (l0 / 2 + overhang); h1 = c + ax * (l0 / 2 + overhang)
        w = l1 / 2 + overhang
        a0, a1 = h0 - sd * w, h1 - sd * w
        b0, b1 = h0 + sd * w, h1 + sd * w
        r0, r1 = h0, h1
        P = lambda p, y: [p[0], y, p[1]]
        pos = np.array([P(a0, eave), P(a1, eave), P(r1, eave + rise), P(r0, eave + rise),
                        P(b0, eave), P(b1, eave), P(r1, eave + rise), P(r0, eave + rise)])
        idx = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]])
        idx = M.orient(pos, idx, _outward(pos, idx, [c[0], eave, c[1]]) + np.array([0, 1.0, 0]))
        self.add(pos, idx, colour)
        # end gables
        ends = np.array([P(a0, eave), P(b0, eave), P(r0, eave + rise), P(a1, eave), P(b1, eave), P(r1, eave + rise)])
        eidx = np.array([[0, 1, 2], [3, 4, 5]])
        eidx = M.orient(ends, eidx, _outward(ends, eidx, [c[0], eave, c[1]]))
        self.add(ends, eidx, CREAM)

    def arrays(self):
        if not self.pos:
            return None
        pos = np.concatenate(self.pos); idx = np.concatenate(self.idx); col = np.concatenate(self.col)
        return pos, idx, col, M.wall_normals(pos, idx)


def _outward(pos, idx, centre):
    """Per-triangle 'want' direction: away from a centre point (for orient)."""
    tc = pos[idx].mean(1)
    v = tc - np.asarray(centre, dtype=np.float64)
    return v


FRONT = {"dir": None}   # set by build.py per building: unit vector (x, z) from the building to its nearest road


def _rect_frame(ring):
    rect, area = M.min_rect(np.asarray(ring))
    if rect is None:
        return None
    e = np.asarray(rect)
    l0 = np.linalg.norm(e[1] - e[0]); l1 = np.linalg.norm(e[2] - e[1])
    if l0 < l1:
        e = np.roll(e, -1, axis=0); l0, l1 = l1, l0
    ax = (e[1] - e[0]) / max(l0, 1e-6); sd = (e[3] - e[0]) / max(l1, 1e-6)
    f = FRONT["dir"]
    if f is not None:
        # put the street on the -sd side (canopies, signs and gates use -sd); if the road is off a short end,
        # swap the axes so the front is the side that faces it
        if abs(np.dot(ax, f)) > abs(np.dot(sd, f)):
            ax, sd = sd, ax; l0, l1 = l1, l0
        if np.dot(sd, f) > 0:
            sd = -sd
    return e, e.mean(0), ax, sd, l0, l1


# ------------------------------------------------------------------------------------------- builders
# Each returns (draw_normal_walls, wall_colour or None, roof_kind) and adds its extra pieces to `m`.
# roof_kind: "flat" | "none" (the archetype drew its own roof) | "hip"

def church(m: Mesh, ring, h, seed):
    f = _rect_frame(ring)
    eave = max(h, 7.0)
    if f is None:
        return True, CREAM, "flat", eave
    e, c, ax, sd, l0, l1 = f
    m.gable(e, eave, min(0.55 * l1, 7.0), ROOF_RED if seed % 2 else ZINC)
    # bell tower at the front (one short end), outside the hall
    t = min(max(l1 * 0.32, 3.0), 6.0)
    front = c - ax * (l0 / 2 + t / 2 - 0.3)
    th = eave + max(6.0, l1 * 0.6)
    yaw = math.atan2(ax[1], ax[0])
    m.box(front[0], front[1], t, t, th, 0.0, -yaw, CREAM)
    m.pyramid(front[0], front[1], t * 0.72, th, t * 1.6, ROOF_RED if seed % 2 else STONE, 4, -yaw + math.pi / 4)
    top = th + t * 1.6
    m.box(front[0], front[1], 0.18, 0.18, 2.2, top, -yaw, DARK)            # cross upright
    m.box(front[0], front[1], 1.2, 0.18, 0.18, top + 1.3, -yaw, DARK)      # cross arm
    return True, CREAM, "none", eave


def mosque(m: Mesh, ring, h, seed):
    f = _rect_frame(ring)
    eave = max(h, 6.0)
    if f is None:
        return True, WHITE, "flat", eave
    e, c, ax, sd, l0, l1 = f
    r = min(l1 * 0.32, 9.0)
    m.cylinder(c[0], c[1], r * 0.92, eave, eave + r * 0.35, WHITE, 16)        # drum
    m.dome(c[0], c[1], r, eave + r * 0.35, GREEN_DOME if seed % 3 else GOLD, 16, 6)
    m.cylinder(c[0], c[1], 0.08, eave + r * 1.45, eave + r * 1.45 + 1.6, GOLD, 6)   # finial
    # minaret at a corner, a little outside the hall
    corner = e[0] - ax * 1.5 - sd * 1.5
    mh = min(eave + max(12.0, l0 * 0.5), 32.0)
    m.cylinder(corner[0], corner[1], 1.3, 0.0, mh, WHITE, 10)
    m.cylinder(corner[0], corner[1], 1.8, mh * 0.72, mh * 0.72 + 0.6, WHITE, 10)    # balcony
    m.dome(corner[0], corner[1], 1.3, mh, GREEN_DOME if seed % 3 else GOLD, 10, 4)
    return True, WHITE, "flat", eave


def school(m: Mesh, ring, h, seed):
    eave = max(min(h, 7.0), 3.6)
    from shapely.geometry import Polygon
    poly = Polygon(ring)
    if poly.is_valid and poly.area > 40:
        fence = poly.buffer(7.0, join_style=2).exterior
        pts = np.asarray(fence.coords)[:-1]
        # low boundary wall, broken by a gate gap on the longest side
        n = len(pts)
        lens = [np.linalg.norm(pts[(i + 1) % n] - pts[i]) for i in range(n)]
        gate = int(np.argmax(lens))
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            if i == gate:
                mid = (a + b) / 2; d = (b - a) / max(lens[i], 1e-6)
                for s, t in ((a, mid - d * 2.5), (mid + d * 2.5, b)):
                    _wall_clear(m, s, t, 1.6, 0.25, CREAM)
                for p in (mid - d * 2.6, mid + d * 2.6):                       # gate pillars
                    if _clear_of_roads(p, 0.5):
                        m.box(p[0], p[1], 0.6, 0.6, 2.2, 0.0, 0.0, BLUE)
            else:
                _wall_clear(m, a, b, 1.6, 0.25, CREAM)
        f = _rect_frame(ring)
        if f:
            e, c, ax, sd, l0, l1 = f
            pole = c + sd * (l1 / 2 + 4.0)
            if not _clear_of_roads(pole, 1.0):
                return True, CREAM, "hip", eave
            m.cylinder(pole[0], pole[1], 0.07, 0.0, 8.0, METAL, 6)
            m.box(pole[0] + 0.6, pole[1], 1.2, 0.04, 0.8, 7.0, 0.0, (0.0, 0.53, 0.32))   # green-white-green flag
            m.box(pole[0] + 0.6, pole[1], 0.4, 0.05, 0.8, 7.0, 0.0, WHITE)
    return True, CREAM, "hip", eave


def market(m: Mesh, ring, h, seed):
    """Rows of open stalls under corrugated roofs, filling the footprint."""
    f = _rect_frame(ring)
    if f is None:
        return True, CREAM, "flat", h
    from shapely.geometry import Point, Polygon
    poly = Polygon(ring)
    e, c, ax, sd, l0, l1 = f
    yaw = math.atan2(ax[1], ax[0])
    step_a, step_s = 3.2, 6.0            # stall width, row pitch (stall 3 m deep + 3 m aisle)
    na, ns = max(1, int(l0 // step_a)), max(1, int(l1 // step_s))
    k = 0
    for j in range(ns):
        for i in range(na):
            p = c + ax * ((i + 0.5) * step_a - l0 / 2) + sd * ((j + 0.5) * step_s - l1 / 2)
            if not poly.contains(Point(p)):
                continue
            k += 1
            roof_h = 2.6 + 0.25 * ((seed + k) % 3)
            for dx, dz in ((-1.45, -1.4), (1.45, -1.4), (-1.45, 1.4), (1.45, 1.4)):
                q = p + ax * dx + sd * dz
                m.box(q[0], q[1], 0.12, 0.12, roof_h, 0.0, -yaw, WOOD)
            m.box(p[0], p[1], 3.2, 3.2, 0.06, roof_h, -yaw, RUST if (seed + k) % 4 else ZINC)   # roof sheet
            m.box(p[0] - sd[0] * 1.0, p[1] - sd[1] * 1.0, 2.8, 0.9, 0.9, 0.0, -yaw, WOOD)     # counter
    return False, None, "none", 3.0


def hospital(m: Mesh, ring, h, seed):
    f = _rect_frame(ring)
    eave = max(h, 7.0)
    if f:
        e, c, ax, sd, l0, l1 = f
        yaw = math.atan2(ax[1], ax[0])
        p = c - sd * (l1 / 2 + 3.0)
        for dx in (-1.2, 1.2):
            q = p + ax * dx
            m.box(q[0], q[1], 0.12, 0.12, 3.4, 0.0, -yaw, METAL)
        m.box(p[0], p[1], 3.2, 0.12, 2.0, 2.2, -yaw, BLUE)                # sign board
        _letter_h(m, p, ax, sd, 0.12, 2.45, 1.5, yaw)
        top = c + sd * (l1 / 2 - 1.0)
        m.box(top[0], top[1], 4.0, 0.2, 3.4, eave, -yaw, BLUE)             # roof sign
        _letter_h(m, top, ax, sd, 0.2, eave + 0.4, 2.6, yaw)
    return True, WHITE, "flat", eave


def fuel(m: Mesh, ring, h, seed):
    """Canopy over pump islands; the mapped building becomes the small kiosk behind."""
    f = _rect_frame(ring)
    if f is None:
        return True, WHITE, "flat", min(h, 4.0)
    e, c, ax, sd, l0, l1 = f
    yaw = math.atan2(ax[1], ax[0])
    cp = c - sd * (l1 / 2 + 6.0)             # canopy over the forecourt, street side of the kiosk
    cw, cd, ch = 16.0, 9.0, 5.2
    for dx in (-5.0, 5.0):
        q = cp + ax * dx
        m.box(q[0], q[1], 0.5, 0.5, ch, 0.0, -yaw, CANOPY)
        for dz in (-1.2, 1.2):                                            # pumps
            r = q + sd * dz
            m.box(r[0], r[1], 0.6, 0.45, 1.6, 0.25, -yaw, WHITE)
        m.box(q[0], q[1], 1.2, 3.6, 0.25, 0.0, -yaw, STONE)              # island kerb
    m.box(cp[0], cp[1], cw, cd, 0.7, ch, -yaw, CANOPY)                   # canopy slab
    m.box(cp[0], cp[1], cw + 0.1, cd + 0.1, 0.3, ch + 0.2, -yaw, CANOPY_BAND)
    return True, WHITE, "flat", min(max(h, 3.0), 4.5)


def _letter_h(m, p, ax, sd, board, y, size, yaw):
    """White H standing proud of both faces of a board (thickness `board`), bottom at y, height size."""
    t = size * 0.2
    for face in (-1, 1):
        off = sd * face * (board / 2 + 0.03)
        for dx in (-size * 0.32, size * 0.32):
            q = p + ax * dx + off
            m.box(q[0], q[1], t, 0.06, size, y, -yaw, WHITE)
        q = p + off
        m.box(q[0], q[1], size * 0.64, 0.06, t, y + size / 2 - t / 2, -yaw, WHITE)


def _clear_of_roads(p, r):
    ko = FRONT.get("keep_out")
    if ko is None:
        return True
    from shapely.geometry import Point
    return not ko.intersects(Point(float(p[0]), float(p[1])).buffer(r))


def _wall_clear(m: Mesh, a, b, h, t, colour):
    """A wall from a to b, with the pieces that would stand on a road or sidewalk left out."""
    ko = FRONT.get("keep_out")
    if ko is None:
        return _wall_seg(m, a, b, h, t, colour)
    from shapely.geometry import LineString
    rest = LineString([tuple(a), tuple(b)]).difference(ko.buffer(t / 2 + 0.3))
    for piece in getattr(rest, "geoms", [rest]):
        if piece.geom_type == "LineString" and piece.length >= 0.3:
            c = np.asarray(piece.coords)
            _wall_seg(m, c[0], c[-1], h, t, colour)


def _wall_seg(m: Mesh, a, b, h, t, colour):
    d = np.asarray(b) - np.asarray(a)
    L = float(np.linalg.norm(d))
    if L < 0.3:
        return
    c = (np.asarray(a) + np.asarray(b)) / 2
    m.box(c[0], c[1], L, t, h, 0.0, -math.atan2(d[1], d[0]), colour)


BUILDERS = {"church": church, "mosque": mosque, "school": school, "market": market, "hospital": hospital, "fuel": fuel}
