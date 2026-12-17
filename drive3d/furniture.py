"""Street furniture that makes a tile read as a real Nigerian city (Hydra, 2026-12-17: "power lines, road signs,
mile markers, billboards and pedestrian bridges"):

  power lines   high-voltage lines from Overture base/infrastructure (power.parquet, optional): lattice pylons
                at every vertex of a mapped power_line, wooden/concrete poles along a minor_line, sagging
                conductors between them. Plus a procedural distribution network: 9.5 m concrete or wooden poles
                with a crossarm every ~48 m along one side of residential, unclassified, tertiary and secondary
                streets in built-up areas (by building density), three thin conductors, a transformer now and then.
  road signs    speed-limit discs after junctions on main roads (built-up 50, urban highway 80, expressway 100),
                stop / give-way signs where a minor road meets a bigger one, blue street-name blades at
                junctions (named roads only), big green direction signs before junctions on trunk roads and
                motorways (a gantry over the carriageway on city motorways, a two-post board elsewhere) naming
                the road or the large town that way and the town ahead, with km.
  km posts      every kilometre along trunk roads and motorways: white concrete post with a yellow top naming the
                next town of 100k+ people ahead (Overture divisions, divisions.parquet) and the great-circle km.
  billboards    big roadside boards on one steel pole or two legs (6-12 m wide, 3-4 m tall, walkway, lamps) along
                trunk, motorway and primary roads in built-up areas every 300-600 m alternating sides, angled at
                oncoming traffic; small two-post boards now and then on dense secondary and tertiary streets.
  footbridges   every mapped footbridge (footway/path/steps/pedestrian on a bridge or level > 0) over a drivable
                road becomes a steel truss bridge at 6.2 m (5.7 m clear) with stairs off the carriageway at both
                ends; plus one about every 1.3 km on trunk roads and motorways through dense city where none is
                mapped within 800 m, never within 150 m of a flyover.

Everything is plain triangles with vertex colours in the tile's "props" part (one draw call). The game makes
poles solid by finding narrow tall clusters in "props" (PoleColliders.cs), so poles, sign posts, billboard
legs, gantry legs, pylon legs and footbridge columns are solid with no extra data; footbridge stairs go into
the road file's solid footprints ("b").

The game letters the signs itself. The road file gets two lists, in the same frame as the road points "p":
TILE-LOCAL METRES, origin at the tile's south-west corner (geo.tile_origin), x = metres EAST of it,
z = metres NORTH of it, y = metres UP from the ground (ground 0, roads about 0.1). Not the glb's mirrored x.
  "sg": [x, y, z, fx, fz, w, h, kind, text]  one per readable sign face: (x, y, z) the face centre, 2.5 cm in
        front of the board; (fx, fz) the horizontal unit vector the face looks toward (toward its readers);
        w, h the face size in m; kind "speed" (text "50"), "stop" ("STOP"), "yield" (""), "name" (street name),
        "dir" (lines split by "|", e.g. "Ikeja 12 km|Ibadan 118 km"; a road name has no km), "km" ("ABA|34").
  "bb": [x, y, z, fx, fz, w, h, n]           one per billboard face, same frame; n a seed to pick the advert.

Layout decisions that must agree across tiles (pole lines, pylons, footbridges) depend only on the map data,
never on the tile being built; each object is drawn by the tile that holds its anchor point.
"""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from shapely import STRtree
from shapely.geometry import LineString, Point

from . import geo, meshes as M, style as S
from .geo import stable_hash

UP = np.array([0.0, 1.0, 0.0])

CONCRETE_POLE = (0.62, 0.61, 0.58)
WOOD_POLE = (0.34, 0.26, 0.18)
CROSSARM = (0.30, 0.30, 0.31)
INSULATOR = (0.78, 0.76, 0.70)
WIRE = (0.09, 0.09, 0.10)
HV_WIRE = (0.32, 0.33, 0.35)
LATTICE = (0.52, 0.54, 0.55)
TRANSFORMER = (0.40, 0.45, 0.42)
GALV = (0.58, 0.59, 0.60)
SIGN_BACK = (0.50, 0.51, 0.52)
WHITE = (0.93, 0.93, 0.91)
RED = (0.74, 0.06, 0.06)
GREEN = (0.02, 0.38, 0.19)
BLUE = (0.06, 0.22, 0.52)
KM_BODY = (0.90, 0.89, 0.86)
KM_TOP = (0.92, 0.70, 0.08)
BB_FACE = (0.90, 0.90, 0.88)
BB_STEEL = (0.28, 0.29, 0.31)
LAMP_HEAD = (0.85, 0.85, 0.78)
FB_DECK = (0.58, 0.57, 0.54)
FB_STEEL = (0.14, 0.36, 0.52)

# ---- tuning (all in metres / counts)
POLE_CLASSES = ("residential", "unclassified", "tertiary", "secondary")
POLE_STEP = 56.0            # spacing along the street
POLE_H = 9.5
POLE_DENSE = 5              # buildings (centroids) within 40 m of the spot: "built-up"
BB_CLASSES = ("motorway", "trunk", "primary")
BB_DENSE = 45               # buildings within 150 m of a billboard spot
SMALL_BB_DENSE = 70         # dense commercial street (secondary/tertiary), within 150 m
CITY_DENSE = 60             # within 150 m: built-up speed limits, city motorway gantries
FB_DENSE = 120              # within 250 m: footbridge-worthy city expressway
FB_EVERY = 1300.0
FB_H = 6.2                  # deck top; underside 5.7 m
FB_W = 2.4
KM_TOWN_POP = 100_000

_CTX: dict = {}


def reset():
    """Forget per-area caches (called when a worker loads a new area)."""
    _CTX.clear()


# ------------------------------------------------------------------------------------------------ geometry

class Buf:
    """Triangle soup in tile-local metres; flushed into a glb Part once per tile."""

    def __init__(self):
        self.pos, self.idx, self.col, self.n = [], [], [], 0

    def add(self, pos, idx, colour):
        pos = np.asarray(pos, dtype=np.float64)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1, 3)
        if len(pos) == 0 or len(idx) == 0:
            return
        self.pos.append(pos); self.idx.append(idx + self.n)
        c = np.asarray(colour, dtype=np.float64)
        self.col.append(np.broadcast_to(c, (len(pos), 3)) if c.ndim == 1 else c)
        self.n += len(pos)

    def tris(self):
        return sum(len(i) for i in self.idx)

    def flush(self, part):
        if self.n:
            part.add(np.concatenate(self.pos), np.concatenate(self.idx), np.concatenate(self.col))


def _v3(p, y=0.0):
    return np.array([p[0], y, p[1]], dtype=np.float64)


def beam(buf, a, b, ta, col, tb=None, caps=(False, False)):
    """Box between 3D points a and b. ta / tb: cross-section at each end, a number (square) or (width, height):
    width horizontal, height in the vertical plane through the axis. Flat shaded, faces outward."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ax = b - a
    L = float(np.linalg.norm(ax))
    if L < 1e-6:
        return
    d = ax / L
    if abs(d[1]) > 0.95:
        u = np.array([1.0, 0.0, 0.0])
    else:
        u = np.cross(d, UP); u /= np.linalg.norm(u)
    v = np.cross(u, d)
    tb = ta if tb is None else tb
    wa, ha = (ta, ta) if np.isscalar(ta) else ta
    wb, hb = (tb, tb) if np.isscalar(tb) else tb
    sq = ((1, 1), (-1, 1), (-1, -1), (1, -1))
    ra = [a + u * su * wa / 2 + v * sv * ha / 2 for su, sv in sq]
    rb = [b + u * su * wb / 2 + v * sv * hb / 2 for su, sv in sq]
    pos, idx, want = [], [], []
    mid = (a + b) / 2
    for k in range(4):
        k2 = (k + 1) % 4
        q = [ra[k], ra[k2], rb[k2], rb[k]]
        base = len(pos); pos += q
        w = np.mean(q, axis=0) - mid; w -= d * (w @ d)
        idx += [[base, base + 1, base + 2], [base, base + 2, base + 3]]; want += [w, w]
    for cap, ring, w in ((caps[0], ra, -d), (caps[1], rb, d)):
        if cap:
            base = len(pos); pos += ring
            idx += [[base, base + 1, base + 2], [base, base + 2, base + 3]]; want += [w, w]
    pos = np.array(pos)
    buf.add(pos, M.orient(pos, np.array(idx), np.array(want)), col)


def _outline(shape, w, h):
    if shape == "rect":
        return np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    if shape == "oct":
        a = np.arange(8) * math.pi / 4 + math.pi / 8
        return np.column_stack([np.cos(a) * w / 2 / math.cos(math.pi / 8), np.sin(a) * h / 2 / math.cos(math.pi / 8)])
    if shape == "disc":
        a = np.arange(14) * 2 * math.pi / 14
        return np.column_stack([np.cos(a) * w / 2, np.sin(a) * h / 2])
    if shape == "tri":     # point down (give way)
        return np.array([[-w / 2, h / 2], [0.0, -h / 2], [w / 2, h / 2]])
    raise ValueError(shape)


def panel(buf, c, n2, w, h, front, back=None, shape="rect", thick=0.03, sides=False):
    """Flat board centred at c (3D) facing the horizontal unit vector n2. Front face coloured `front` at
    c + n*thick/2, back face (if `back`) at c - n*thick/2, edge faces when `sides`."""
    n = np.array([n2[0], 0.0, n2[1]])
    u = np.array([-n2[1], 0.0, n2[0]])
    o = _outline(shape, w, h)
    ring = np.array([c + u * a + UP * b for a, b in o])
    k = len(ring)
    fan = np.array([[0, j, j + 1] for j in range(1, k - 1)])
    f = ring + n * thick / 2
    buf.add(f, M.orient(f, fan, n), front)
    if back is not None:
        bk = ring - n * thick / 2
        buf.add(bk, M.orient(bk, fan, -n), back)
        if sides:
            pos, idx, want = [], [], []
            cen = ring.mean(0)
            for j in range(k):
                j2 = (j + 1) % k
                q = [f[j], f[j2], bk[j2], bk[j]]
                base = len(pos); pos += q
                wv = (ring[j] + ring[j2]) / 2 - cen
                idx += [[base, base + 1, base + 2], [base, base + 2, base + 3]]; want += [wv, wv]
            pos = np.array(pos)
            buf.add(pos, M.orient(pos, np.array(idx), np.array(want)), back)


def wire(buf, a, b, sag, segs, width, view2, col):
    """A conductor from a to b (3D) hanging `sag` m at mid-span, as a thin ribbon facing down and toward
    view2 (horizontal unit vector toward where people look from), so it reads from the street."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    t = np.linspace(0, 1, segs + 1)
    pts = a + (b - a) * t[:, None]
    pts[:, 1] -= 4 * sag * t * (1 - t)
    d = b - a
    dl = np.linalg.norm(d)
    if dl < 0.5:
        return
    d /= dl
    n0 = np.array([view2[0] * 0.6, -0.8, view2[1] * 0.6])
    c = np.cross(n0, d)
    cl = np.linalg.norm(c)
    if cl < 1e-6:
        c = np.cross(UP, d); cl = np.linalg.norm(c)
    c = c / cl * width / 2
    pos = np.empty((2 * len(pts), 3)); pos[0::2] = pts - c; pos[1::2] = pts + c
    i = np.arange(segs) * 2
    idx = np.concatenate([np.stack([i, i + 2, i + 1], 1), np.stack([i + 1, i + 2, i + 3], 1)])
    buf.add(pos, M.orient(pos, idx, n0), col)


def slat(buf, a, b, w, n3, col):
    """Flat brace from a to b, w wide, lying across n3 (its face normal); both sides drawn (4 triangles)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = b - a
    c = np.cross(d, n3)
    cl = np.linalg.norm(c)
    if cl < 1e-9:
        return
    c = c / cl * w / 2
    pos = np.array([a - c, a + c, b + c, b - c])
    q = np.array([[0, 1, 2], [0, 2, 3]])
    buf.add(pos, np.vstack([q, q[:, ::-1]]), col)


def stairs(buf, top, e, side, H, width, col, rail_col, n=16):
    """Straight flight from tile-local (top, H) down along e (horizontal unit) to the ground; `side` is the
    horizontal unit across the flight. Returns the 2D footprint (4 corners, tile-local)."""
    run = H * 1.6
    tread, rise = run / n, H / n
    prof = [(0.0, H)]
    for k in range(n):
        prof += [(k * tread, H - (k + 1) * rise), ((k + 1) * tread, H - (k + 1) * rise)]
    e3 = _v3(e); s3 = _v3(side); t3 = _v3(top)
    P = lambda s, y, off: t3 + e3 * s + UP * y + s3 * off
    pos, idx, want = [], [], []
    for (s0, y0), (s1, y1) in zip(prof[:-1], prof[1:]):
        base = len(pos)
        pos += [P(s0, y0, -width / 2), P(s0, y0, width / 2), P(s1, y1, width / 2), P(s1, y1, -width / 2)]
        idx += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        w = e3 if abs(s1 - s0) < 1e-9 else UP          # risers face down the flight, treads up
        want += [w, w]
    pos = np.array(pos)
    buf.add(pos, M.orient(pos, np.array(idx), np.array(want)), col)
    s_low = run * (1 - (rise + 0.25) / H)
    ring = np.array(prof + [(s_low, 0.0), (0.0, H - rise - 0.25)])
    ring = M.clean_ring(ring)
    if M.ring_area(ring) < 0:
        ring = ring[::-1]
    tri2 = M.triangulate([ring])
    for sgn in (-1, 1):
        sp = np.array([P(s, y, sgn * width / 2) for s, y in ring])
        buf.add(sp, M.orient(sp, tri2, s3 * sgn), col)
    u = np.array([P(0.0, H - rise - 0.25, -width / 2), P(0.0, H - rise - 0.25, width / 2),
                  P(s_low, 0.0, width / 2), P(s_low, 0.0, -width / 2)])
    buf.add(u, M.orient(u, np.array([[0, 1, 2], [0, 2, 3]]), -UP - e3 * 0.5), col)
    for sgn in (-1, 1):
        beam(buf, P(0.0, H + 1.0, sgn * width / 2), P(run, 1.0, sgn * width / 2), 0.06, rail_col)
        beam(buf, P(run, 0.0, sgn * width / 2), P(run, 1.0, sgn * width / 2), 0.06, rail_col)
    t2, e2, s2 = np.asarray(top, float), np.asarray(e, float), np.asarray(side, float)
    return np.array([t2 - s2 * width / 2, t2 + s2 * width / 2, t2 + e2 * run + s2 * width / 2, t2 + e2 * run - s2 * width / 2])


# ------------------------------------------------------------------------------------------------ helpers

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _right(t):
    return np.array([t[1], -t[0]])


def _tan(line, s):
    L = line.length
    a = line.interpolate(max(s - 2.0, 0.0)); b = line.interpolate(min(s + 2.0, L))
    return _unit([b.x - a.x, b.y - a.y])


def _xy(p):
    return np.array([p.x, p.y])


def _rank(Sg, j):
    # A Microsoft road detection (extra_roads.py) is a minor street, whatever its class says: give way, no names.
    src = Sg.get("src")
    return 2 if src is not None and src[j] == "msr" else S.RANK.get(Sg["cls"][j], 0)


def _elevated(j, Sg):
    # also a way that only carries a flyover's ramp (build.py fills Sg["decked"] from decks.py)
    return any((r.get("value") or 0) > 0 for r in (Sg["levels"][j] or [])) or j in Sg.get("decked", ())


def _level_at(levels, f):
    return max([(r.get("value") or 0) for r in (levels or [])
                if not r.get("between") or r["between"][0] - 1e-6 <= f <= r["between"][1] + 1e-6] + [0])


def plain(name):
    """Sign lettering: no tone marks (Ìbàdàn -> Ibadan), single spaces."""
    s = unicodedata.normalize("NFKD", name or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.split())


def _dens(x, z, r, trees):
    """Buildings whose centre is within r m of (x, z)."""
    return len(trees["buildings"].query(Point(x, z).buffer(r, quad_segs=4), predicate="contains"))


def _ground_ok(x, z, r, Sg, trees, B, pad=0.6, own=None, own_pad=0.2, elev=0.0):
    """True when a footprint of radius r at world (x, z) is off every carriageway (its half width + pad; own road
    + own_pad), outside buildings, and (elev > 0) at least elev m from any raised road."""
    p = Point(x, z)
    for j in trees["roads"].query(p.buffer(r + max(elev, 18.0))):
        if Sg["cls"][j] not in S.DRIVABLE:
            continue
        d = Sg["geom"][j].distance(p)
        if d < float(Sg["width"][j]) / 2 + r + (own_pad if j == own else pad):
            return False
        if elev and d < elev and _elevated(j, Sg):
            return False
    bi = trees["buildings"].query(p.buffer(r + 60.0))
    if len(bi) and (shapely.distance(B["geom"][bi], p) < r + 0.3).any():
        return False
    return True


def _poly_ok(poly, Sg, trees, B, pad=0.5, own=None):
    """A footprint polygon (world) clear of carriageways (except `own` set) and buildings."""
    for j in trees["roads"].query(poly.buffer(20.0)):
        if Sg["cls"][j] not in S.DRIVABLE or (own is not None and j in own):
            continue
        if Sg["geom"][j].distance(poly) < float(Sg["width"][j]) / 2 + pad:
            return False
    bi = trees["buildings"].query(poly.buffer(60.0))
    if len(bi) and shapely.intersects(B["geom"][bi], poly.buffer(0.3)).any():
        return False
    return True


class Occ:
    """Spots already taken on this tile (world metres): points with a radius, and keep-out polygons."""

    def __init__(self):
        self.cells, self.polys = {}, []

    def add(self, x, z, r):
        self.cells.setdefault((int(x // 10), int(z // 10)), []).append((x, z, r))

    def add_poly(self, poly):
        self.polys.append(poly)

    def free(self, x, z, r):
        cx, cz = int(x // 10), int(z // 10)
        for i in (cx - 1, cx, cx + 1):
            for k in (cz - 1, cz, cz + 1):
                for a, b, rr in self.cells.get((i, k), ()):
                    if (a - x) ** 2 + (b - z) ** 2 < (r + rr) ** 2:
                        return False
        if self.polys:
            p = Point(x, z)
            for q in self.polys:
                if q.distance(p) < r:
                    return False
        return True


# ------------------------------------------------------------------------------------------------ data

def _towns(cache):
    """Localities with 100k+ people: [(name, x, z, lon, lat, pop)] (divisions.parquet, optional)."""
    if "towns" in _CTX:
        return _CTX["towns"]
    out = []
    path = Path(cache) / "divisions.parquet" if cache else None
    if path is not None and path.exists():
        import pyarrow.parquet as pq
        t = pq.read_table(path, columns=["names", "subtype", "population", "geometry"])
        g = shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False))
        for nm, st, pop, gg in zip(t.column("names").to_pylist(), t.column("subtype").to_pylist(),
                                   t.column("population").to_pylist(), g):
            if st != "locality" or not pop or pop < KM_TOWN_POP or not nm or not nm.get("primary"):
                continue
            c = gg if gg.geom_type == "Point" else gg.centroid
            x, z = geo.project(c.x, c.y)
            out.append((plain(nm["primary"]), x, z, c.x, c.y, pop))
    _CTX["towns"] = out
    return out


def _gc_km(x0, z0, lon1, lat1):
    lon0, lat0 = geo.unproject(x0, z0)
    p0, p1 = math.radians(lat0), math.radians(lat1)
    dp, dl = p1 - p0, math.radians(lon1 - lon0)
    a = math.sin(dp / 2) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(a)))


def town_ahead(cache, x, z, d2, min_km=4.0, cone=45.0):
    """(name, km) of the nearest 100k+ town whose bearing from (x, z) is within `cone` degrees of d2, or None."""
    best = None
    cc = math.cos(math.radians(cone))
    for name, tx, tz, lon, lat, pop in _towns(cache):
        v = np.array([tx - x, tz - z])
        n = np.linalg.norm(v)
        if n < min_km * 1000 or (v @ d2) / n < cc:
            continue
        km = _gc_km(x, z, lon, lat)
        if best is None or km < best[1]:
            best = (name, km)
    return best


def _power(cache, bbox):
    """Overture power infrastructure (power.parquet, optional): lines and support points, projected."""
    if "power" in _CTX:
        return _CTX["power"]
    P = None
    path = Path(cache) / "power.parquet" if cache else None
    if path is not None and path.exists():
        from .build import _read, _proj
        t = _read(path, bbox)
        if t.num_rows:
            cls = np.array(t.column("class").to_pylist(), dtype=object)
            g = shapely.transform(shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)), _proj)
            hh = np.array([v if v is not None else np.nan for v in t.column("height").to_pylist()], dtype=float)
            ids = t.column("id").to_pylist()
            lines, lcls, lid = [], [], []
            for k in np.where(np.isin(cls, ["power_line", "minor_line"]))[0]:
                for ln in getattr(g[k], "geoms", [g[k]]):
                    if ln.geom_type == "LineString" and len(ln.coords) >= 2:
                        lines.append(ln); lcls.append(cls[k]); lid.append(ids[k])
            sup = np.where(np.isin(cls, ["power_tower", "power_pole", "portal"]) & (shapely.get_type_id(g) == 0))[0]
            P = {"lines": np.array(lines, dtype=object), "lcls": lcls, "lid": lid,
                 "ltree": STRtree(np.array(lines, dtype=object)) if lines else None,
                 "sup": g[sup], "scls": cls[sup], "sh": hh[sup], "stree": STRtree(g[sup]) if len(sup) else None}
    _CTX["power"] = P
    return P


# ------------------------------------------------------------------------------------------------ the tile

def furnish_tile(tbox, ox, oz, B, Sg, trees, props, cache=None, bbox=None, spots=()):
    """All street furniture of one tile into `props`. spots: tile-local [x, z, r] already taken (lamps, trees).
    Returns {"sg": [...], "bb": [...], "solid": [[h, ring], ...], "tris": n}."""
    ctx = {"tbox": tbox, "ox": ox, "oz": oz, "B": B, "Sg": Sg, "trees": trees, "cache": cache,
           "buf": Buf(), "occ": Occ(), "sg": [], "bb": [], "solid": [], "n": {}}
    for x, z, r in spots:
        ctx["occ"].add(x + ox, z + oz, r)
    _footbridges(ctx)
    _hv_lines(ctx, bbox)
    _distribution(ctx)
    _signs(ctx)
    _km_posts(ctx)
    _billboards(ctx)
    ctx["buf"].flush(props)
    return {"sg": ctx["sg"], "bb": ctx["bb"], "solid": ctx["solid"], "tris": ctx["buf"].tris(), "n": ctx["n"]}


def _count(ctx, what):
    ctx["n"][what] = ctx["n"].get(what, 0) + 1


def _own(ctx, x, z):
    return ctx["tbox"].contains(Point(x, z))


def _L(ctx, p2, y=0.0):
    """World (x, z) -> tile-local 3D point."""
    return np.array([p2[0] - ctx["ox"], y, p2[1] - ctx["oz"]])


def _face(ctx, kind, c3, n2, w, h, text, proud):
    """Record a sign face for the game: c3 tile-local board centre, the face `proud` m in front of it."""
    p = c3 + np.array([n2[0], 0, n2[1]]) * proud
    ctx["sg"].append([round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2),
                      round(float(n2[0]), 3), round(float(n2[1]), 3), round(w, 2), round(h, 2), kind, text])


# ------------------------------------------------------------------------------------------------ footbridges

FOOT = ("footway", "path", "steps", "pedestrian", "cycleway", "bridleway")


def _mapped_footbridges(ctx):
    """[(world deck end a, end b, crossed road ids, line)] for every mapped footbridge of the loaded area."""
    if "fb_mapped" in _CTX:
        return _CTX["fb_mapped"]
    Sg, trees = ctx["Sg"], ctx["trees"]
    out = []
    cand = [k for k in range(len(Sg["cls"])) if Sg["cls"][k] in FOOT and (Sg["bridge"][k] or _elevated(k, Sg))]
    for k in cand:
        g = Sg["geom"][k]
        span = None
        if Sg["bridge"][k]:
            lo = min(a for a, b in Sg["bridge"][k]); hi = max(b for a, b in Sg["bridge"][k])
            span = (lo, hi)
        if span is None or span == (0.0, 1.0):
            lv = [r for r in (Sg["levels"][k] or []) if (r.get("value") or 0) > 0]
            if lv:
                span = (min((r.get("between") or [0, 1])[0] for r in lv), max((r.get("between") or [0, 1])[1] for r in lv))
        if span is None:
            continue
        piece = shapely.ops.substring(g, span[0] * g.length, span[1] * g.length)
        if piece.length < 4:
            continue
        roads, cover = [], []
        for j in trees["roads"].query(g.buffer(2.0)):
            if Sg["cls"][j] not in S.DRIVABLE or not Sg["geom"][j].intersects(g):
                continue
            x = Sg["geom"][j].intersection(g)
            q = x if x.geom_type == "Point" else (x.geoms[0] if hasattr(x, "geoms") and len(x.geoms) else None)
            if q is None or q.geom_type != "Point":
                continue
            if _level_at(Sg["levels"][j], Sg["geom"][j].project(q, normalized=True)) > 0:
                continue                   # a raised road: the footway passes under it or meets it on the deck
            roads.append(j)
            cover.append(Sg["geom"][j].buffer(float(Sg["width"][j]) / 2 + 1.0, cap_style="flat"))
        if not roads:
            continue
        inside = g.intersection(shapely.union_all(cover))
        segs = [s for s in getattr(inside, "geoms", [inside]) if not s.is_empty and s.geom_type == "LineString"]
        if not segs:
            continue
        st = [g.project(Point(c)) for s in segs for c in s.coords]
        a_s, b_s = max(min(st) - 1.2, 0.0), min(max(st) + 1.2, g.length)
        a, b = _xy(g.interpolate(a_s)), _xy(g.interpolate(b_s))
        if np.linalg.norm(b - a) < 6:
            continue
        out.append((a, b, roads, k))
    _CTX["fb_mapped"] = out
    _CTX["fb_mapped_tree"] = STRtree([Point((a + b) / 2) for a, b, _, _ in out]) if out else None
    return out


def _fb_trunk(Sg, j):
    return Sg["cls"][j] in ("trunk", "motorway") and not Sg["link"][j] and not _elevated(j, Sg)


def _proc_footbridges(ctx, i):
    """Procedural footbridge sites on trunk/motorway segment i: [(a, b, crossed ids, None)], cached.

    Overture splits roads at every junction, so a phase along each segment would rarely land. Instead the map
    is cut into FB_EVERY-metre cells, each with one hashed target point; the trunk/motorway segment nearest to
    it (ties by id) tries a bridge at its nearest point, then up to 120 m either way. Depends on the map only."""
    cache = _CTX.setdefault("fb_proc", {})
    if i in cache:
        return cache[i]
    Sg, trees = ctx["Sg"], ctx["trees"]
    out = []
    line = Sg["geom"][i]
    mapped = _mapped_footbridges(ctx)
    mtree = _CTX.get("fb_mapped_tree")
    x0, z0, x1, z1 = line.bounds
    E = FB_EVERY
    me = str(Sg["id"][i])
    for cx in range(int(np.floor((x0 - E / 2) / E)), int(np.floor((x1 + E / 2) / E)) + 1):
        for cz in range(int(np.floor((z0 - E / 2) / E)), int(np.floor((z1 + E / 2) / E)) + 1):
            h = stable_hash("fb%d,%d" % (cx, cz))
            tgt = Point((cx + 0.2 + 0.6 * (h % 1000) / 1000.0) * E, (cz + 0.2 + 0.6 * ((h // 1000) % 1000) / 1000.0) * E)
            d = line.distance(tgt)
            if d > E * 0.5:
                continue
            best = (d, me)
            for j in trees["roads"].query(tgt.buffer(d + 0.01)):
                if j != i and _fb_trunk(Sg, j):
                    dj = Sg["geom"][j].distance(tgt)
                    if (dj, str(Sg["id"][j])) < best:
                        best = None
                        break
            if best is None:
                continue
            s0 = line.project(tgt)
            for ds in (0, 40, -40, 80, -80, 120, -120):
                s = s0 + ds
                if s < 20 or s > line.length - 20:
                    continue
                p = _xy(line.interpolate(s)); t = _tan(line, s); r = _right(t)
                site = _fb_site(ctx, i, p, t, r, mtree, mapped, owner=False)
                if site is not None:
                    out.append(site)
                    break
    cache[i] = out
    return out


def _fb_site(ctx, i, p, t, r, mtree, mapped, owner=True):
    Sg, trees, B = ctx["Sg"], ctx["trees"], ctx["B"]
    pt = Point(*p)
    if _dens(p[0], p[1], 250.0, trees) < FB_DENSE:
        return None
    if mtree is not None and len(mtree.query(pt.buffer(800.0))):
        return None
    probe = LineString([p - r * 70, p + r * 70])
    cover, ids = [], []
    for j in trees["roads"].query(pt.buffer(160.0)):
        if Sg["cls"][j] not in S.DRIVABLE:
            continue
        g = Sg["geom"][j]
        if _elevated(j, Sg) or Sg["bridge"][j]:
            if g.distance(pt) < 150.0:
                return None                       # keep clear of flyovers and interchanges
            continue
        if not g.intersects(probe.buffer(15.0)):
            continue
        q = g.interpolate(g.project(pt))
        tj = _tan(g, g.project(q))
        if abs(tj @ t) < 0.85:
            return None                           # a junction or slip road right here
        if g.distance(probe) < 1e-3 or g.intersects(probe):
            cover.append(g.buffer(float(Sg["width"][j]) / 2 + 1.0, cap_style="flat")); ids.append(j)
    if i not in ids:
        return None
    # one bridge for a dual carriageway: the trunk/motorway segment with the smallest id owns it
    big = [j for j in ids if Sg["cls"][j] in ("trunk", "motorway") and not Sg["link"][j]]
    if owner and min(str(Sg["id"][j]) for j in big) != str(Sg["id"][i]):
        return None
    inside = probe.intersection(shapely.union_all(cover))
    parts = [s for s in getattr(inside, "geoms", [inside]) if not s.is_empty and s.geom_type == "LineString"]
    st = [probe.project(Point(c)) for s in parts for c in s.coords]
    if not st:
        return None
    # the contiguous run of carriageway containing the probe centre
    parts = sorted([(probe.project(Point(s.coords[0])), probe.project(Point(s.coords[-1]))) for s in parts])
    parts = [(min(a, b), max(a, b)) for a, b in parts]
    lo, hi = None, None
    for a, b in sorted(parts):
        if lo is None:
            lo, hi = a, b
        elif a <= hi + 6.0:                       # a median under 6 m wide: one bridge over both
            hi = max(hi, b)
        elif lo <= 70 <= hi:
            break
        else:
            lo, hi = a, b
    if not (lo <= 70 <= hi) or hi - lo > 75 or lo < 0.5 or hi > 139.5:
        return None
    a = p - r * 70 + r * (lo - 1.2)
    b = p - r * 70 + r * (hi + 1.2)
    return (a, b, ids, None)


def _fb_stairs_plan(ctx, end, axis_out, along):
    """Stairs for one deck end: straight on along the deck axis if that lands clear, else turned to run along
    the road on the verge. Returns (top point, direction, across, landing) or None; world metres."""
    Sg, trees, B = ctx["Sg"], ctx["trees"], ctx["B"]
    run = FB_H * 1.6
    opts = [(end, axis_out, _right(axis_out), False)]
    for sgn in (1, -1):
        e = along * sgn
        opts.append((end + axis_out * 0.9 - e * (FB_W / 2 - 0.9), e, _right(e), True))
    for top, e, side, landing in opts:
        fp = shapely.Polygon([top - side * 0.9, top + side * 0.9, top + e * run + side * 0.9, top + e * run - side * 0.9])
        if _poly_ok(fp, Sg, trees, B, pad=0.4) and all(q.distance(fp) > 0.5 for q in ctx["occ"].polys):
            return top, e, side, landing
    return None


def _fb_sites_near(ctx, p, r):
    """Footbridge decks (mapped and procedural) within r m of world point p. Depends on the map only."""
    out = []
    mapped = _mapped_footbridges(ctx)
    mt = _CTX.get("fb_mapped_tree")
    pt = Point(*p)
    if mt is not None:
        out += [mapped[k] for k in mt.query(pt.buffer(r + 80.0))]
    Sg = ctx["Sg"]
    for i in ctx["trees"]["roads"].query(pt.buffer(r + 80.0)):
        if Sg["cls"][i] in ("trunk", "motorway") and not Sg["link"][i] and not _elevated(i, Sg):
            out += _proc_footbridges(ctx, i)
    return [s for s in out if LineString([s[0], s[1]]).distance(pt) < r]


def _footbridges(ctx):
    Sg, trees, tbox = ctx["Sg"], ctx["trees"], ctx["tbox"]
    sites = list(_mapped_footbridges(ctx))
    for i in trees["roads"].query(tbox.buffer(100.0)):
        if Sg["cls"][i] in ("trunk", "motorway") and not Sg["link"][i] and not _elevated(i, Sg):
            sites += _proc_footbridges(ctx, i)
    seen = set()
    for a, b, ids, mapped in sites:
        mid = (a + b) / 2
        key = (round(mid[0], 1), round(mid[1], 1))
        if key in seen or not _own(ctx, *mid):
            continue
        seen.add(key)
        if _footbridge(ctx, a, b, ids, mapped is not None):
            _count(ctx, "footbridge_mapped" if mapped is not None else "footbridge")


def _footbridge(ctx, a, b, ids, mapped):
    Sg, trees, B, buf = ctx["Sg"], ctx["trees"], ctx["B"], ctx["buf"]
    ax = _unit(b - a)
    along = _right(ax)
    plans = []
    for end, out in ((a, -ax), (b, ax)):
        pl = _fb_stairs_plan(ctx, end, out, along)
        if pl is None:
            if not mapped:
                return
            pl = (end, out, _right(out), False)        # a mapped bridge is real: build it anyway
        plans.append(pl)
    H = FB_H
    side = np.array([along[0], 0, along[1]])
    ends = [a - ax * (1.8 if plans[0][3] else 0.0), b + ax * (1.8 if plans[1][3] else 0.0)]   # landings
    beam(buf, _L(ctx, ends[0], H - 0.3), _L(ctx, ends[1], H - 0.3), (FB_W, 0.6), FB_DECK, caps=(True, True))
    n = max(2, int(np.linalg.norm(b - a) // 2.6))
    for sg_ in (-1, 1):
        off = side * sg_ * (FB_W / 2 - 0.05)
        beam(buf, _L(ctx, a, H + 1.5) + off, _L(ctx, b, H + 1.5) + off, 0.14, FB_STEEL)
        beam(buf, _L(ctx, a, H + 0.05) + off, _L(ctx, b, H + 0.05) + off, 0.10, FB_STEEL)
        n3 = side * sg_
        for k in range(n + 1):
            p0 = _L(ctx, a + (b - a) * k / n, H) + off
            beam(buf, p0, p0 + UP * 1.5, 0.08, FB_STEEL)
            if k < n:
                p1 = _L(ctx, a + (b - a) * (k + 1) / n, H) + off
                if k % 2:
                    slat(buf, p0, p1 + UP * 1.5, 0.07, n3, FB_STEEL)
                else:
                    slat(buf, p0 + UP * 1.5, p1, 0.07, n3, FB_STEEL)
    # columns: at each end, and wherever the deck passes over a clear median
    cols = [a, b]
    L = np.linalg.norm(b - a)
    for f in np.linspace(0, 1, max(2, int(L // 14) + 1))[1:-1]:
        q = a + (b - a) * f
        if _ground_ok(q[0], q[1], 0.4, Sg, trees, B, pad=0.3):
            cols.append(q)
    for q in cols:
        beam(buf, _L(ctx, q, 0.0), _L(ctx, q, H - 0.6), 0.5, FB_DECK)
        ctx["occ"].add(q[0], q[1], 1.0)
    for top, e, sd, _ in plans:
        fp = stairs(buf, _L(ctx, top)[::2], e, sd, H, 1.8, FB_DECK, FB_STEEL)
        world = fp + [ctx["ox"], ctx["oz"]]
        ctx["occ"].add_poly(shapely.Polygon(world).buffer(0.5))
        ctx["solid"].append([round(H, 1), np.round(fp, 1).ravel().tolist()])
    ctx["occ"].add_poly(LineString(ends).buffer(FB_W / 2 + 0.5))
    return True


def _near_footbridge(ctx, x, z, r=25.0):
    return bool(_fb_sites_near(ctx, np.array([x, z]), r))


# ------------------------------------------------------------------------------------------------ power

def _dist_pole(ctx, p, toward, h=POLE_H, wood=False, transformer=False):
    """Distribution pole at world p; crossarm across the line (along `toward`, the road side)."""
    buf = ctx["buf"]
    col = WOOD_POLE if wood else CONCRETE_POLE
    base = _L(ctx, p, 0.0)
    beam(buf, base, base + UP * h, 0.26, col, tb=0.17)
    t3 = np.array([toward[0], 0, toward[1]])
    ca = base + UP * (h - 0.45)
    beam(buf, ca - t3 * 1.0, ca + t3 * 1.0, (0.1, 0.1), CROSSARM)
    if transformer:
        away = -t3
        c = base + away * 0.45
        beam(buf, c + UP * 5.5, c + UP * 6.5, (0.5, 0.55), TRANSFORMER, caps=(True, True))
    ctx["occ"].add(p[0], p[1], 0.6)


def _pole_attach(p, toward, h=POLE_H):
    t3 = np.array([toward[0], 0, toward[1]])
    ca = np.array([p[0], h - 0.45 + 0.06, p[1]])
    return [ca - t3 * 0.85, ca + t3 * 0.85]           # two conductors (a neutral on top cost 15% more)


def _seg_poles(ctx, i):
    """Pole line of street segment i with poles crowding another street's pole dropped (at a junction every
    street would stand one ~10 m from the corner): the street with the smaller id keeps its pole."""
    cache = _CTX.setdefault("poles_kept", {})
    if i in cache:
        return cache[i]
    Sg, trees = ctx["Sg"], ctx["trees"]
    raw = _seg_poles_raw(ctx, i)
    out = []
    me = str(Sg["id"][i])
    for pl in raw:
        if pl is not None:
            for j in trees["roads"].query(Point(*pl[0]).buffer(30.0)):
                if j == i or Sg["cls"][j] not in POLE_CLASSES or str(Sg["id"][j]) > me:
                    continue
                if any(o is not None and np.linalg.norm(o[0] - pl[0]) < 12.0 for o in _seg_poles_raw(ctx, j)):
                    pl = None
                    break
        out.append(pl)
    cache[i] = out
    return out


def _seg_poles_raw(ctx, i):
    """Deterministic pole line of street segment i: list of (world xy, toward-road unit, flags) or None gaps."""
    cache = _CTX.setdefault("poles", {})
    if i in cache:
        return cache[i]
    Sg, trees, B = ctx["Sg"], ctx["trees"], ctx["B"]
    line = Sg["geom"][i]
    L = line.length
    out = []
    if L >= 30 and not _elevated(i, Sg) and not Sg["link"][i]:
        h = stable_hash(str(Sg["id"][i]))
        side = 1 if (Sg["oneway"][i] or h % 2) else -1        # +1: right of the drawing direction
        w = float(Sg["width"][i])
        offs = (w / 2 + 4.0, w / 2 + 1.3) if Sg["cls"][i] in ("tertiary", "secondary") else (w / 2 + 1.0, w / 2 + 0.7)
        n = max(1, math.ceil((L - 20) / POLE_STEP))
        for k in range(n + 1):
            s = 10 + k * (L - 20) / n
            p = _xy(line.interpolate(s)); t = _tan(line, s); r = _right(t) * side
            got = None
            if _dens(p[0], p[1], 40.0, trees) >= POLE_DENSE and not _near_footbridge(ctx, *p):
                for off in offs:
                    q = p + r * off
                    if _ground_ok(q[0], q[1], 0.3, Sg, trees, B, pad=0.8, own=i, own_pad=0.15, elev=15.0):
                        hk = stable_hash(f"{Sg['id'][i]}:{k}")
                        got = (q, -r, hk % 3 == 0, hk % 9 == 4)
                        break
            out.append(got)
    cache[i] = out
    return out


def _distribution(ctx):
    Sg, trees, tbox = ctx["Sg"], ctx["trees"], ctx["tbox"]
    for i in trees["roads"].query(tbox.buffer(15.0)):
        if Sg["cls"][i] not in POLE_CLASSES:
            continue
        poles = _seg_poles(ctx, i)
        for k, pl in enumerate(poles):
            if pl is None or not _own(ctx, *pl[0]):
                continue
            q, toward, wood, tr = pl
            _dist_pole(ctx, q, toward, wood=wood, transformer=tr)
            _count(ctx, "pole")
            nxt = poles[k + 1] if k + 1 < len(poles) else None
            if nxt is None or np.linalg.norm(nxt[0] - q) > 75:
                continue
            A = _pole_attach(q, toward); Bn = _pole_attach(nxt[0], nxt[1])
            span = np.linalg.norm(nxt[0] - q)
            for a3, b3 in zip(A, Bn):
                wire(ctx["buf"], _L(ctx, a3[::2], a3[1]), _L(ctx, b3[::2], b3[1]), 0.012 * span + 0.15, 3, 0.05, toward, WIRE)


def _pylon(ctx, p, along, h, buf):
    """Lattice steel tower (double circuit): 4 tapered legs, X-braced faces, two crossarm levels, earth peak."""
    al = np.array([along[0], 0, along[1]]); ac = np.array([-along[1], 0, along[0]])
    base = _L(ctx, p, 0.0)
    b0 = max(2.0, h * 0.10); w1 = max(0.8, h * 0.032); yw = h * 0.62; yt = h * 0.92
    corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    lvl = lambda y, hw: [base + UP * y + al * sa * hw + ac * sc * hw for sa, sc in corners]
    def hw_at(y):
        return b0 + (w1 - b0) * (y / yw) if y <= yw else w1 + (0.45 - w1) * ((y - yw) / (yt - yw))
    ys = [0.0, 3.0, yw * 0.55, yw, h * 0.77, yt]
    rings = [lvl(y, hw_at(y)) for y in ys]
    for k in range(4):
        for r0, r1 in zip(rings[:-1], rings[1:]):
            beam(buf, r0[k], r1[k], 0.22 if r0 is rings[0] else 0.16, LATTICE)
    for j, (r0, r1) in enumerate(zip(rings[1:-1], rings[2:])):
        for k in range(4):
            k2 = (k + 1) % 4
            fn = (r0[k] + r0[k2]) / 2 - base; fn[1] = 0
            slat(buf, r0[k], r1[k2], 0.12, fn, LATTICE)
            slat(buf, r0[k2], r1[k], 0.12, fn, LATTICE)
            slat(buf, r1[k], r1[k2], 0.12, fn, LATTICE)
    top = base + UP * h
    beam(buf, rings[-1][0], top, 0.1, LATTICE); beam(buf, rings[-1][2], top, 0.1, LATTICE)
    attach = []
    for y, reach in ((h * 0.72, max(4.5, h * 0.15)), (h * 0.86, max(3.5, h * 0.12))):
        c = base + UP * y
        beam(buf, c - ac * reach, c + ac * reach, (0.35, 0.6), LATTICE, caps=(True, True))
        for sgn in (-1, 1):
            tip = c + ac * sgn * (reach - 0.3)
            beam(buf, tip, tip - UP * 2.2, 0.12, INSULATOR)
            attach.append(tip - UP * 2.2)
    attach.append(top)
    return attach


def _hv_attach(ctx, p, along, h, kind):
    """Conductor points (world 3D, y up) of a support, matching _pylon / _dist_pole geometry."""
    al = np.array([along[0], 0, along[1]]); ac = np.array([-along[1], 0, along[0]])
    base = np.array([p[0], 0.0, p[1]])
    if kind == "pole":
        return _pole_attach(p, np.array([-along[1], along[0]]), h)
    out = []
    for y, reach in ((h * 0.72, max(4.5, h * 0.15)), (h * 0.86, max(3.5, h * 0.12))):
        for sgn in (-1, 1):
            out.append(base + UP * (y - 2.2) + ac * sgn * (reach - 0.3))
    out.append(base + UP * h)
    return out


def _hv_supports(ctx, k, P):
    """Supports of power line k: [(world xy, along unit, height, kind)], cached."""
    cache = _CTX.setdefault("hv", {})
    if k in cache:
        return cache[k]
    ln = P["lines"][k]
    c = np.asarray(ln.coords)[:, :2]
    keep = np.concatenate([[True], np.linalg.norm(np.diff(c, axis=0), axis=1) > 1.0])
    c = c[keep]
    out = []
    minor = P["lcls"][k] == "minor_line"
    for j in range(len(c)):
        d_in = _unit(c[j] - c[j - 1]) if j > 0 else None
        d_out = _unit(c[j + 1] - c[j]) if j + 1 < len(c) else None
        along = _unit((d_in if d_in is not None else 0) + (d_out if d_out is not None else 0)) \
            if (d_in is not None or d_out is not None) else np.array([1.0, 0.0])
        kind, hgt = ("pole", 10.5) if minor else ("tower", 0.0)
        if P["stree"] is not None:
            near = P["stree"].query(Point(*c[j]).buffer(4.0))
            if len(near):
                s = near[0]
                if P["scls"][s] == "power_pole":
                    kind, hgt = "pole", 12.0
                if np.isfinite(P["sh"][s]) and P["sh"][s] >= (8 if kind == "pole" else 15):
                    hgt = float(min(P["sh"][s], 70.0))
        if kind == "tower" and hgt == 0.0:
            hgt = 30.0 + stable_hash(f"{P['lid'][k]}:{j}") % 12
        out.append((c[j], along, hgt, kind))
    cache[k] = out
    return out


def _hv_lines(ctx, bbox):
    P = _power(ctx["cache"], bbox)
    if P is None or P["ltree"] is None:
        return
    Sg, trees, B, tbox = ctx["Sg"], ctx["trees"], ctx["B"], ctx["tbox"]
    drawn = []
    for k in P["ltree"].query(tbox.buffer(5.0)):
        sup = _hv_supports(ctx, k, P)
        for j, (p, along, h, kind) in enumerate(sup):
            if not _own(ctx, *p):
                continue
            drawn.append(p)
            r = 0.4 if kind == "pole" else max(2.0, h * 0.10) + 0.5
            if _ground_ok(p[0], p[1], r, Sg, trees, B, pad=1.0):
                if kind == "pole":
                    _dist_pole(ctx, p, np.array([-along[1], along[0]]), h=h)
                else:
                    _pylon(ctx, p, along, h, ctx["buf"])
                    ctx["occ"].add(p[0], p[1], r + 1.0)
                _count(ctx, "hv_" + kind)
            if j + 1 >= len(sup):
                continue
            q, along2, h2, kind2 = sup[j + 1]
            span = float(np.linalg.norm(q - p))
            if span < 2:
                continue
            A = _hv_attach(ctx, p, along, h, kind); Bq = _hv_attach(ctx, q, along2, h2, kind2)
            seg = LineString([p, q])
            over_deck = any(Sg["cls"][m] in S.DRIVABLE and _elevated(m, Sg) for m in trees["roads"].query(seg, predicate="intersects"))
            floor = 14.0 if over_deck else 8.0
            view = _right(_unit(q - p))
            for a3, b3 in zip(A, Bq):
                low = min(a3[1], b3[1])
                sag = float(np.clip(min(span * (0.03 if kind == "tower" else 0.015), low - floor), 0.1, 12.0))
                wire(ctx["buf"], _L(ctx, a3[::2], a3[1]), _L(ctx, b3[::2], b3[1]), sag,
                     8 if span > 120 else 4, 0.08 if kind == "tower" else 0.05, view, HV_WIRE if kind == "tower" else WIRE)
    # mapped towers that are on no line (or their line is outside the loaded data)
    if P["stree"] is not None:
        for s in P["stree"].query(tbox):
            if P["scls"][s] != "power_tower":
                continue
            pt = P["sup"][s]
            if any(abs(pt.x - d[0]) < 4 and abs(pt.y - d[1]) < 4 for d in drawn):
                continue
            if P["ltree"] is not None and len(P["ltree"].query(pt.buffer(4.0), predicate="intersects")):
                continue
            h = float(P["sh"][s]) if np.isfinite(P["sh"][s]) and P["sh"][s] >= 15 else 30.0
            if _ground_ok(pt.x, pt.y, 3.0, Sg, trees, B, pad=1.0):
                _pylon(ctx, np.array([pt.x, pt.y]), np.array([1.0, 0.0]), h, ctx["buf"])
                ctx["occ"].add(pt.x, pt.y, 4.0)


# ------------------------------------------------------------------------------------------------ junctions + signs

def _junctions(ctx):
    """Ground-level junctions near the tile: [{"p": world xy, "arms": [...]}], 3+ arms each."""
    Sg, trees, tbox = ctx["Sg"], ctx["trees"], ctx["tbox"]
    ids = np.array([j for j in trees["roads"].query(tbox.buffer(250.0)) if Sg["cls"][j] in S.DRIVABLE], dtype=np.int64)
    if len(ids) < 2:
        return []
    geoms = Sg["geom"][ids]
    a, b = STRtree(geoms).query(geoms, predicate="intersects")
    nodes, cells = [], {}
    for ia, ib in zip(a, b):
        if ia >= ib:
            continue
        i, j = int(ids[ia]), int(ids[ib])
        x = geoms[ia].intersection(geoms[ib])
        for q in getattr(x, "geoms", [x]):
            if q.is_empty or q.geom_type != "Point":
                continue
            if _level_at(Sg["levels"][i], geoms[ia].project(q, normalized=True)) or \
               _level_at(Sg["levels"][j], geoms[ib].project(q, normalized=True)):
                continue
            key = (int(q.x // 4), int(q.y // 4))
            hit = None
            for cx in (key[0] - 1, key[0], key[0] + 1):
                for cz in (key[1] - 1, key[1], key[1] + 1):
                    for n in cells.get((cx, cz), ()):
                        if abs(nodes[n]["p"][0] - q.x) < 4 and abs(nodes[n]["p"][1] - q.y) < 4:
                            hit = n
            if hit is None:
                hit = len(nodes)
                nodes.append({"p": np.array([q.x, q.y]), "segs": set()})
                cells.setdefault(key, []).append(hit)
            nodes[hit]["segs"].update((i, j))
    out = []
    for nd in nodes:
        arms = []
        P = Point(*nd["p"])
        for s in nd["segs"]:
            g = Sg["geom"][s]
            st = g.project(P)
            ow = int(Sg["oneway"][s])
            for sgn, length in ((-1, st), (1, g.length - st)):
                if length < 4:
                    continue
                d = _unit(_xy(g.interpolate(st + sgn * min(8.0, length))) - nd["p"])
                arms.append({"seg": s, "sgn": sgn, "st": st, "len": length, "dir": d, "cls": Sg["cls"][s],
                             "rank": _rank(Sg, s), "name": Sg["name"][s], "w": float(Sg["width"][s]),
                             "link": bool(Sg["link"][s]), "in": ow == 0 or ow == -sgn, "out": ow == 0 or ow == sgn,
                             "road": Sg["name"][s] or f"{Sg['cls'][s]}:{s}"})
        # unnamed pieces of the same street meeting head-on are one road
        for x_ in arms:
            for y_ in arms:
                if x_ is not y_ and x_["cls"] == y_["cls"] and not x_["name"] and not y_["name"] \
                        and x_["dir"] @ y_["dir"] < -0.85:
                    y_["road"] = x_["road"] = min(x_["road"], y_["road"])
        if len(arms) >= 3 and len({x_["road"] for x_ in arms}) >= 2:
            out.append({"p": nd["p"], "arms": arms})
    return out


def _arm_point(ctx, arm, d, off, travel_sgn):
    """World point d m along the arm from the junction, off m to the right of traffic moving `travel_sgn`
    (+1 away from the junction, -1 toward it). Returns (point, arm outward dir at that point, right unit)."""
    g = ctx["Sg"]["geom"][arm["seg"]]
    s = arm["st"] + arm["sgn"] * d
    t = _tan(g, s) * arm["sgn"]               # outward along the arm
    travel = t * travel_sgn
    r = _right(travel)
    return _xy(g.interpolate(s)) + r * off, t, r


def _place(ctx, p, r, along, tries=(0, 3, -3, 6), side=None, steps=(0.0,), pad=0.5):
    """First free spot near p (world): shift along `along` and sideways (`side`). None when all taken."""
    Sg, trees, B, occ = ctx["Sg"], ctx["trees"], ctx["B"], ctx["occ"]
    for so in steps:
        for t in tries:
            q = p + along * t + (side * so if side is not None else 0)
            if occ.free(q[0], q[1], r) and _ground_ok(q[0], q[1], r, Sg, trees, B, pad=pad, elev=8.0):
                return q
    return None


def _dup(ctx, kind, p, n2, dist, text=None):
    for x, y, z, fx, fz, w, h, k, tx in ctx["sg"]:
        if k != kind or (text is not None and tx != text):
            continue
        if (x + ctx["ox"] - p[0]) ** 2 + (z + ctx["oz"] - p[1]) ** 2 < dist * dist and fx * n2[0] + fz * n2[1] > 0.5:
            return True
    return False


def _post_sign(ctx, p, n2, shape, w, h, bottom, front, inner=None, kind=None, text="", face=None):
    """Sign on one galvanised post at world p, board facing n2."""
    buf = ctx["buf"]
    base = _L(ctx, p)
    c = base + UP * (bottom + h / 2) + np.array([n2[0], 0, n2[1]]) * 0.06
    beam(buf, base, base + UP * (bottom + h - 0.05), 0.08, GALV, caps=(False, True))
    panel(buf, c, n2, w, h, front, SIGN_BACK, shape, 0.025)
    proud = 0.0125
    if inner is not None:
        iw, ih, icol, ishape = inner
        proud += 0.02
        panel(buf, c + np.array([n2[0], 0, n2[1]]) * 0.02, n2, iw, ih, icol, None, ishape, 0.025)
    if kind:
        fw, fh = face or (w, h)
        _face(ctx, kind, c, n2, fw, fh, text, proud + 0.025)
    ctx["occ"].add(p[0], p[1], 0.5)
    _count(ctx, kind or "sign")


def _speed(ctx, cls, p):
    dense = _dens(p[0], p[1], 150.0, ctx["trees"]) >= CITY_DENSE
    if cls == "motorway":
        return 100
    if cls == "trunk":
        return 80 if dense else 100
    if cls == "primary":
        return 50 if dense else 80
    return 50


def _signs(ctx):
    Sg, trees = ctx["Sg"], ctx["trees"]
    for J in _junctions(ctx):
        P = J["p"]
        arms = J["arms"]
        for arm in arms:
            others = [o for o in arms if o["road"] != arm["road"]]
            if not others:
                continue
            top = max(o["rank"] for o in others)
            # ---- stop / give way where a minor road meets a bigger one
            if arm["in"] and 2 <= arm["rank"] <= 4 and not arm["link"] and top >= max(arm["rank"] + 2, 4) and arm["len"] > 14:
                q, t, r = _arm_point(ctx, arm, min(7.0 + max(o["w"] for o in others) / 2, arm["len"] - 4), arm["w"] / 2 + 1.0, -1)
                if _own(ctx, *q):
                    stop = top >= 6 or top - arm["rank"] >= 3
                    kind = "stop" if stop else "yield"
                    if not _dup(ctx, kind, q, t, 8.0):
                        q2 = _place(ctx, q, 0.35, t, tries=(0, 2, 4), side=r, steps=(0.0, 0.6))
                        if q2 is not None:
                            if stop:
                                _post_sign(ctx, q2, t, "oct", 0.75, 0.75, 1.9, RED, kind="stop", text="STOP")
                            else:
                                _post_sign(ctx, q2, t, "tri", 0.9, 0.8, 1.9, RED, inner=(0.62, 0.54, WHITE, "tri"),
                                           kind="yield", text="")
            # ---- speed limit after the junction on main roads
            if arm["out"] and arm["rank"] >= 4 and not arm["link"] and top >= 3 and arm["len"] > 45:
                q, t, r = _arm_point(ctx, arm, min(40.0, arm["len"] - 10), arm["w"] / 2 + 1.2, 1)
                if _own(ctx, *q) and not _dup(ctx, "speed", q, -t, 220.0):
                    q2 = _place(ctx, q, 0.4, t, tries=(0, 4, 8, -4), side=r, steps=(0.0, 0.8))
                    if q2 is not None:
                        v = _speed(ctx, arm["cls"], q2)
                        _post_sign(ctx, q2, -t, "disc", 0.75, 0.75, 2.0, RED, inner=(0.58, 0.58, WHITE, "disc"),
                                   kind="speed", text=str(v))
            # ---- direction sign before junctions on trunk roads and motorways
            if arm["in"] and arm["rank"] >= 7 and not arm["link"] and arm["len"] > 70:
                _direction_sign(ctx, J, arm, others)
        _name_post(ctx, J)


def _exit_text(ctx, J, arm, others):
    Sg = ctx["Sg"]
    outs = [o for o in others if o["out"]]
    if not outs:
        return None
    o = sorted(outs, key=lambda x: (not x["link"], -x["rank"]))[0]
    if o["link"]:
        g = Sg["geom"][o["seg"]]
        far = _xy(g.interpolate(o["st"] + o["sgn"] * o["len"]))
        best = None
        for j in ctx["trees"]["roads"].query(Point(*far).buffer(25.0)):
            if Sg["cls"][j] in S.DRIVABLE and not Sg["link"][j] and Sg["name"][j] and Sg["name"][j] != arm["name"] \
                    and Sg["geom"][j].distance(Point(*far)) < 25:
                best = Sg["name"][j]; break
        if best:
            return plain(best)
        d = _unit(far - J["p"])
    else:
        if o["name"] and o["name"] != arm["name"]:
            return plain(o["name"])
        d = o["dir"]
    t = town_ahead(ctx["cache"], J["p"][0], J["p"][1], d)
    return f"{t[0]} {round(t[1])} km" if t else None


def _direction_sign(ctx, J, arm, others):
    Sg, trees, buf = ctx["Sg"], ctx["trees"], ctx["buf"]
    d = min(170.0, arm["len"] - 20.0)
    if d < 50:
        return
    q, t, r = _arm_point(ctx, arm, d, 0.0, -1)          # on the centre line, t: outward (= facing traffic)
    if not _own(ctx, *q) or _dup(ctx, "dir", q, t, 350.0):
        return
    g = Sg["geom"][arm["seg"]]
    if _level_at(Sg["levels"][arm["seg"]], g.project(Point(*q), normalized=True)):
        return
    lines = []
    ex = _exit_text(ctx, J, arm, others)
    if ex:
        lines.append(ex)
    ah = town_ahead(ctx["cache"], q[0], q[1], -t)
    if ah:
        s = f"{ah[0]} {round(ah[1])} km"
        if not any(l.split(" ")[0] == s.split(" ")[0] and l.rsplit(" ", 2)[0] == ah[0] for l in lines):
            lines.append(s)
    if not lines:
        return
    text = "|".join(lines)
    W = arm["w"]
    dense = _dens(q[0], q[1], 150.0, trees) >= CITY_DENSE
    gantry = dense and (arm["cls"] == "motorway" or (arm["cls"] == "trunk" and Sg["oneway"][arm["seg"]]))
    bh = 0.9 + 0.55 * len(lines)
    if gantry:
        legs = [q + r * (W / 2 + 1.3), q - r * (W / 2 + 1.3)]
        if all(ctx["occ"].free(l[0], l[1], 0.5) and _ground_ok(l[0], l[1], 0.35, Sg, trees, B=ctx["B"], pad=0.6,
                                                                 own=arm["seg"], own_pad=0.6) for l in legs):
            bw = min(max(W - 1.0, 4.0), 7.0)
            yb = 7.8
            L0, L1 = _L(ctx, legs[0]), _L(ctx, legs[1])
            for Lg in (L0, L1):
                beam(buf, Lg, Lg + UP * (yb + 0.4), 0.4, GALV, caps=(False, True))
            beam(buf, L0 + UP * yb, L1 + UP * yb, (0.35, 0.7), GALV, caps=(True, True))
            centre = q + r * (W / 2 - bw / 2 - 0.4)
            c = _L(ctx, centre, yb + 0.3 - bh / 2) + np.array([t[0], 0, t[1]]) * 0.25
            panel(buf, c, t, bw, bh, GREEN, SIGN_BACK, "rect", 0.08, sides=True)
            _face(ctx, "dir", c, t, bw - 0.3, bh - 0.2, text, 0.04 + 0.025)
            for l in legs:
                ctx["occ"].add(l[0], l[1], 0.8)
            _count(ctx, "dir_gantry")
            return
        # a median too narrow for a leg: a cantilever from the outside verge reaching over the right lanes
        leg = q + r * (W / 2 + 1.3)
        if ctx["occ"].free(leg[0], leg[1], 0.5) and _ground_ok(leg[0], leg[1], 0.35, Sg, trees, ctx["B"], pad=0.6,
                                                               own=arm["seg"], own_pad=0.6):
            bw = min(max(W * 0.55, 4.0), 6.0)
            yb = 7.8
            L0 = _L(ctx, leg)
            beam(buf, L0, L0 + UP * (yb + 0.4), 0.45, GALV, caps=(False, True))
            tip = q + r * (W / 2 - bw - 0.6)
            beam(buf, L0 + UP * yb, _L(ctx, tip, yb), (0.3, 0.6), GALV, caps=(False, True))
            centre = q + r * (W / 2 - bw / 2 - 0.2)
            c = _L(ctx, centre, yb + 0.3 - bh / 2) + np.array([t[0], 0, t[1]]) * 0.25
            panel(buf, c, t, bw, bh, GREEN, SIGN_BACK, "rect", 0.08, sides=True)
            _face(ctx, "dir", c, t, bw - 0.3, bh - 0.2, text, 0.04 + 0.025)
            ctx["occ"].add(leg[0], leg[1], 0.8)
            _count(ctx, "dir_cantilever")
            return
    # roadside board on two posts
    bw = 3.6
    p0 = q + r * (W / 2 + 0.9 + bw / 2)
    p0 = _place(ctx, p0, 1.2, t, tries=(0, 6, -6, 12), side=r, steps=(0.0, 1.0, 2.0), pad=0.4)
    if p0 is None:
        return
    base = _L(ctx, p0)
    u = np.array([-t[1], 0, t[0]])
    for o in (-1.2, 1.2):
        b0 = base + u * o
        beam(buf, b0, b0 + UP * (2.2 + bh - 0.1), 0.12, GALV, caps=(False, True))
    c = base + UP * (2.2 + bh / 2) + np.array([t[0], 0, t[1]]) * 0.1
    panel(buf, c, t, bw, bh, GREEN, SIGN_BACK, "rect", 0.06, sides=True)
    _face(ctx, "dir", c, t, bw - 0.3, bh - 0.2, text, 0.03 + 0.025)
    ctx["occ"].add(p0[0], p0[1], 2.0)
    _count(ctx, "dir_board")


def _name_post(ctx, J):
    """One post at a corner of the junction with a blade for each named road (up to two)."""
    arms = J["arms"]
    A = next((a for a in arms if a["name"] and not a["link"]), None)
    if A is None:
        return
    B_ = next((a for a in arms if a["road"] != A["road"] and abs(a["dir"] @ A["dir"]) < 0.9), None)
    if B_ is None:
        return
    p = J["p"] + A["dir"] * (B_["w"] / 2 + 2.0) + B_["dir"] * (A["w"] / 2 + 2.0)
    texts = [plain(A["name"])[:30]]
    if not _own(ctx, *p) or any(k == "name" and tx == texts[0] and (x + ctx["ox"] - p[0]) ** 2 + (z + ctx["oz"] - p[1]) ** 2 < 45 ** 2
                                for x, y, z, fx, fz, w, h, k, tx in ctx["sg"]):
        return
    q = _place(ctx, p, 0.3, A["dir"], tries=(0, 1.5, 3))
    if q is None:
        return
    buf = ctx["buf"]
    base = _L(ctx, q)
    beam(buf, base, base + UP * 3.25, 0.07, GALV, caps=(False, True))
    blades = [A] + ([B_] if B_["name"] and not B_["link"] and plain(B_["name"]) != texts[0] else [])
    for k, a in enumerate(blades):
        text = plain(a["name"])[:30]
        bw = float(np.clip(0.11 * len(text) + 0.25, 0.8, 2.6))
        n2 = _right(a["dir"])
        c = base + UP * (3.05 - 0.28 * k) + np.array([a["dir"][0], 0, a["dir"][1]]) * (bw / 2 - 0.1)
        panel(buf, c, n2, bw, 0.22, BLUE, BLUE, "rect", 0.03)
        _face(ctx, "name", c, n2, bw - 0.04, 0.2, text, 0.015 + 0.025)
        _face(ctx, "name", c, -n2, bw - 0.04, 0.2, text, 0.015 + 0.025)
    ctx["occ"].add(q[0], q[1], 0.4)
    _count(ctx, "name_post")


# ------------------------------------------------------------------------------------------------ km posts

def _km_posts(ctx):
    Sg, trees, tbox, buf = ctx["Sg"], ctx["trees"], ctx["tbox"], ctx["buf"]
    if not _towns(ctx["cache"]):
        return
    for i in trees["roads"].query(tbox):
        if Sg["cls"][i] not in ("trunk", "motorway") or Sg["link"][i] or _elevated(i, Sg):
            continue
        g = Sg["geom"][i]
        L = g.length
        ow = int(Sg["oneway"][i])
        fwd = 1 if ow >= 0 else -1                    # direction of travel along the drawing
        s = float(stable_hash(str(Sg["id"][i])) % 1000)
        while s < L - 8:
            if s > 8:
                p = _xy(g.interpolate(s))
                t = _tan(g, s) * fwd
                r = _right(t)
                q = p + r * (float(Sg["width"][i]) / 2 + 1.6)
                if _own(ctx, *q):
                    q = _place(ctx, q, 0.35, t, tries=(0, 4, -4, 8), side=r, steps=(0.0, 0.7), pad=0.4)
                    if q is not None:
                        _km_post(ctx, q, t, both=(ow == 0))
            s += 1000.0


def _km_post(ctx, q, t, both):
    buf = ctx["buf"]
    base = _L(ctx, q)
    n2 = -t
    faces = []
    a = town_ahead(ctx["cache"], q[0], q[1], t)
    if a:
        faces.append((n2, f"{a[0].upper()}|{round(a[1])}"))
    if both:
        b = town_ahead(ctx["cache"], q[0], q[1], -t)
        if b:
            faces.append((-n2, f"{b[0].upper()}|{round(b[1])}"))
    if not faces:
        return
    panel(buf, base + UP * 0.40, n2, 0.5, 0.8, KM_BODY, KM_BODY, "rect", 0.2, sides=True)
    panel(buf, base + UP * 0.97, n2, 0.5, 0.34, KM_TOP, KM_TOP, "rect", 0.2, sides=True)
    for f2, text in faces:
        _face(ctx, "km", base + UP * 0.64, f2, 0.46, 0.62, text, 0.1 + 0.025)
    ctx["occ"].add(q[0], q[1], 0.5)
    _count(ctx, "km_post")


# ------------------------------------------------------------------------------------------------ billboards

def _billboards(ctx):
    Sg, trees, tbox = ctx["Sg"], ctx["trees"], ctx["tbox"]
    for i in trees["roads"].query(tbox):
        cls = Sg["cls"][i]
        big = cls in BB_CLASSES
        small = cls in ("secondary", "tertiary")
        if not (big or small) or Sg["link"][i] or _elevated(i, Sg):
            continue
        g = Sg["geom"][i]
        L = g.length
        h = stable_hash(str(Sg["id"][i]) + "bb")
        ow = int(Sg["oneway"][i])
        s = float(h % 300) + 20
        k = 0
        while s < L - 15:
            hk = stable_hash(f"{Sg['id'][i]}:bb{k}")
            step = 300.0 + hk % 300 if big else 330.0 + hk % 200
            if big or hk % 3 == 0:
                if ow:
                    side = 1
                else:
                    side = 1 if (k + h) % 2 else -1
                p = _xy(g.interpolate(s))
                if _own(ctx, *p):
                    _billboard(ctx, i, s, side, ow, hk, big)
            s += step; k += 1


def _billboard(ctx, i, s, side, ow, hk, big):
    Sg, trees, B, buf = ctx["Sg"], ctx["trees"], ctx["B"], ctx["buf"]
    g = Sg["geom"][i]
    p = _xy(g.interpolate(s))
    if _dens(p[0], p[1], 150.0, trees) < (BB_DENSE if big else SMALL_BB_DENSE):
        return
    if _near_footbridge(ctx, *p, 35.0):
        return
    t = _tan(g, s)
    if ow == -1:
        t = -t
    sv = _right(t) * side                         # this side of the road
    travel = t if side == 1 else -t               # traffic on this side (driving on the right)
    W = (6.0, 8.0, 10.0, 12.0)[hk % 4] if big else 3.0
    H = (3.0 if W <= 8 else 4.0) if big else 2.0
    ang = math.radians(22)
    n2 = _unit(-travel * math.cos(ang) - sv * math.sin(ang))     # faces oncoming traffic, turned to the road
    u2 = np.array([-n2[1], n2[0]])
    reach = abs(u2 @ sv) * W / 2
    w = float(Sg["width"][i])
    c = p + sv * (w / 2 + (3.0 if big else 2.2) + reach)
    ends = [c - u2 * W / 2, c + u2 * W / 2]
    foot = LineString(ends).buffer(0.8)
    if not _poly_ok(foot, Sg, trees, B, pad=1.5 if big else 0.8):
        return
    if not all(ctx["occ"].free(e[0], e[1], 2.0 if big else 1.0) for e in
               [c + u2 * f * W / 2 for f in np.linspace(-1, 1, max(3, int(W // 2) + 1))]):
        return
    for j in trees["roads"].query(foot.buffer(40.0)):
        if Sg["cls"][j] in S.DRIVABLE and _elevated(j, Sg) and Sg["geom"][j].distance(foot) < 30:
            return
    bottom = 6.5 if big else 2.4
    base = _L(ctx, c)
    n3 = np.array([n2[0], 0, n2[1]]); u3 = np.array([u2[0], 0, u2[1]])
    legs = [base] if (W <= 8 and big) else [base - u3 * W / 4, base + u3 * W / 4] if big else [base - u3 * 1.1, base + u3 * 1.1]
    for lg in legs:
        beam(buf, lg - n3 * 0.2, lg - n3 * 0.2 + UP * (bottom + H * 0.5), 0.55 if big else 0.12, BB_STEEL if big else GALV, caps=(False, True))
    centre = base + UP * (bottom + H / 2)
    panel(buf, centre, n2, W, H, BB_STEEL, BB_STEEL, "rect", 0.3 if big else 0.08, sides=True)
    face_c = centre + n3 * ((0.15 if big else 0.04) + 0.02)
    panel(buf, face_c, n2, W - 0.2, H - 0.2, BB_FACE, None, "rect", 0.0)
    if big:
        wk = base + UP * (bottom - 0.25) + n3 * 0.55
        beam(buf, wk - u3 * W / 2, wk + u3 * W / 2, (0.9, 0.08), BB_STEEL, caps=(True, True))
        for f in ((-0.33, 0.33) if W <= 8 else (-0.38, 0.0, 0.38)):
            arm0 = base + UP * (bottom + H) + u3 * W * f + n3 * 0.15
            beam(buf, arm0, arm0 + n3 * 1.1 + UP * 0.15, 0.06, BB_STEEL)
            beam(buf, arm0 + n3 * 1.1 + UP * 0.05, arm0 + n3 * 1.1 + UP * 0.25, (0.45, 0.18), LAMP_HEAD, caps=(True, True))
    ctx["bb"].append([round(float(face_c[0] + n2[0] * 0.025), 2), round(float(face_c[1]), 2),
                      round(float(face_c[2] + n2[1] * 0.025), 2), round(float(n2[0]), 3), round(float(n2[1]), 3),
                      round(W - 0.2, 2), round(H - 0.2, 2), int(hk % 100000)])
    for e in ends + [c]:
        ctx["occ"].add(e[0], e[1], 1.2)
    ctx["occ"].add_poly(foot)
    _count(ctx, "billboard" if big else "small_board")
