"""Street furniture along the real roads: sidewalks, palms, bushes and street lights.

Everything is baked into the tile's mesh (vertex colours, no textures), so a tile full of palms still
costs one draw call. Palms and bushes are Kenney's CC0 Nature Kit models (assets/kenney-nature-kit),
recoloured to Nigerian greens; street lights are built here from boxes.

Only paved main roads (tertiary and up) get furniture: that is where Abuja's palms and lamp posts are.
Nothing is placed on another road or inside a building footprint.
"""
from __future__ import annotations

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from . import meshes as M, style as S
from .geo import stable_hash

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "kenney-nature-kit"
FURNISHED = ("motorway", "trunk", "primary", "secondary", "tertiary")

BARK = (0.40, 0.31, 0.22)
PALM_LEAF = (0.21, 0.40, 0.15)
BUSH = (0.25, 0.43, 0.17)
LEAF = (0.19, 0.36, 0.13)   # leafy shade trees (almond, neem, mango): darker than palms
POLE = (0.56, 0.57, 0.58)
LAMP = (0.95, 0.93, 0.80)
PAVEMENT = (0.63, 0.61, 0.57)

# Kenney model -> (scale to metres, colour per Kenney material name)
MODELS = {
    "tree_palmTall": (6.5, {"woodBark": BARK, "leafsGreen": PALM_LEAF}),
    "tree_palmDetailedTall": (6.0, {"woodBark": BARK, "leafsGreen": PALM_LEAF}),
    "tree_palmBend": (6.0, {"woodBark": BARK, "leafsGreen": PALM_LEAF}),
    "tree_oak": (6.0, {"woodBark": BARK, "leafsGreen": LEAF}),
    "tree_default": (6.5, {"woodBark": BARK, "leafsGreen": LEAF}),
    "plant_bushLarge": (5.0, {"grass": BUSH}),
    "plant_bush": (5.5, {"grass": BUSH}),
}
PALMS = ["tree_palmTall", "tree_palmTall", "tree_palmBend"]
LEAFY = ["tree_oak", "tree_default"]
BUSHES = ["plant_bushLarge", "plant_bush"]


def _quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _node_matrix(n):
    m = np.eye(4)
    if "matrix" in n:
        return np.array(n["matrix"], dtype=float).reshape(4, 4).T
    r = _quat_mat(n.get("rotation", [0, 0, 0, 1]))
    s = np.diag(n.get("scale", [1, 1, 1]))
    m[:3, :3] = r @ s
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


_COMP = {5126: (np.float32, 4), 5125: (np.uint32, 4), 5123: (np.uint16, 2), 5121: (np.uint8, 1)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _accessor(j, bin_, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    dt, size = _COMP[a["componentType"]]
    n = _NCOMP[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", size * n)
    raw = np.frombuffer(bin_, dtype=np.uint8, count=stride * (a["count"] - 1) + size * n, offset=off)
    out = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], size * n), strides=(stride, 1)).copy()
    return out.view(dt).reshape(a["count"], n)


@lru_cache(maxsize=None)
def model(name: str):
    """A Kenney .glb flattened to (pos, idx, colour) in metres, Unity axes (x east, y up, z north)."""
    scale, colours = MODELS[name]
    b = (ASSETS / f"{name}.glb").read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    j = json.loads(b[20:20 + jlen])
    off = 20 + jlen
    blen = struct.unpack_from("<I", b, off)[0]
    bin_ = b[off + 8: off + 8 + blen]
    P, I, C = [], [], []
    count = 0

    def walk(ni, parent):
        nonlocal count
        n = j["nodes"][ni]
        m = parent @ _node_matrix(n)
        if "mesh" in n:
            for p in j["meshes"][n["mesh"]]["primitives"]:
                pos = _accessor(j, bin_, p["attributes"]["POSITION"]).astype(float)
                idx = _accessor(j, bin_, p["indices"]).reshape(-1, 3).astype(np.int64)
                pos = pos @ m[:3, :3].T + m[:3, 3]
                mat = j["materials"][p["material"]]["name"] if "material" in p else ""
                P.append(pos); I.append(idx + count); C.append(np.broadcast_to(colours.get(mat, BARK), (len(pos), 3)))
                count += len(pos)
        for c in n.get("children", []):
            walk(c, m)

    for root in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    pos = np.concatenate(P) * scale
    pos[:, 0] = -pos[:, 0]                       # glTF -> Unity: mirror x, which flips the winding
    idx = np.concatenate(I)[:, ::-1]
    return pos, idx, np.concatenate(C)


@lru_cache(maxsize=6)
def palm(variant):
    """Opaque, curved feather fronds and a tapered leaning trunk. Metres, Y up."""
    verts, faces, colors = [], [], []
    height = 6.4 + .63*variant
    def vertex(pos, rgb):
        verts.append(pos)
        colors.append(rgb)
        return len(verts)-1

    for j in range(5):
        t = j/4
        radius = .13 + .1*(1-t)**3
        for k in range(7):
            angle = k * math.tau/7
            v = vertex([.48*t*t+radius*math.cos(angle),height*t,radius*math.sin(angle)],
                       np.array([.23,.15,.086])*(.65+.35*t))
            if j:
                nxt = v+1 if k<6 else v-6
                faces.extend([[v-7,v,nxt],[v-7,nxt,nxt-7]])

    for i in range(13):
        theta = i*2.39996 + .12*variant
        radial = np.array([math.cos(theta),0,math.sin(theta)])
        side = np.array([-radial[2],0,radial[0]])
        crown = np.array([.48,height,0])
        length = 2.3 + .56*math.sin(3.3*i+variant)
        tone = np.array([.065,.185,.028])*(.58+.055*i)
        def rib(t):
            return crown + radial*(length*t) + np.array([0,t*(.9+.26*i)-2.8*t*t,0])
        for k in range(5):
            t = k/5
            root = rib(t)
            tip = rib(t+.2)
            for sign in [-1,1]:
                fringe = rib(t+.28)+sign*side*(.12+.46*math.sin((t+.12)*math.pi))
                fringe[1] -= .32+.11*math.sin(k+i)
                a = vertex(root,tone)
                b = vertex(tip,tone*.85)
                c = vertex(fringe,tone*1.38)
                # Both orientations, with separate normals for the shaded underside.
                faces.append([a,b,c] if sign<0 else [a,c,b])
                q = vertex(root,tone*.62)
                vertex(tip,tone*.55)
                vertex(fringe,tone*.76)
                faces.append([q,q+2,q+1] if sign<0 else [q,q+1,q+2])
    return np.array(verts),np.array(faces),np.array(colors)


def _place(name, x, z, yaw, part):
    pos, idx, col = palm(int(yaw*7)%6) if name.startswith("tree_palm") else model(name)
    c, s = math.cos(yaw), math.sin(yaw)
    p = pos.copy()
    p[:, 0], p[:, 2] = pos[:, 0] * c - pos[:, 2] * s + x, pos[:, 0] * s + pos[:, 2] * c + z
    part.add(p, idx, col)
    SPOTS.append([x, z, 0.9])


BANNER = (0.10, 0.11, 0.14)
BANNER_MARK = (0.96, 0.71, 0.0)   # Posterity gold


# Lamp heads placed in the tile being built, tile-local [x, z, height]: written to the road file as "lp" so the
# game can switch them on at night (Hydra, 2026-12-17: "night time where the streetlights come on").
LAMPS = []
# Spots taken by lamps and trees in the tile being built, tile-local [x, z, radius]: furniture.py keeps its
# signs, boards and poles off them.
SPOTS = []


def _street_light(x, z, dx, dz, part, banner=False):
    """8 m pole with a 1.8 m arm reaching over the road (dx, dz: unit vector towards the road).
    banner: a dark Posterity flag with a gold mark hangs off the pole, facing the traffic."""
    for walls, roof, _ in [M.box(x, z, 0.2, 0.2, 8.0)]:
        part.add(*walls, POLE); part.add(*roof, POLE)
    if banner:
        # Flag along the road (perpendicular to dx, dz), on the side away from the carriageway.
        yaw = math.atan2(dz, dx) + math.pi / 2
        bx, bz = x - dx * 0.05 + dz * 0.42, z - dz * 0.05 - dx * 0.42
        w, r, b = M.box(bx, bz, 0.7, 0.04, 1.6, y=4.6, yaw=yaw)
        part.add(*w, BANNER); part.add(*r, BANNER); part.add(*b, BANNER)
        w, r, b = M.box(bx, bz, 0.4, 0.06, 0.5, y=5.5, yaw=yaw)
        part.add(*w, BANNER_MARK); part.add(*r, BANNER_MARK); part.add(*b, BANNER_MARK)
    yaw = math.atan2(dz, dx)
    w, r, _ = M.box(x + dx * 0.9, z + dz * 0.9, 1.8, 0.12, 0.12, y=7.85, yaw=yaw)
    part.add(*w, POLE); part.add(*r, POLE)
    w, r, b = M.box(x + dx * 1.75, z + dz * 1.75, 0.6, 0.25, 0.14, y=7.7, yaw=yaw)
    part.add(*w, POLE); part.add(*r, POLE); part.add(*b, LAMP)
    LAMPS.append([round(x + dx * 1.75, 1), round(z + dz * 1.75, 1), 7.6])
    SPOTS.append([x, z, 0.6])


def _clear(pt: Point, B, Sg, trees, own: int) -> bool:
    """True if pt is off every drivable road (by its half width + 1.2 m) and outside buildings."""
    for i in trees["roads"].query(pt.buffer(16)):
        cls = Sg["cls"][i]
        if cls not in S.DRIVABLE:
            continue
        half = float(Sg["width"][i]) / 2
        if shapely.distance(pt, Sg["geom"][i]) < half + (0.3 if i == own else 1.2):
            return False
    for i in trees["buildings"].query(pt.buffer(40)):
        if shapely.distance(pt, B["geom"][i]) < 1.0:
            return False
    return True


LIT_ONLY = ("residential", "unclassified", "living_street")


def light_street(i, line_world: LineString, width: float, ox: float, oz: float, tbox, B, Sg, trees, props):
    """Smaller paved streets: street lights only, one about every 60 m, alternating sides (Hydra, 2026-12-17:
    "add street lamps to smaller roads"). No sidewalks or trees here, so tiles stay light for 4 GB phones."""
    seg = line_world.intersection(tbox)
    for ln in getattr(seg, "geoms", [seg]):
        if ln.geom_type != "LineString" or ln.length < 25:
            continue
        d, k = 12.0, 0
        while d < ln.length - 5:
            p0, p1 = ln.interpolate(d - 1), ln.interpolate(d + 1)
            tx, tz = p1.x - p0.x, p1.y - p0.y
            n = math.hypot(tx, tz) or 1
            tx, tz = tx / n, tz / n
            sd = -1 if (k + stable_hash(f"{round(p0.x)},{round(p0.y)}")) % 2 else 1
            nx, nz = tz * -sd, -tx * -sd
            off = width / 2 + 1.6
            pt = Point(p0.x + nx * off, p0.y + nz * off)
            if tbox.contains(pt) and _clear(pt, B, Sg, trees, i):
                _street_light(pt.x - ox, pt.y - oz, -nx, -nz, props)
            d += 60.0; k += 1


def furnish(i, line_world: LineString, width: float, oneway: bool, ox: float, oz: float, tbox,
            B, Sg, trees, props, walks):
    """Sidewalks (into `walks`) and palms, bushes and street lights (into `props`) for road i."""
    cls = Sg["cls"][i]
    y = S.road_y(cls)
    # Sidewalks: a 2.2 m strip beyond the kerb, cut away wherever another road crosses.
    sides = [-1] if oneway else [-1, 1]          # -1 = right of the direction of travel
    strip = None
    for sd in sides:
        band = shapely.buffer(line_world, sd * (width / 2 + 2.2), single_sided=True, cap_style="flat")
        strip = band if strip is None else strip.union(band)
    if strip is not None and not strip.is_empty:
        strip = strip.difference(shapely.buffer(line_world, width / 2, cap_style="flat"))
        near = [k for k in trees["roads"].query(strip) if k != i and Sg["cls"][k] in S.DRIVABLE]
        if near:
            cut = shapely.union_all([shapely.buffer(Sg["geom"][k], float(Sg["width"][k]) / 2 + 0.3)
                                     for k in near])
            strip = strip.difference(cut)
        strip = strip.intersection(tbox)
        for poly in getattr(strip, "geoms", [strip]):
            if poly.geom_type != "Polygon" or poly.area < 1:
                continue
            try:
                rings = [M.clean_ring(np.asarray(poly.exterior.coords)[:, :2] - [ox, oz])]
                rings += [M.clean_ring(np.asarray(r.coords)[:, :2] - [ox, oz]) for r in poly.interiors]
                walks.add(*M.flat_polygon([r for r in rings if len(r) >= 3], y + 0.14), PAVEMENT)
            except Exception:
                pass

    # Main roads: a palm or bush every ~22 m and a street light every ~66 m. Smaller roads: lights only,
    # every ~66 m. About 6-10k triangles in a busy tile.
    seg = line_world.intersection(tbox)
    for ln in getattr(seg, "geoms", [seg]):
        if ln.geom_type != "LineString" or ln.length < 10:
            continue
        step = 16.0 if cls in ("primary", "trunk") else 22.0
        green = cls in ("motorway", "trunk", "primary")
        d = 7.0
        while d < ln.length - 3:
            p0, p1 = ln.interpolate(d - 1), ln.interpolate(d + 1)
            tx, tz = p1.x - p0.x, p1.y - p0.y
            n = math.hypot(tx, tz) or 1
            tx, tz = tx / n, tz / n
            h = stable_hash(f"{round(p0.x)},{round(p0.y)}")
            for sd in sides:
                # right of travel = (tz, -tx)
                nx, nz = tz * -sd, -tx * -sd
                off = width / 2 + 2.7
                wx, wz = p0.x + nx * off, p0.y + nz * off
                pt = Point(wx, wz)
                if not tbox.contains(pt) or not _clear(pt, B, Sg, trees, i):
                    continue
                lx, lz = wx - ox, wz - oz
                k = int(d // step)
                yaw = (h % 360) * math.pi / 180
                if k % 4 == 0:
                    _street_light(lx, lz, -nx, -nz, props, banner=green and (k // 4) % 2 == 0)
                elif not green:
                    # Secondary and tertiary streets: a leafy shade tree at about every other spot.
                    if (h >> 3) % 2:
                        _place(LEAFY[(h + k) % len(LEAFY)], lx, lz, yaw, props)
                elif (h >> 3) % 8 < 6:
                    _place(PALMS[(h + k) % len(PALMS)], lx, lz, yaw, props)
                elif (h >> 3) % 8 < 7:
                    _place(LEAFY[(h + k) % len(LEAFY)], lx, lz, yaw, props)
                else:
                    _place(BUSHES[(h + k) % len(BUSHES)], lx, lz, yaw, props)
            # Dual carriageways (each direction is its own one-way road): plant the median on the left
            # with bushes, and a palm now and then where the median is wide enough.
            if oneway and green:
                nx, nz = -tz, tx                          # left of travel
                for j, off in enumerate((width / 2 + 1.4, width / 2 + 3.2)):
                    pt = Point(p0.x + nx * off, p0.y + nz * off)
                    if not tbox.contains(pt) or not _clear(pt, B, Sg, trees, i):
                        break
                    lx, lz = pt.x - ox, pt.y - oz
                    if j == 0:
                        _place(BUSHES[(h + 1) % len(BUSHES)], lx, lz, (h % 90) * 0.07, props)
                        q = ln.interpolate(min(d + step / 2, ln.length))
                        qp = Point(q.x + nx * off, q.y + nz * off)
                        if tbox.contains(qp) and _clear(qp, B, Sg, trees, i):
                            _place(BUSHES[h % len(BUSHES)], qp.x - ox, qp.y - oz, (h % 70) * 0.09, props)
                    elif (h >> 5) % 3 == 0:
                        _place(PALMS[h % len(PALMS)], lx, lz, (h % 360) * math.pi / 180, props)
            d += step
