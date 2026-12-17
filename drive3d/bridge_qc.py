"""Bridge and flyover checker for built road tiles (local build output or the live map).

Usage:
  python -m drive3d.bridge_qc --dir /out/world --bbox 7.47,9.03,7.52,9.08
  python -m drive3d.bridge_qc --live --bbox 7.47,9.03,7.52,9.08 [--cache .cache/nigeria]
  (add --glb to compare the tile meshes with the road files; --json report.json for the full list)

Each road file (roads/15/x/y.json) holds the drivable lines of one tile in tile-local metres; a raised
line carries "e", the deck height (m) at each point. The game follows a deck only while its surface stays
within 0.9 m of the car (RoadNetwork.Surface), and pitches the car over at most a 15 % slope, so:
  grade      a deck segment steeper than 8 %
  dangling   a raised line end (e > 0.3 m) where no other line end within 2 m is at the same height:
             the surface stops in the air (an "incomplete bridge") or jumps to another level
  seam       the same, on a tile edge: the two halves of one road disagree across the tile boundary
  clearance  a deck over another road with less than 5.3 m between the surfaces, anywhere over the width
             of the road below (+-8 m along the deck around the crossing, wider at a slant)
  no_cross   a raised run longer than 60 m with no road, rail line or water under it (report only)
  mesh       the tile mesh's road surface is not at the height the road file says (--glb)
  river      (with --cache) a drivable road with no bridge flag crossing a mapped river or canal
             (bridge_candidates.parquet; strong = motorway/trunk/primary/secondary), so a car would drive
             through the water at ground level (report only: the map data lacks the bridge)
"""
from __future__ import annotations
import argparse, gzip, io, json, math, struct, sys, time, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely import STRtree

from . import geo

LIVE = "https://posterity-live.posterity-live.workers.dev/world/nigeria/v2/10"
GRADE_MAX = 0.08
RAISED = 0.3
CLEAR_MIN = 5.3


# ------------------------------------------------------------------------------------------- sources

class Local:
    def __init__(self, root):
        self.root = Path(root)

    def road(self, tx, ty):
        p = self.root / "roads" / "15" / str(tx) / f"{ty}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def glb(self, tx, ty):
        p = self.root / "tiles" / "15" / str(tx) / f"{ty}.glb.gz"
        return gzip.decompress(p.read_bytes()) if p.exists() else None


class Live:
    """The published map, one zoom-10 block index at a time; members are cached on disk."""

    def __init__(self, cache):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.idx = {}

    def _get(self, url, rng=None):
        req = urllib.request.Request(url, headers={"User-Agent": "UnityPlayer"})
        if rng:
            req.add_header("Range", f"bytes={rng[0]}-{rng[0] + rng[1] - 1}")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 + 3 * attempt)

    def _block(self, bx, by):
        if (bx, by) not in self.idx:
            p = self.cache / f"{bx}_{by}.idx.json"
            if not p.exists():
                try:
                    p.write_bytes(self._get(f"{LIVE}/{bx}/{by}.idx.json"))
                except Exception:
                    p.write_text("{}")
            self.idx[(bx, by)] = json.loads(p.read_text())
        return self.idx[(bx, by)]

    def _member(self, kind, tx, ty):
        bx, by = tx >> 5, ty >> 5
        ix = self._block(bx, by)
        ent = (ix.get(kind) or {}).get(f"{tx}/{ty}")
        if not ent:
            return None
        p = self.cache / f"{ix['bin']}_{kind}_{tx}_{ty}.gz"
        if not p.exists():
            p.write_bytes(self._get(f"{LIVE}/{bx}/{ix['bin']}", ent))
        return gzip.decompress(p.read_bytes())

    def road(self, tx, ty):
        b = self._member("r", tx, ty)
        return json.loads(b) if b else None

    def glb(self, tx, ty):
        return self._member("t", tx, ty)


# ------------------------------------------------------------------------------------------- loading

class Lines:
    def __init__(self):
        self.tile, self.k, self.name, self.cls, self.w, self.pts, self.e, self.raised = [], [], [], [], [], [], [], []
        self.rail = []

    def add(self, tx, ty, data):
        ox, oz = geo.tile_origin(tx, ty)
        for k, ln in enumerate(data.get("lines", [])):
            p = np.asarray(ln["p"], float) + [ox, oz]
            if len(p) < 2:
                continue
            e = np.asarray(ln["e"], float) if "e" in ln else np.zeros(len(p))
            self.tile.append((tx, ty)); self.k.append(k); self.name.append(ln.get("n") or "")
            self.cls.append(ln.get("c")); self.w.append(float(ln.get("w", 6))); self.pts.append(p); self.e.append(e)
            self.raised.append(bool(e.max() > RAISED))
        for r in data.get("rl", []):
            p = np.asarray(r["p"], float) + [ox, oz]
            if len(p) >= 2:
                self.rail.append(shapely.LineString(p))


def tiles_for(bbox):
    return list(geo.tiles_in_bbox(bbox))


def load(src, bbox):
    core = tiles_for(bbox)
    coreset = set(core)
    ring = {(tx + dx, ty + dy) for tx, ty in core for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    L = Lines()
    present = set()
    for t in sorted(ring):
        d = src.road(*t)
        if d is not None:
            L.add(*t, d)
            present.add(t)
    L.core = coreset
    L.present = present
    return L


def where(p):
    lon, lat = geo.unproject(float(p[0]), float(p[1]))
    return f"{lat:.5f},{lon:.5f}"


# ------------------------------------------------------------------------------------------- checks

def check(L, water=None, glb_src=None):
    issues = []
    n = len(L.pts)
    lines = [shapely.LineString(p) for p in L.pts]
    tree = STRtree(lines)
    core = [i for i in range(n) if L.tile[i] in L.core]

    def issue(kind, i, p, value, msg):
        issues.append({"kind": kind, "tile": f"{L.tile[i][0]}/{L.tile[i][1]}", "line": L.k[i], "name": L.name[i],
                       "cls": L.cls[i], "at": where(p), "value": round(float(value), 3), "msg": msg})

    # (1) grades
    max_grade = {}
    for i in core:
        if not L.raised[i]:
            continue
        p, e = L.pts[i], L.e[i]
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        de = np.abs(np.diff(e))
        g = np.where(d > 0.05, de / np.maximum(d, 0.05), np.where(de > 0.05, 9.99, 0))
        # Over 6 m windows too: single 1 m pieces at tile edges exaggerate rounding.
        k = int(np.argmax(g))
        max_grade[i] = float(g[k])
        if g[k] > GRADE_MAX:
            issue("grade", i, p[k], g[k], f"{100 * g[k]:.0f}% from {e[k]:.1f} m to {e[k + 1]:.1f} m over {d[k]:.1f} m")

    # (2)+(3) dangling ends, seams
    ends = []   # (line, which end)
    for i in range(n):
        ends.append((i, 0)); ends.append((i, -1))
    ept = shapely.points(np.array([L.pts[i][j] for i, j in ends]))
    etree = STRtree(ept)
    for a, (i, j) in enumerate(ends):
        if L.tile[i] not in L.core:
            continue
        h = L.e[i][j]
        if h <= RAISED:
            continue
        p = L.pts[i][j]
        near = [b for b in etree.query(ept[a], predicate="dwithin", distance=2.0) if ends[b][0] != i]
        if any(abs(L.e[ends[b][0]][ends[b][1]] - h) < 0.5 for b in near):
            continue
        # A raised end merging into the middle of another deck (a slip road onto a flyover) is fine too.
        ok = False
        for m in tree.query(shapely.Point(p).buffer(2.0)):
            if m == i:
                continue
            q = L.pts[m]
            dd = np.linalg.norm(q - p, axis=1)
            kk = int(np.argmin(dd))
            if dd[kk] < 6.5 and abs(L.e[m][kk] - h) < 0.5 and lines[m].distance(shapely.Point(p)) < 2.0:
                ok = True
                break
        if ok:
            continue
        ox, oz = geo.tile_origin(*L.tile[i])
        x1, z1 = geo.tile_origin(L.tile[i][0] + 1, L.tile[i][1] - 1)
        on_edge = min(abs(p[0] - ox), abs(p[0] - x1), abs(p[1] - oz), abs(p[1] - z1)) < 0.3
        if on_edge:
            nb = [b for b in near if L.tile[ends[b][0]] != L.tile[i]]
            if not nb:
                # neighbour tile not loaded (outside the area): not judged
                tx, ty = L.tile[i]
                side = (tx + (1 if abs(p[0] - x1) < .3 else -1 if abs(p[0] - ox) < .3 else 0),
                        ty + (-1 if abs(p[1] - z1) < .3 else 1 if abs(p[1] - oz) < .3 else 0))
                if side not in L.present:
                    continue
            others = ", ".join(f"{L.e[ends[b][0]][ends[b][1]]:.1f}" for b in nb) or "none"
            issue("seam", i, p, h, f"ends at {h:.1f} m on the tile edge; across it: {others}")
        else:
            others = ", ".join(f"{L.e[ends[b][0]][ends[b][1]]:.1f}" for b in near) or "nothing"
            issue("dangling", i, p, h, f"ends at {h:.1f} m; meets {others}")

    # (4) clearance
    seen = set()
    for i in core:
        if not L.raised[i]:
            continue
        p, e = L.pts[i], L.e[i]
        st = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        for j in tree.query(lines[i], predicate="crosses"):
            if j == i:
                continue
            x = lines[i].intersection(lines[j])
            for q in getattr(x, "geoms", [x]):
                if q.geom_type != "Point":
                    continue
                # a shared node is a junction, not a road passing under
                if min(np.linalg.norm(p - [q.x, q.y], axis=1).min(), np.linalg.norm(L.pts[j] - [q.x, q.y], axis=1).min()) < 0.05:
                    continue
                if lines[j].boundary.distance(q) < 1.5 or lines[i].boundary.distance(q) < 1.5:
                    continue
                s = lines[i].project(q)
                k = int(np.clip(np.searchsorted(st, s) - 1, 0, len(st) - 2))
                da = p[k + 1] - p[k]; da /= max(np.linalg.norm(da), 1e-6)
                qq = L.pts[j]; sj = lines[j].project(q)
                stj = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(qq, axis=0), axis=1))])
                kj = int(np.clip(np.searchsorted(stj, sj) - 1, 0, len(stj) - 2))
                db = qq[kj + 1] - qq[kj]; db /= max(np.linalg.norm(db), 1e-6)
                sin = max(abs(da[0] * db[1] - da[1] * db[0]), 0.25)
                half = min(max(8.0, (L.w[j] / 2 + 1.0) / sin), 30.0)
                ss = np.linspace(s - half, s + half, 33)
                ss = ss[(ss >= 0) & (ss <= st[-1])]
                if len(ss) == 0:
                    continue
                top = np.interp(ss, st, e)
                if top.max() < 1.0 and np.interp(s, st, e) < 1.0:
                    continue    # neither raised here: an ordinary crossing or junction
                pts_s = np.column_stack([np.interp(ss, st, p[:, 0]), np.interp(ss, st, p[:, 1])])
                # the lower road's surface right under each sample (its nearest point, within its width)
                low = []
                for ps, hs in zip(pts_s, top):
                    pj = lines[j].project(shapely.Point(ps))
                    dist = lines[j].distance(shapely.Point(ps))
                    if dist > L.w[j] / 2 + 0.5:
                        continue
                    low.append(hs - np.interp(pj, stj, L.e[j]))
                if not low:
                    continue
                gap = min(low, key=abs) if np.interp(s, st, e) < np.interp(sj, stj, L.e[j]) else min(low)
                key = (min(i, j), max(i, j), round(q.x), round(q.y))
                if key in seen:
                    continue
                seen.add(key)
                if abs(gap) < CLEAR_MIN:
                    who = L.name[j] or L.cls[j]
                    issue("clearance", i, (q.x, q.y), abs(gap),
                          f"{abs(gap):.1f} m over {who} (deck {np.interp(s, st, e):.1f} m at the crossing, "
                          f"{top.min():.1f}-{top.max():.1f} m over the road's width)")

    # (5) raised runs with nothing under
    unders = [lines[j] for j in range(n)] + L.rail + (list(water) if water is not None else [])
    utree = STRtree(unders)
    for i in core:
        if not L.raised[i]:
            continue
        p, e = L.pts[i], L.e[i]
        up = e > 3.0
        k = 0
        while k < len(p):
            if not up[k]:
                k += 1; continue
            m = k
            while m + 1 < len(p) and up[m + 1]:
                m += 1
            if m > k:
                run = shapely.LineString(p[k:m + 1])
                if run.length > 60:
                    hit = [u for u in utree.query(run, predicate="intersects")
                           if not (u < n and (u == i or L.raised[u] and _same_height(L, i, u, run)))]
                    if not hit:
                        issue("no_cross", i, p[(k + m) // 2], run.length, f"{run.length:.0f} m raised over nothing")
            k = m + 1

    # (6) mesh against the road file
    if glb_src is not None:
        byt = defaultdict(list)
        for i in core:
            if L.raised[i]:
                byt[L.tile[i]].append(i)
        for t, ids in byt.items():
            g = glb_src.glb(*t)
            if g is None:
                continue
            verts = glb_roads(g)
            if verts is None or len(verts) == 0:
                continue
            ox, oz = geo.tile_origin(*t)
            vt = STRtree(shapely.points(verts[:, [0, 2]]))
            worst = {}
            for i in ids:
                y0 = 0.05 + 0.012 * _RANK.get(L.cls[i], 1)
                for pk, hk in zip(L.pts[i], L.e[i]):
                    if hk < 0.5:
                        continue
                    loc = pk - [ox, oz]
                    near = vt.query(shapely.Point(loc), predicate="dwithin", distance=L.w[i] / 2 + 1.0)
                    if len(near) == 0:
                        worst[i] = max(worst.get(i, (0, None))[0], 99), loc + [ox, oz]
                        continue
                    diff = np.abs(verts[near, 1] - (y0 + hk)).min()
                    if diff > worst.get(i, (0, None))[0]:
                        worst[i] = (float(diff), pk)
            for i, (diff, pk) in worst.items():
                if diff > 0.3:
                    issue("mesh", i, pk, diff, f"mesh road surface {diff:.1f} m off the road file's deck height"
                          if diff < 99 else "no road mesh at a deck point")
    return issues, max_grade


_RANK = {"track": 0, "service": 1, "unknown": 1, "living_street": 2, "residential": 2, "unclassified": 3,
         "tertiary": 4, "secondary": 5, "primary": 6, "trunk": 7, "motorway": 8}


def _same_height(L, i, u, run):
    """Another deck alongside (a parallel carriageway or a merging slip) at about the same height is not
    something passing under."""
    q = L.pts[u]
    d = np.array([run.distance(shapely.Point(x)) for x in q])
    near = d < 2.0
    if not near.any():
        return False
    return L.e[u][near].min() > 2.0


def glb_roads(data):
    """Tile-local (x east, y up, z north) vertices of the 'roads' primitive of a quantized tile glb."""
    js_len, _ = struct.unpack_from("<II", data, 12)
    g = json.loads(data[20:20 + js_len])
    off = 20 + js_len
    bl, _ = struct.unpack_from("<II", data, off)
    binary = data[off + 8: off + 8 + bl]
    node = g["nodes"][0]
    sc = np.array(node.get("scale", [1, 1, 1])); tr = np.array(node.get("translation", [0, 0, 0]))
    out = []
    for prim in g["meshes"][node["mesh"]]["primitives"]:
        if g["materials"][prim["material"]]["name"] != "roads":
            continue
        a = g["accessors"][prim["attributes"]["POSITION"]]
        v = g["bufferViews"][a["bufferView"]]
        raw = np.frombuffer(binary, dtype=np.int16 if a["componentType"] == 5122 else np.float32,
                            count=a["count"] * (4 if a["componentType"] == 5122 else 3),
                            offset=v.get("byteOffset", 0) + a.get("byteOffset", 0))
        pos = raw.reshape(a["count"], -1)[:, :3].astype(float) * sc + tr
        pos[:, 0] *= -1
        out.append(pos)
    return np.concatenate(out) if out else None


STRONG_ROADS = {"motorway", "trunk", "primary", "secondary"}


def river_crossings(cache, bbox):
    """Unbridged river/canal crossings in the area from bridge_candidates.parquet: [(issue dict, strong)]."""
    import pyarrow.parquet as pq
    p = Path(cache) / "bridge_candidates.parquet"
    if not p.exists():
        return []
    t = pq.read_table(p, columns=["segment_id", "road_class", "water_class", "lon", "lat"]).to_pylist()
    out = []
    for r in t:
        if not (bbox[0] <= r["lon"] <= bbox[2] and bbox[1] <= r["lat"] <= bbox[3]):
            continue
        if r["water_class"] not in ("river", "canal", "tidal_channel"):
            continue
        tx, ty = geo.tile_of(r["lon"], r["lat"])
        strong = r["road_class"] in STRONG_ROADS
        out.append({"kind": "river", "tile": f"{tx}/{ty}", "line": -1, "name": "", "cls": r["road_class"],
                    "at": f"{r['lat']:.5f},{r['lon']:.5f}", "value": 1.0 if strong else 0.0,
                    "msg": f"{r['road_class']} crosses a {r['water_class']} at ground level, no bridge mapped"
                           + (" (strong)" if strong else ""), "segment": r["segment_id"]})
    return out


def water_lines(cache, bbox):
    """Water outlines in world metres, for the over-nothing check."""
    from .build import _read, _proj
    p = Path(cache) / "water.parquet"
    if not p.exists():
        return None
    t = _read(p, (bbox[0] - .01, bbox[1] - .01, bbox[2] + .01, bbox[3] + .01))
    return shapely.transform(shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)), _proj)


# ------------------------------------------------------------------------------------------- report

def report(issues, max_grade, L, title, worst=30):
    out = io.StringIO()
    n_dec = sum(1 for i in range(len(L.pts)) if L.raised[i] and L.tile[i] in L.core)
    c = Counter(x["kind"] for x in issues)
    print(f"== {title}: {len(L.core)} tiles, {n_dec} raised lines", file=out)
    print("   " + "  ".join(f"{k}={c.get(k, 0)}" for k in ("grade", "dangling", "seam", "clearance", "no_cross", "mesh")), file=out)
    riv = [x for x in issues if x["kind"] == "river"]
    if riv:
        strong = [x for x in riv if x["value"] > 0]
        print(f"   unbridged river/canal crossings (report only): {len(riv)}, strong (motorway-secondary): {len(strong)}", file=out)
        for x in strong[:15]:
            print(f"   river     {x['tile']:12s} {x['at']:20s} {x['msg']}", file=out)
    if max_grade:
        g = np.array(list(max_grade.values())) * 100
        bins = [0, 5, 7, 8, 10, 12, 15, 25, 50, 1000]
        h = np.histogram(g, bins)[0]
        print("   max grade per raised line: " + "  ".join(f"{bins[k]}-{bins[k + 1] if bins[k+1] < 1000 else ''}%:{h[k]}"
                                                    for k in range(len(h))), file=out)
    issues = [x for x in issues if x["kind"] != "river"]
    sev = {"dangling": 3, "seam": 3, "clearance": 2, "grade": 1, "mesh": 1, "no_cross": 0}

    def score(x):
        v = x["value"]
        if x["kind"] == "grade":
            return v * 10
        if x["kind"] in ("dangling", "seam"):
            return 5 + v
        if x["kind"] == "clearance":
            return 5 + (CLEAR_MIN - v)
        return v / 100
    top = sorted(issues, key=lambda x: (-sev[x["kind"]], -score(x)))[:worst]
    for x in top:
        print(f"   {x['kind']:9s} {x['tile']:12s} {x['at']:20s} {(x['name'] or x['cls'] or '')[:28]:28s} {x['msg']}", file=out)
    return out.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", required=True)
    ap.add_argument("--dir")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--live-cache", default="/tmp/posterity_live_cache")
    ap.add_argument("--cache", help="map data cache (water outlines for the over-nothing check)")
    ap.add_argument("--glb", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--title")
    ap.add_argument("--worst", type=int, default=30)
    a = ap.parse_args(argv)
    bbox = [float(v) for v in a.bbox.split(",")]
    src = Live(a.live_cache) if a.live else Local(a.dir)
    L = load(src, bbox)
    water = water_lines(a.cache, bbox) if a.cache else None
    issues, mg = check(L, water, src if a.glb else None)
    if a.cache:
        issues += river_crossings(a.cache, bbox)
    print(report(issues, mg, L, a.title or ("live" if a.live else a.dir), a.worst))
    if a.json:
        Path(a.json).write_text(json.dumps({"issues": issues, "max_grade": [round(v, 3) for v in mg.values()]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
