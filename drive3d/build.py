"""Turn fetched OSM data into streamed 3D tiles (one .glb + one traffic .json per zoom-15 tile).

Usage:
  python -m drive3d.build --area madalla-zuma --out ../../testdrive/unity-project/Assets/StreamingAssets/world
  python -m drive3d.build --cache .cache/nigeria --bbox 2.6,4.2,14.75,13.95 --out /data/world --workers 8

Output layout (the same on disk, in StreamingAssets and in the Cloudflare R2 bucket):
  tiles/15/{x}/{y}.glb.gz  (gzipped glTF) ground, roads with paint, buildings, water
  roads/15/{x}/{y}.json    drivable road lines for traffic, in tile-local metres
  index/{name}.json        list of tiles built for an area (the whole-country build has no list: a
                           missing tile simply means empty savanna)
"""
from __future__ import annotations
import argparse, gzip, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import shapely
import shapely.affinity
import shapely.ops
from shapely import STRtree
from shapely.geometry import box as sbox

from . import archetypes as A
from . import decks as DK, furniture as FU, geo, ghsl as GH, grid3 as G3, meshes as M, props as PR, style as S
from .glb import Part, write_glb, vertex_normals

HERE = Path(__file__).resolve().parent.parent


def _proj(coords: np.ndarray) -> np.ndarray:
    lon = np.radians(coords[:, 0]); lat = np.radians(coords[:, 1])
    x = geo.R * lon * geo.K
    z = geo.R * np.log(np.tan(np.pi / 4 + lat / 2)) * geo.K
    return np.column_stack([x, z])


def _read(path: Path, bbox=None):
    """Whole file for a test area; only rows touching bbox for country-size caches."""
    if bbox is None:
        return pq.read_table(path)
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    # Country builds sort buildings by zoom-10 block once (nigeria.py --partition): read only the
    # blocks the box touches instead of scanning the whole national file.
    split = path.with_name(path.stem + "_by_block")
    if split.is_dir():
        x0b, y1b = geo.tile_of(bbox[0], bbox[1], 10)
        x1b, y0b = geo.tile_of(bbox[2], bbox[3], 10)
        files = [str(f) for x in range(x0b, x1b + 1) for y in range(y0b, y1b + 1)
                 for f in sorted((split / f"{x}_{y}").glob("*.parquet"))]
        if not files:
            return pq.read_schema(path).empty_table()
        path = files
    d = ds.dataset(path, format="parquet")
    if "bbox" not in d.schema.names:
        return d.to_table()
    x0, y0, x1, y1 = bbox
    f = ((pc.field("bbox", "xmax") >= x0) & (pc.field("bbox", "xmin") <= x1) &
         (pc.field("bbox", "ymax") >= y0) & (pc.field("bbox", "ymin") <= y1))
    return d.to_table(filter=f)


def _attach_places(cache: Path, bbox, buildings):
    """Mark buildings that are a named church, mosque, school, market, hospital or fuel station
    (Overture places, places.parquet). Sets buildings["kind"] and ["pname"]; None where unmatched."""
    n = len(buildings["geom"])
    buildings["kind"] = np.array([None] * n, dtype=object)
    buildings["pname"] = np.array([None] * n, dtype=object)
    buildings["ov"] = None     # every Overture place of the load (points, names), for grid3 de-duplication
    path = cache / "places.parquet"
    if not path.exists() or n == 0:
        return
    t = _read(path, bbox)
    if t.num_rows == 0:
        return
    names, cats = t.column("name").to_pylist(), t.column("category").to_pylist()
    buildings["ov"] = (shapely.transform(shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)), _proj),
                       names)
    kinds = [A.classify(nm, c) for nm, c in zip(names, cats)]
    keep = [i for i, k in enumerate(kinds) if k]
    if not keep:
        return
    pts = shapely.transform(shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)[keep]), _proj)
    tree = STRtree(buildings["geom"])
    hit_place, hit_bld = tree.query(pts, predicate="within")
    taken = {}
    for pi, bi in zip(hit_place, hit_bld):
        taken.setdefault(int(pi), int(bi))
    rest = [i for i in range(len(keep)) if i not in taken]
    if rest:
        rp, rb = tree.query_nearest(pts[rest], max_distance=A.MATCH_M, all_matches=False)
        for pi, bi in zip(rp, rb):
            taken.setdefault(rest[int(pi)], int(bi))
    for pi, bi in taken.items():
        if buildings["kind"][bi] is None:
            k = keep[pi]
            buildings["kind"][bi] = kinds[k]
            # Filling stations carry an invented brand, never the real company's name (grid3.brand).
            buildings["pname"][bi] = G3.brand(buildings["id"][bi])[0] if kinds[k] == "fuel" else names[k]


def _attach_grid3(cache: Path, bbox, buildings):
    """GRID3 facilities (grid3.parquet, grid3.py): a point on a building Overture left plain gives it the kind and
    name (drawn as that kind, labelled over its roof); a point that is the same place as an Overture place (similar
    name within 120 m, or a filling station within 80 m of a fuel building) adds nothing. The rest stay free
    points: a name label where they stand, and a whole forecourt for a filling station (build_tile).
    Sets buildings["g3"]: dict of arrays pts, kind, name, sub, id, bld (building index or -1), dup (bool)."""
    buildings["g3"] = None
    t = G3.read(cache, bbox, G3.FACILITY_KINDS)
    if t is None or t.num_rows == 0:
        return
    kind = np.array(t.column("kind").to_pylist(), dtype=object)
    name = np.array(t.column("name").to_pylist(), dtype=object)
    gid = np.array(t.column("id").to_pylist(), dtype=object)
    sub = np.array(t.column("sub").to_pylist(), dtype=object)
    lon, lat = t.column("lon").to_numpy(), t.column("lat").to_numpy()
    pts = shapely.points(_proj(np.column_stack([lon, lat])))
    m = len(pts)
    bld = np.full(m, -1, dtype=np.int64)
    dup = np.zeros(m, dtype=bool)
    nb = len(buildings["geom"])
    for k in range(m):
        if kind[k] == "fuel":
            name[k] = G3.brand(gid[k])[0]
    # Same place as an Overture place: similar name within 120 m.
    ov = buildings.get("ov")
    if ov is not None and len(ov[0]):
        otree = STRtree(ov[0])
        hp, ho = otree.query(pts, predicate="dwithin", distance=120.0)
        for k, o in zip(hp, ho):
            if not dup[k] and kind[k] != "fuel" and name[k] and G3.similar(name[k], ov[1][o]):
                dup[k] = True
    if nb:
        tree = STRtree(buildings["geom"])
        # Stable order (priority of kind, then GRID3 id): two points wanting one building resolve the same way in
        # every chunk of a country build.
        order = sorted(range(m), key=lambda k: (G3.PRIORITY.get(kind[k], 99), gid[k] or "", float(lon[k]), float(lat[k])))
        within = {}
        for k, b in zip(*tree.query(pts, predicate="within")):
            within.setdefault(int(k), int(b))
        for k in order:
            if dup[k]:
                continue
            if kind[k] == "fuel":
                near = tree.query(pts[k], predicate="dwithin", distance=80.0)
                if any(buildings["kind"][b] == "fuel" for b in near):
                    dup[k] = True        # already a filling station there (Overture)
                    continue
            b = within.get(k)
            if b is None:
                hit = tree.query_nearest(pts[k], max_distance=A.MATCH_M, all_matches=False)
                b = int(hit[0]) if len(hit) else None
            if b is None or buildings["kind"][b] is not None:
                continue
            if kind[k] == "fuel" and buildings["geom"][b].area > 400.0:
                continue     # a filling station's kiosk is small: a big hall beside the point is something else
            buildings["kind"][b] = kind[k]
            buildings["pname"][b] = name[k]
            bld[k] = b
    buildings["g3"] = {"pts": pts, "kind": kind, "name": name, "sub": sub, "id": gid, "bld": bld, "dup": dup}


def load(cache: Path, bbox=None):
    t0 = time.time()
    b = _read(cache / "buildings.parquet", bbox)
    keep = np.array([not (u is True) for u in b.column("is_underground").to_pylist()])
    bg = shapely.transform(shapely.from_wkb(b.column("geometry").to_numpy(zero_copy_only=False)), _proj)
    buildings = {
        "geom": bg[keep],
        "id": np.array(b.column("id").to_pylist(), dtype=object)[keep],
        "height": np.array([v or 0 for v in b.column("height").to_pylist()], dtype=float)[keep],
        "floors": np.array([v or 0 for v in b.column("num_floors").to_pylist()], dtype=float)[keep],
        "cls": np.array(b.column("class").to_pylist(), dtype=object)[keep],
    }
    s = _read(cache / "segments.parquet", bbox)
    sg = shapely.transform(shapely.from_wkb(s.column("geometry").to_numpy(zero_copy_only=False)), _proj)
    oneway, surface, link, bridge = [], [], [], []
    for ar, rs, fl in zip(s.column("access_restrictions").to_pylist(), s.column("road_surface").to_pylist(),
                          s.column("road_flags").to_pylist()):
        ow = 0
        for r in ar or []:
            w = r.get("when") or {}
            if r.get("access_type") == "denied" and r.get("between") is None and not w.get("mode") \
                    and not w.get("using") and not w.get("vehicle"):
                ow = 1 if w.get("heading") == "backward" else (-1 if w.get("heading") == "forward" else ow)
        oneway.append(ow)
        surf = None
        for r in rs or []:
            if r.get("between") is None or (r["between"][1] - r["between"][0]) > 0.5:
                surf = r.get("value")
        surface.append(surf)
        link.append(any("is_link" in (f.get("values") or []) for f in fl or []))
        bridge.append([tuple(f.get("between") or (0., 1.)) for f in fl or [] if "is_bridge" in (f.get("values") or [])])
    segments = {"levels": s.column("level_rules").to_pylist(), "geom": sg, "id": np.array(s.column("id").to_pylist(), dtype=object),
                "cls": np.array([c or "unknown" for c in s.column("class").to_pylist()], dtype=object),
                "oneway": np.array(oneway), "surface": np.array(surface, dtype=object), "link": np.array(link),
                "bridge": bridge,
                # Overture connectors (shared nodes): [(id, fraction along)], to join ways into one network for
                # deck heights (decks.py)
                "conn": [[(c["connector_id"], float(c.get("at") or 0.0)) for c in (cs or [])]
                         for cs in s.column("connectors").to_pylist()] if "connectors" in s.column_names
                        else [[] for _ in range(len(sg))]}
    # Street names (segment_names.parquet, fetch.fetch_road_names): id -> primary name, for signs and the HUD.
    names_path = cache / "segment_names.parquet"
    if names_path.exists():
        nt = pq.read_table(names_path, columns=["id", "name"])
        lookup = dict(zip(nt.column("id").to_pylist(), nt.column("name").to_pylist()))
        segments["name"] = np.array([lookup.get(i) for i in segments["id"]], dtype=object)
    else:
        segments["name"] = np.array([None] * len(segments["id"]), dtype=object)
    _road_widths(cache, bbox, segments)
    _add_missing_roads(cache, bbox, segments, buildings)
    _attach_places(cache, bbox, buildings)
    _attach_grid3(cache, bbox, buildings)
    rp = cache / "rail.parquet"
    if rp.exists():
        r = _read(rp, bbox)
        segments["rail"] = {
            "geom": shapely.transform(shapely.from_wkb(r.column("geometry").to_numpy(zero_copy_only=False)), _proj),
            "cls": np.array([c or "unknown" for c in r.column("class").to_pylist()], dtype=object),
            "levels": r.column("level_rules").to_pylist()}
    else:
        segments["rail"] = {"geom": np.array([], dtype=object), "cls": np.array([], dtype=object), "levels": []}
    w = _read(cache / "water.parquet", bbox)
    wg = shapely.transform(shapely.from_wkb(w.column("geometry").to_numpy(zero_copy_only=False)), _proj)
    poly = shapely.get_type_id(wg) >= 3
    water = {"geom": wg[poly]}
    if bbox is None:
        print(f"loaded {len(buildings['geom']):,} buildings, {len(sg):,} roads, {poly.sum()} water in {time.time()-t0:.0f}s")
    return buildings, segments, water


# ------------------------------------------------------------------------------------------------ tile

def _rings(poly, ox, oz):
    rings = [M.clean_ring(np.asarray(poly.exterior.coords) - [ox, oz])]
    if M.ring_area(rings[0]) < 0:
        rings[0] = rings[0][::-1]
    for h in poly.interiors:
        r = M.clean_ring(np.asarray(h.coords) - [ox, oz])
        if len(r) >= 3:
            rings.append(r if M.ring_area(r) < 0 else r[::-1])
    return rings


def _polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if g.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [p for p in g.geoms if p.geom_type == "Polygon"]
    return []


def _lines(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    if g.geom_type in ("MultiLineString", "GeometryCollection"):
        return [p for p in g.geoms if p.geom_type == "LineString"]
    return []


def deck_spans(line, rules):
    """Normalised Overture level intervals. Level denotes order, not measured height."""
    result = []
    for rule in rules or []:
        lo, hi = rule.get("between") or [0., 1.]
        v = rule.get("value") or 0
        if v > 0 and (hi-lo)*line.length >= 50:
            # level 2 and up: a flyover over a flyover (stacked interchanges) stands one deck higher
            result.append((lo*line.length,hi*line.length) if v == 1 else (lo*line.length,hi*line.length,None,min(v,3)))
    return result


def short_spans(line, rules):
    """Raised intervals shorter than a deck (under 50 m): short bridges over a creek, a rail line or a road."""
    out = []
    for rule in rules or []:
        lo, hi = rule.get("between") or [0., 1.]
        if (rule.get("value") or 0) > 0 and 3 <= (hi - lo) * line.length < 50:
            out.append((lo * line.length, hi * line.length))
    return out


def build_tile(tx, ty, B, Sg, W, trees, out: Path, stats: dict):
    ox, oz = geo.tile_origin(tx, ty)
    lon0, lat0, lon1, lat1 = geo.tile_bounds(tx, ty)
    x1, z1 = geo.project(lon1, lat1)
    tbox = sbox(ox, oz, x1, z1)
    w, d = x1 - ox, z1 - oz

    ground = Part("ground", roughness=1.0)
    roads = Part("roads", roughness=0.9)
    paint = Part("paint", roughness=0.8)
    kerbs = Part("kerbs")
    walls = Part("facades")
    roofs = Part("roofs", roughness=0.7)
    water = Part("water", roughness=0.2)
    walks = Part("walks", roughness=0.9)
    props = Part("props")
    PR.LAMPS.clear()
    PR.SPOTS.clear()
    A.FORECOURTS.clear()
    A.SOLIDS.clear()

    # Ground, with the rail cuttings under road bridges left open (see _rail_profile).
    cut = _rail_cuttings(tbox, Sg, trees)
    if cut is None:
        pos, idx = M.quad(0, 0, w, d, 0.0)
        ground.add(pos, idx, S.GROUND)
    else:
        for gp in _polys(tbox.difference(cut)):
            try:
                ground.add(*M.flat_polygon(_rings(gp, ox, oz), 0.0), S.GROUND)
            except Exception:
                pass

    # ---- water
    for i in trees["water"].query(tbox):
        for p in _polys(W["geom"][i].intersection(tbox)):
            try:
                pos, idx = M.flat_polygon(_rings(p, ox, oz), 0.02)
                water.add(pos, idx, S.WATER)
            except Exception:
                pass

    # ---- roads
    traffic = []
    joins = {j: np.array(sorted(v)) for j, v in Sg.get("joins", {}).items() if v}
    ox_oz = np.array([ox, oz])
    cut_at = {}     # traffic line -> point indices where it is split (a road detection joins it there)
    piers = []    # flyover pillar footprints, solid for cars on the ground
    for i in trees["roads"].query(tbox):
        cls = Sg["cls"][i]
        if cls not in S.DRIVABLE:
            continue
        ow = int(Sg["oneway"][i])
        width, lanes = float(Sg["width"][i]), int(Sg["lanes"][i])
        if Sg["link"][i]:
            width, lanes = min(width, 5.0), 1
        y = S.road_y(cls)
        unpaved = Sg["surface"][i] in ("unpaved", "dirt", "gravel", "ground", "earth", "sand", "compacted")
        colour = S.LATERITE if (unpaved or cls == "track") else (S.ASPHALT if S.RANK.get(cls, 0) >= 4 else S.ASPHALT_WORN)
        if not unpaved and cls in PR.FURNISHED and not Sg["link"][i]:
            PR.furnish(i, Sg["geom"][i], width, bool(ow), ox, oz, tbox, B, Sg, trees, props, walks)
        elif not unpaved and cls in PR.LIT_ONLY and not Sg["link"][i] and i not in Sg.get("decked", ()) and not ("src" in Sg and Sg["src"][i] == "msr"):
            PR.light_street(i, Sg["geom"][i], width, ox, oz, tbox, B, Sg, trees, props)
        full = Sg["geom"][i]
        # Every raised road gets its deck (Hydra, 2026-12-16: "several bridges and interchanges are missing from
        # the game map ... the entire nigeria"). Heights come from the whole network (decks.py): a way with no
        # bridge tag of its own carries a ramp where it leads onto a flyover.
        net = _G["net"]
        deck_spans(full, Sg["levels"][i])        # (kept as the per-road hook of terrain_build.py)
        deck = net.has_deck(i)
        short = short_spans(full, Sg["levels"][i])
        # Bridges tagged without a level (creeks, culverts): level, with parapets.
        if not Sg["levels"][i]:
            short += [(lo * full.length, hi * full.length) for lo, hi in Sg["bridge"][i] if (hi - lo) * full.length >= 3]
        # A short bridge stays a flat bridge with parapets unless it is part of a raised deck.
        flat_bridges = [sp for sp in short
                        if not deck or net.height(i, np.linspace(sp[0], sp[1], 5)).max() < 0.3]
        for ln in _lines(full.intersection(tbox)):
            if deck:
                ln = shapely.segmentize(ln, 6.0)
            first = {part:len(part.pos) for part in (roads,paint,kerbs)}
            pts = np.asarray(ln.coords)[:, :2] - [ox, oz]
            # Drop points under 1 cm apart, as M.ribbon does, so per-point deck heights line up with the
            # ribbon's points (central Lagos, 2026-12-17: "shapes (58,) (59,)" stopped the whole block).
            pts = pts[np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.01])]
            if len(pts) < 2:
                continue
            if ow == -1:
                pts = pts[::-1]
            r = M.ribbon(pts, width, y)
            if r is None:
                continue
            roads.add(*r, colour)
            stats["road_m"] += ln.length
            traffic.append({"c": cls, "o": 1 if ow else 0, "l": lanes, "w": round(width, 1),
                            "p": np.round(pts, 1).tolist()})
            if i in joins:
                cut_at[len(traffic) - 1] = [k for k in range(1, len(pts) - 1)
                                            if np.min(np.hypot(*(joins[i] - ox_oz - pts[k]).T)) < 0.005]
            if Sg["name"][i]:
                traffic[-1]["n"] = Sg["name"][i]   # street name
            if not (unpaved or cls in ("track", "service", "residential", "living_street", "unclassified")):
                py = y + 0.012
                if ow:
                    # Dual carriageway: solid yellow line by the median (left), white edge line (right),
                    # dashed white lane lines between lanes, and a concrete kerb along the median.
                    lane_w = width / max(lanes, 1)
                    for (o, c) in ((-width / 2 + 0.35, S.YELLOW_PAINT), (width / 2 - 0.35, S.WHITE_PAINT)):
                        r2 = M.ribbon(pts, 0.15, py, o)
                        if r2: paint.add(*r2, c)
                    for k in range(1, lanes):
                        r2 = M.dashes(pts, 0.14, py, offset=-width / 2 + k * lane_w)
                        if r2: paint.add(*r2, S.WHITE_PAINT)
                    if cls in ("motorway", "trunk") and not Sg["link"][i]:
                        for run in _kerb_runs(i, pts, width, ox, oz, Sg, trees):
                            kb = _kerb(run, -width / 2 - 0.3, y)
                            if kb: kerbs.add(*kb, S.KERB)
                else:
                    r2 = M.dashes(pts, 0.14, py)
                    if r2: paint.add(*r2, S.WHITE_PAINT)

            if deck:
                def lift(xz):
                    return net.height_at_points(i, xz + [ox, oz])
                heights = lift(pts)
                if heights.max() < .01:
                    if flat_bridges:
                        _bridge_parapets(pts, full, flat_bridges, width, y, ox, oz, props, i, Sg, trees)
                    continue
                traffic[-1]["e"] = np.round(heights, 3).tolist()
                # Keep lane paint and the kerb on the same profile as the driving surface.
                for part, start in first.items():
                    for k in range(start,len(part.pos)):
                        pos = part.pos[k]
                        pos[:,1] += lift(pos[:,::2])
                        part.nrm[k] = vertex_normals(pos,part.idx[k]-part.idx[k].min())
                # A concrete fascia to each side. The asphalt hides the upper seam.
                edge = M.ribbon(pts, width, y)[0]
                for side in (0,1):
                    top = edge[side::2].copy()
                    top[:,1] += heights
                    lower = top.copy()
                    lower[:,1] -= np.minimum(heights,.8)
                    ribbon = np.vstack((top,lower))
                    count = len(top)
                    ix = np.arange(count-1)
                    faces = np.vstack((np.stack((ix,ix+1,ix+count),1),
                                       np.stack((ix+1,ix+1+count,ix+count),1)))
                    if side:
                        faces = faces[:,::-1]
                    props.add(ribbon,faces,(.31,.30,.27))
                _deck_furniture(pts, heights, width, y, i, ox, oz, Sg, trees, props, piers)
            if flat_bridges:
                _bridge_parapets(pts, full, flat_bridges, width, y, ox, oz, props, i, Sg, trees)

    if cut_at:
        traffic = _split_lines(traffic, cut_at)

    # ---- railways: ballast bed, sleepers and two rails on every line; lines go to the road file for trains
    rail_solid = []
    rails_out = _rails(tbox, ox, oz, Sg, trees, roads, props, ground, rail_solid)

    # ---- street furniture: power lines, road signs, km posts, billboards, footbridges (furniture.py)
    furn = FU.furnish_tile(tbox, ox, oz, B, Sg, trees, props, _G.get("cache"), _G.get("bbox"), PR.SPOTS)
    stats["furn_tris"] = stats.get("furn_tris", 0) + furn["tris"]
    for k, v in furn["n"].items():
        stats.setdefault("furn", {})[k] = stats.setdefault("furn", {}).get(k, 0) + v
    rail_solid += furn["solid"]

    # ---- buildings (each building belongs to the tile holding its centre)
    # Footprints for the game's building collisions (car and camera), in the road file. A building that
    # overlaps a drivable carriageway (map error) stays solid-looking but gets no collision, so the
    # car can never be trapped on a real road.
    solid = list(piers) + rail_solid
    roof_h = {}   # building index -> height drawn, for name labels on top
    places = []   # named real places on this tile: [kind, name, x, z] in tile metres (signs, mission pins)
    for i in trees["buildings"].query(tbox, predicate="contains"):
        if B.get("kind") is not None and B["kind"][i]:
            c = shapely.centroid(B["geom"][i])
            places.append([B["kind"][i], B["pname"][i], round(c.x - ox, 1), round(c.y - oz, 1)])
        for p in _polys(B["geom"][i]):
            # A footprint over a drivable carriageway is a map error (or a wall mapped as a building): draw
            # nothing, so the street stays open (Hydra, 2026-12-16: "There are still fences on the road").
            if _blocks_road(p, Sg, trees):
                p = _clear_of_carriageways(p, Sg, trees)
                if p is None:
                    stats["on_road"] = stats.get("on_road", 0) + 1
                    continue
                stats["trimmed"] = stats.get("trimmed", 0) + 1
            try:
                fp = _building(p, B, i, ox, oz, walls, roofs, Sg, trees, props)
                stats["buildings"] += 1
            except Exception:
                stats["bad"] += 1
                continue
            if fp is None:
                continue
            ring, h = fp
            roof_h[i] = max(roof_h.get(i, 0.0), float(h))
            ring = np.asarray(ring)[:, :2]
            simple = shapely.simplify(shapely.Polygon(ring), 0.25)
            if simple.is_empty or simple.geom_type != "Polygon":
                continue
            pts = np.asarray(simple.exterior.coords)[:-1]
            if len(pts) < 3:
                continue
            solid.append([round(float(h), 1), np.round(pts, 1).ravel().tolist()])

    # ---- GRID3 points not on a drawn building: filling stations get a whole forecourt; all keep their names
    _G["roof_h"] = roof_h
    free = _grid3_free(tbox, ox, oz, B, Sg, trees, props, places, stats)
    solid += A.SOLIDS

    parts = [ground, water, walks, roads, paint, kerbs, walls, roofs, props]
    tdir = out / "tiles" / str(geo.ZOOM) / str(tx)
    tdir.mkdir(parents=True, exist_ok=True)
    raw = tdir / f"{ty}.glb"
    write_glb(raw, parts, extras={"tile": [geo.ZOOM, tx, ty], "origin": [ox, oz]})
    # Stored gzipped: 3-5x smaller to download; the game unzips before loading.
    data = raw.read_bytes()
    raw.unlink()
    with gzip.open(tdir / f"{ty}.glb.gz", "wb", compresslevel=9) as f:
        f.write(data)
    size = (tdir / f"{ty}.glb.gz").stat().st_size
    rdir = out / "roads" / str(geo.ZOOM) / str(tx)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{ty}.json").write_text(json.dumps({"tile": [geo.ZOOM, tx, ty], "lines": traffic, "b": solid, "pl": places, "lp": PR.LAMPS, "rl": rails_out,
                                                   "sg": furn["sg"], "bb": furn["bb"],
                                                   "nm": _name_labels(tbox, ox, oz, B, trees, roof_h, free),
                                                   "fs": list(A.FORECOURTS), "st": _settlements(tbox, ox, oz)},
                                                  separators=(",", ":")))
    stats["bytes"] += size
    stats["tris"] += sum(sum(len(i) for i in p.idx) for p in parts)


def _split_lines(traffic, cut_at):
    """Road-file lines split at the given point indices (the pieces share the split point), so the game joins
    the roads that meet there."""
    out = []
    for n, ln in enumerate(traffic):
        ks = cut_at.get(n)
        if not ks:
            out.append(ln)
            continue
        bounds = [0] + ks + [len(ln["p"]) - 1]
        for a, b in zip(bounds[:-1], bounds[1:]):
            piece = dict(ln)
            piece["p"] = ln["p"][a:b + 1]
            if "e" in ln:
                piece["e"] = ln["e"][a:b + 1]
            out.append(piece)
    return out


def _front(poly, ox, oz, Sg, trees):
    """Unit (x, z) vector in tile-local axes from the footprint toward its nearest road, or None."""
    j = trees["roads"].query_nearest(poly, max_distance=80.0)
    if len(j) == 0:
        return None
    from shapely import ops
    a, b = ops.nearest_points(poly, Sg["geom"][int(j[0])])
    v = np.array([b.x - a.x, b.y - a.y])
    n = np.linalg.norm(v)
    if n < 1e-6:
        c = poly.centroid; v = np.array([b.x - c.x, b.y - c.y]); n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


RAIL_H, RAIL_T = 0.9, 0.3           # concrete safety barrier on each deck edge (m)
PIER_EVERY, PIER_MIN_H = 24.0, 3.0  # pillar spacing along a deck, and the deck height that needs one
CONCRETE, BARRIER = (.50, .49, .46), (.66, .65, .62)


def _strip(m, lo, hi, want):
    """Quads between two polylines (N,3) as one strip, faces turned toward `want` (per segment or one)."""
    n = len(lo)
    pos = np.vstack((lo, hi))
    ix = np.arange(n - 1)
    f = np.vstack((np.stack((ix, ix + 1, ix + n), 1), np.stack((ix + 1, ix + 1 + n, ix + n), 1)))
    w = np.asarray(want, dtype=float)
    if w.ndim == 2:
        w = np.vstack((w, w))
    m.add(pos, M.orient(pos, f, w), m._col)


def _bridge_parapets(pts, full, spans, width, y, ox, oz, props, i=None, Sg=None, trees=None):
    """Concrete parapets along a short level bridge (a creek or culvert crossing), so it reads as a bridge.
    Left open wherever another road joins or crosses (Hydra, 2026-12-17: "There's an exit blocked by a
    culvert": a slip road met the expressway on a tagged culvert and the parapet ran across it)."""
    st = shapely.line_locate_point(full, shapely.points(pts + [ox, oz]))
    others = []
    if Sg is not None and trees is not None:
        for j in trees["roads"].query(full.buffer(width + 30), predicate="intersects"):
            if j != i and Sg["cls"][j] in S.DRIVABLE:
                others.append(Sg["geom"][j].buffer(10.0))   # the joining road's half-width plus a car's length
    gap = shapely.union_all(others) if others else None
    for a, b in spans:
        keep = (st >= a - 1) & (st <= b + 1)
        if keep.sum() < 2:
            continue
        sub = pts[keep]
        for off in (-(width / 2 + RAIL_T / 2), width / 2 + RAIL_T / 2):
            # The parapet's own line, cut into runs that stay clear of every joining road.
            n = np.asarray(sub, dtype=np.float64)[:, :2]
            d = np.diff(n, axis=0); d = np.vstack([d, d[-1:]]); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
            side_pts = n + np.stack([d[:, 1], -d[:, 0]], 1) * off
            clear = np.ones(len(sub), bool) if gap is None else ~shapely.intersects(gap, shapely.points(side_pts + [ox, oz]))
            runs, cur = [], []
            for k, c in enumerate(clear):
                if c: cur.append(k)
                elif cur: runs.append(cur); cur = []
            if cur: runs.append(cur)
            for run in runs:
              if len(run) < 2:
                continue
              for part in (M.ribbon(sub[run], RAIL_T, y + RAIL_H, off),):
                if part is None:
                    continue
                top, idx = part
                n = len(top) // 2
                base = top.copy(); base[:, 1] = y - 0.4
                pos = np.concatenate([top, base])
                sides = []
                for k in range(n - 1):
                    for e0, e1 in ((2 * k, 2 * k + 2), (2 * k + 1, 2 * k + 3)):
                        sides += [[e0, e1, e1 + len(top)], [e0, e1 + len(top), e0 + len(top)]]
                faces = np.vstack([idx, np.array(sides)]) if sides else idx
                props.add(pos, np.vstack([faces, faces[:, ::-1]]), BARRIER)


def _elevated(j, Sg):
    return any((r.get("value") or 0) > 0 for r in (Sg["levels"][j] or []))


def _deck_furniture(pts, heights, width, y, i, ox, oz, Sg, trees, props, piers):
    """Barriers along both deck edges and pillars under it (Hydra, 2026-12-16: "the overpass should have
    pillars under and railings on the edges to prevent falling"). The game already stops cars at the deck
    edge; this makes that edge visible and gives the deck something to stand on."""
    m = A.Mesh()
    up = np.array([0.0, 1.0, 0.0])
    rail = RAIL_H * np.clip(heights / 0.5, 0, 1)            # barrier grows in where the ramp leaves the ground
    inner_all = M.ribbon(pts, width, y)[0]
    outer_all = M.ribbon(pts, width + 2 * RAIL_T, y)[0]
    net = _G.get("net")
    # Roads that join the deck at its own height (slip roads, a junction carried up on the ramp): no barrier
    # across them (Hydra, 2026-12-17: "There's an exit blocked by a culvert").
    joins = []
    if net is not None:
        wl = shapely.LineString(pts + [ox, oz])
        for j in trees["roads"].query(wl.buffer(width + 20)):
            if j != i and Sg["cls"][j] in S.DRIVABLE:
                joins.append(j)
    for side in (0, 1):
        inner = inner_all[side::2].copy(); outer = outer_all[side::2].copy()
        inner[:, 1] = y + heights; outer[:, 1] = y + heights
        r_side = rail.copy()
        for j in joins:
            wp = outer[:, ::2] + [ox, oz]
            gj = Sg["geom"][j]
            near = shapely.distance(gj, shapely.points(wp)) < float(Sg["width"][j]) / 2 - 0.2
            if near.any():
                hj = net.height_at_points(j, wp[near])
                gap = np.zeros(len(wp), bool)
                gap[np.nonzero(near)[0][np.abs(hj - heights[near]) < 1.5]] = True
                r_side[gap] = 0.0
        out = (outer - inner)[:-1] + (outer - inner)[1:]
        m._col = BARRIER
        _strip(m, inner, inner + np.outer(r_side, up), -out)                  # road-facing face
        _strip(m, inner + np.outer(r_side, up), outer + np.outer(r_side, up), np.tile(up, (len(out), 1)))   # top
        low = outer.copy(); low[:, 1] -= np.minimum(heights, 0.8)
        _strip(m, low, outer + np.outer(r_side, up), out)                     # outside face, down over the fascia
    # pillars: one column + crossbeam every PIER_EVERY metres where the deck is high enough
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    m._col = CONCRETE
    for st in np.arange(PIER_EVERY / 2, cum[-1], PIER_EVERY):
        k = min(int(np.searchsorted(cum, st)) - 1, len(seg) - 1)
        if k < 0 or seg[k] <= 0:
            continue
        t = (st - cum[k]) / seg[k]
        p = pts[k] + (pts[k + 1] - pts[k]) * t
        h = heights[k] + (heights[k + 1] - heights[k]) * t
        if h < PIER_MIN_H:
            continue
        d = (pts[k + 1] - pts[k]) / seg[k]
        world = shapely.Point(p[0] + ox, p[1] + oz)
        # never stand a pillar in a road that runs underneath
        if any(j != i and Sg["cls"][j] in S.DRIVABLE and Sg["geom"][j].distance(world) < float(Sg["width"][j]) / 2 + 1.5
               and (net is None or net.height_at_points(j, np.array([[world.x, world.y]]))[0] < h - 2.0)
               for j in trees["roads"].query(world.buffer(20.0))):
            continue
        under = y + h - 0.8                                   # deck underside
        yaw = math.atan2(d[1], d[0])
        cw = M.box(p[0], p[1], 1.3, 1.3, under - 0.7, 0.0, yaw)
        for part in cw[:2]:
            if part: m.add(part[0], part[1], CONCRETE)
        beam = M.box(p[0], p[1], 1.5, width * 0.8, 0.7, under - 0.7, yaw)
        for part in beam:
            if part: m.add(part[0], part[1], CONCRETE)
        c, sn = math.cos(yaw), math.sin(yaw)
        ring = [[p[0] + c * a - sn * b, p[1] + sn * a + c * b] for a, b in ((-.65, -.65), (.65, -.65), (.65, .65), (-.65, .65))]
        piers.append([round(float(under), 1), np.round(np.array(ring), 1).ravel().tolist()])
    out = m.arrays()
    if out is not None:
        props.add(out[0], out[1], out[2], normals=out[3])


BALLAST, SLEEPER, STEEL = (.40, .37, .33), (.30, .24, .19), (.55, .55, .57)
# Gauge by Overture rail class (Nigeria: the old Cape-gauge network and the new standard-gauge lines)
GAUGE = {"standard_gauge": 1.435, "narrow_gauge": 1.067, "light_rail": 1.435, "subway": 1.435, "tram": 1.435}
RAIL_Y = 0.06   # ballast top above the ground; rails sit 0.17 m above that


# ---- grade separation for railways (Hydra, 2026-12-16: "the train on this bridge in Port Harcourt is supposed
# to run under the road not on top of it"). Overture tags only the short bridge itself (a road over the line,
# or the line over a road), so drawing the bridge as a hump left trains crossing the road at road level.
# Instead the line dips into a walled cutting under a road bridge and rises onto a viaduct over a road;
# the road keeps its level. Heights are per rail line in world metres along the full line, so tiles agree.
CUT_DEPTH, VIADUCT_H = 7.0, 7.0      # m below / above the ground at the crossing
GS_FLAT, GS_RAMP = 14.0, 170.0       # half-length of the full-depth part; ramp length (about 4 %)
CUT_HALF = 5.0                       # half-width of the cutting (two tracks of clearance)
_PROFILE = {}


def _on_level(levels, f):
    return any((r.get("value") or 0) >= 1 and (not r.get("between") or r["between"][0] <= f <= r["between"][1])
               for r in (levels or []))


def _rail_events(j, Sg, trees):
    """[(s, sign)] along rail line j: -1 where a road bridge crosses over it, +1 where it bridges a road;
    plus the ground-level crossings (sign 0), which ramps must not reach."""
    if j in _PROFILE:
        return _PROFILE[j]
    R = Sg["rail"]; g = R["geom"][j]; ev = []
    for i in trees["roads"].query(g, predicate="intersects"):
        if Sg["cls"][i] not in S.DRIVABLE:
            continue
        x = g.intersection(Sg["geom"][i])
        for q in getattr(x, "geoms", [x]):
            if q.geom_type != "Point":
                continue
            road_up = _on_level(Sg["levels"][i], Sg["geom"][i].project(q, normalized=True))
            rail_up = _on_level(R["levels"][j], g.project(q, normalized=True))
            sign = -1 if road_up and not rail_up else (1 if rail_up and not road_up else 0)
            ev.append((g.project(q), sign))
    ev.sort()
    _PROFILE[j] = ev
    return ev


def _rail_profile(j, s, Sg, trees):
    """Track height (m, + up) at distances s along rail line j."""
    s = np.asarray(s, dtype=float)
    h = np.zeros_like(s)
    ev = _rail_events(j, Sg, trees)
    level = [e for e, sg in ev if sg == 0]
    for sc, sg in ev:
        if sg == 0:
            continue
        # keep the ramp off the nearest level crossing (a road that meets the line at ground level)
        gap = min([abs(sc - e) for e in level] + [1e9]) - GS_FLAT - 12.0
        ramp = float(np.clip(gap, 40.0, GS_RAMP))
        t = np.clip((GS_FLAT + ramp - np.abs(s - sc)) / ramp, 0, 1)
        v = (CUT_DEPTH if sg < 0 else VIADUCT_H) * t * t * (3 - 2 * t) * sg
        h = np.where(np.abs(v) > np.abs(h), v, h)
    return h


def _rail_cuttings(tbox, Sg, trees):
    """World polygons of the open cuttings on this tile (None when there are none)."""
    R = Sg.get("rail")
    if R is None or len(R["geom"]) == 0:
        return None
    shapes = []
    for j in trees["rail"].query(tbox.buffer(GS_FLAT + GS_RAMP)):
        if not any(sg < 0 for _, sg in _rail_events(j, Sg, trees)):
            continue
        g = R["geom"][j]
        st = np.arange(0, g.length, 4.0)
        h = _rail_profile(j, st, Sg, trees)
        deep = h < -0.25
        k = 0
        while k < len(st):
            if not deep[k]:
                k += 1; continue
            e = k
            while e + 1 < len(st) and deep[e + 1]:
                e += 1
            piece = shapely.ops.substring(g, max(st[k] - 2, 0), min(st[e] + 2, g.length))
            shapes.append(piece.buffer(CUT_HALF, cap_style="flat"))
            k = e + 1
    if not shapes:
        return None
    u = shapely.union_all(shapes).intersection(tbox)
    return None if u.is_empty else u


def _rails(tbox, ox, oz, Sg, trees, roads, props, ground=None, solid=None):
    """Track for every railway line crossing the tile. Returns [{"c": class, "p": [[x, z], ...]}] for the
    game's trains. Fully elevated rail is skipped for now: decks for rail are not built yet."""
    R = Sg.get("rail")
    out = []
    if R is None or len(R["geom"]) == 0:
        return out
    m = A.Mesh()
    for j in trees["rail"].query(tbox):
        cls = R["cls"][j]
        # Skip only lines elevated end to end; short bridge spans are drawn at ground level for now.
        if cls in ("funicular", "monorail") or any((r.get("value") or 0) > 0 and not r.get("between")
                                                   for r in (R["levels"][j] or [])):
            continue
        g = GAUGE.get(cls, 1.067)
        full = R["geom"][j]
        graded = any(sg != 0 for _, sg in _rail_events(j, Sg, trees))
        for ln in _lines(full.intersection(tbox)):
            if graded:
                ln = shapely.segmentize(ln, 4.0)
            pts = np.asarray(ln.coords)[:, :2] - [ox, oz]
            if len(pts) < 2 or ln.length < 2:
                continue
            heights = _rail_profile(j, [full.project(shapely.Point(*q)) for q in np.asarray(ln.coords)[:, :2]], Sg, trees) \
                if graded else np.zeros(len(pts))
            local = shapely.LineString(pts)
            stations = np.array([local.project(shapely.Point(*q)) for q in pts])

            def lifted(part, before):
                for k in range(before, len(part.pos)):
                    pp = part.pos[k]
                    pp[:, 1] += np.interp(shapely.line_locate_point(local, shapely.points(pp[:, 0], pp[:, 2])), stations, heights)
                    part.nrm[k] = vertex_normals(pp, part.idx[k] - part.idx[k].min())

            nb, npr = len(roads.pos), len(props.pos)
            bed = M.ribbon(pts, g + 1.9, RAIL_Y)
            if bed is not None:
                roads.add(*bed, BALLAST)
            sl = M.dashes(pts, g + 0.9, RAIL_Y + 0.07, dash=0.24, gap=0.38)
            if sl is not None:
                props.add(*sl, SLEEPER)
            for off in (-g / 2, g / 2):
                r = M.ribbon(pts, 0.08, RAIL_Y + 0.17, off)
                if r is not None:
                    props.add(*r, STEEL)
            if graded and np.abs(heights).max() > 0.05:
                lifted(roads, nb); lifted(props, npr)
                _grade_works(pts, heights, j, ox, oz, Sg, trees, props, ground, solid)
            item = {"c": cls, "g": g, "p": np.round(pts, 1).tolist()}
            if graded:
                item["y"] = np.round(heights, 2).tolist()
            out.append(item)
    return out


def _vstrip(top, bottom, colour, part, flip=False):
    n = len(top)
    if n < 2:
        return
    pos = np.vstack((top, bottom)); ix = np.arange(n - 1)
    faces = np.vstack((np.stack((ix, ix + 1, ix + n), 1), np.stack((ix + 1, ix + 1 + n, ix + n), 1)))
    part.add(pos, faces[:, ::-1] if flip else faces, colour)


def _grade_works(pts, heights, j, ox, oz, Sg, trees, props, ground, solid):
    """Cutting walls and floor where the line dips; deck sides and pillars where it rises."""
    down = np.minimum(heights, 0.0); up = np.maximum(heights, 0.0)
    if down.min() < -0.25 and ground is not None:
        edges = M.ribbon(pts, 2 * CUT_HALF, 0.0)[0]
        floor = M.ribbon(pts, 2 * CUT_HALF, 0.0)
        fp = floor[0].copy(); fp[:, 1] = np.repeat(down, 2) + 0.01
        ground.add(fp, floor[1], S.GROUND)
        for side in (0, 1):
            top = edges[side::2].copy(); top[:, 1] = 0.0
            bot = top.copy(); bot[:, 1] = down
            _vstrip(top, bot, CONCRETE, props, flip=bool(side))
            par = top.copy(); par[:, 1] = np.where(down < -0.25, 1.0, 0.0)
            _vstrip(par, top, BARRIER, props, flip=not side)
        # The parapets are solid for cars (except where a road crosses on its bridge).
        if solid is not None:
            full = Sg["rail"]["geom"][j]
            local = shapely.LineString(pts + [ox, oz])
            deep = shapely.LineString(pts[down < -0.6] + [ox, oz]) if (down < -0.6).sum() >= 2 else None
            if deep is not None:
                band = deep.buffer(CUT_HALF + 0.3, cap_style="flat").difference(deep.buffer(CUT_HALF - 0.3, cap_style="flat"))
                near = [i for i in trees["roads"].query(band) if Sg["cls"][i] in S.DRIVABLE]
                if near:
                    band = band.difference(shapely.union_all([Sg["geom"][i].buffer(float(Sg["width"][i]) / 2 + 2.5) for i in near]))
                for poly in _polys(band):
                    ring = np.asarray(shapely.simplify(poly, 0.2).exterior.coords)[:-1] - [ox, oz]
                    if len(ring) >= 3:
                        solid.append([1.0, np.round(ring, 1).ravel().tolist()])
    if up.max() > 0.25:
        m = A.Mesh()
        edges = M.ribbon(pts, 4.6, RAIL_Y)[0]
        for side in (0, 1):
            top = edges[side::2].copy(); top[:, 1] = RAIL_Y + up
            bot = top.copy(); bot[:, 1] = RAIL_Y + up - np.minimum(up, 1.0)
            _vstrip(top, bot, CONCRETE, props, flip=bool(side))
            par = top.copy(); par[:, 1] += np.where(up > 1.0, 1.1, 0.0)
            _vstrip(par, top, BARRIER, props, flip=not side)
        under = M.ribbon(pts, 4.6, 0.0); upos = under[0].copy(); upos[:, 1] = np.repeat(RAIL_Y + up - np.minimum(up, 1.0), 2)
        props.add(upos, under[1][:, ::-1], CONCRETE)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate(([0.0], np.cumsum(seg)))
        m._col = CONCRETE
        for st in np.arange(10.0, cum[-1], 20.0):
            k = min(int(np.searchsorted(cum, st)) - 1, len(seg) - 1)
            if k < 0 or seg[k] <= 0:
                continue
            t = (st - cum[k]) / seg[k]
            p = pts[k] + (pts[k + 1] - pts[k]) * t
            hh = up[k] + (up[k + 1] - up[k]) * t
            if hh < 3.0:
                continue
            world = shapely.Point(p[0] + ox, p[1] + oz)
            if any(Sg["cls"][i] in S.DRIVABLE and Sg["geom"][i].distance(world) < float(Sg["width"][i]) / 2 + 2.0
                   for i in trees["roads"].query(world.buffer(20.0))):
                continue
            col = M.box(p[0], p[1], 1.2, 1.2, hh - 1.0, 0.0, 0.0)
            for part in col[:2]:
                if part: m.add(part[0], part[1], CONCRETE)
            if solid is not None:
                solid.append([round(float(hh - 1.0), 1), [round(p[0] - .6, 1), round(p[1] - .6, 1), round(p[0] + .6, 1), round(p[1] - .6, 1),
                                                          round(p[0] + .6, 1), round(p[1] + .6, 1), round(p[0] - .6, 1), round(p[1] + .6, 1)]])
        o = m.arrays()
        if o is not None:
            props.add(o[0], o[1], o[2], normals=o[3])


LANE_W = 3.5        # m per traffic lane
EDGE_W = (2.0, 1.2) # m of shoulders/gutters added to the lanes: two-way road, one carriageway


def _road_widths(cache, bbox, Sg):
    """Width (m) and lanes per direction for every segment. Default by class (style.ROADS); where an
    OpenStreetMap way with `lanes` or `width` (osm_lanes.parquet, from osm_lanes.mjs) runs along the
    segment for most of its length, its real width is used instead."""
    n = len(Sg["geom"])
    width = np.zeros(n); lanes = np.ones(n, dtype=int)
    for i in range(n):
        two_w, one_w, ln = S.ROADS.get(Sg["cls"][i], S.ROADS["unknown"])
        ow = bool(Sg["oneway"][i])
        width[i] = one_w if ow else two_w
        lanes[i] = ln
    src = cache / "osm_lanes.parquet"
    matched = 0
    if src.exists() and n:
        t = _read(src, bbox)
        if t.num_rows:
            og = shapely.transform(shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)), _proj)
            ol, owd, oo = t.column("lanes").to_pylist(), t.column("width").to_pylist(), t.column("oneway").to_pylist()
            tree = STRtree(og)
            si, oi = tree.query(Sg["geom"], predicate="dwithin", distance=4.0)
            if len(si):
                seg = Sg["geom"][si]
                frac = shapely.length(shapely.intersection(seg, shapely.buffer(og[oi], 4.0))) / np.maximum(shapely.length(seg), 1e-6)
                best = {}
                for a, b, f in zip(si, oi, frac):
                    if f >= 0.6 and f > best.get(a, (0, -1))[0]:
                        best[a] = (f, b)
                for a, (f, b) in best.items():
                    cls = Sg["cls"][a]
                    if cls not in S.DRIVABLE:
                        continue
                    seg_ow = bool(Sg["oneway"][a]); osm_ow = bool(oo[b])
                    w = owd[b]
                    if w is None and ol[b]:
                        w = ol[b] * LANE_W + EDGE_W[1 if osm_ow else 0]
                    if w is None:
                        continue
                    if seg_ow and not osm_ow:      # OSM maps the whole road, Overture one carriageway
                        w = w / 2
                    two_w, one_w, _ = S.ROADS[cls]
                    base = one_w if seg_ow else two_w
                    width[a] = float(np.clip(w, base * 0.9, 30.0))   # real widths widen; never much below the default
                    if ol[b]:
                        per_dir = ol[b] if (seg_ow or osm_ow) else max(1, int(ol[b]) // 2)
                        lanes[a] = int(np.clip(per_dir, 1, 5))
                    matched += 1
    Sg["width"], Sg["lanes"] = width, lanes
    print(f"  road widths: {matched:,} of {n:,} segments from OpenStreetMap lanes/width", flush=True)


# ---- extra roads: Microsoft Road Detections that OSM/Overture lacks (extra_roads.py, ms_missing_roads.parquet)
MSR_W = 4.5        # m: a detected road has no width; two narrow lanes, like an unpaved town street
MSR_SNAP = 1.0     # m: a detection end this close to a drivable road is joined onto that road
MSR_BLD = 2.0      # m: where the centre line comes closer than this to a building footprint, the road is cut
MSR_GAP = 0.5      # m: kept between a detection's edge and a mapped road's edge (else it is a duplicate)
MSR_STUB = 40.0    # m: a piece left after cutting that is shorter than this is dropped (a stub against a wall)
MSR_MIN = 15.0     # m: a detection trimmed back from a flyover ramp that is shorter than this is dropped
MSR_STEP = 1.0     # m between the samples that decide where to cut


def _raised_at(Sg, j, s):
    """True where way j is on a bridge or a raised level at s metres along it."""
    f = s / max(Sg["geom"][j].length, 1e-9)
    if DK._rule_level(Sg["levels"][j], f) > 0:
        return True
    return any(lo - 1e-6 <= f <= hi + 1e-6 for lo, hi in Sg["bridge"][j])


def _add_missing_roads(cache, bbox, Sg, B):
    """Append the connected Microsoft road detections to the segments: class unclassified, unnamed, two-way,
    one lane each way, Sg["src"] "msr". Ends within MSR_SNAP of a drivable road are put exactly on it and the
    point is added to that road's line as a vertex, so the game's road graph (lines joined at shared points)
    is connected there. Parts through buildings or running alongside a mapped road are cut out. Every choice
    depends only on the map within a few metres, so tiles and CI blocks built apart agree."""
    from . import extra_roads as XR
    n0 = len(Sg["geom"])
    Sg["src"] = np.array(["ovt"] * n0, dtype=object)
    Sg["msr_att"] = {}
    Sg["joins"] = {}     # segment -> {(x, y)}: interior points where a detection joins it
    got = XR.load_missing(bbox if bbox is not None else (-180.0, -90.0, 180.0, 90.0), cache=cache, connected_only=True)
    if not got:
        return
    got.sort(key=lambda r: int(str(r[1]).split("-")[-1]))
    num = [str(r[1]).split("-")[-1] for r in got]
    coords = [np.array(shapely.get_coordinates(shapely.transform(g, _proj)), dtype=float) for g, _ in got]
    drv = np.array([k for k in range(n0) if Sg["cls"][k] in S.DRIVABLE], dtype=np.int64)
    otree = STRtree(Sg["geom"][drv]) if len(drv) else None

    # 1. Detection ends that meet (within 0.5 m) take one shared point: the one of the lowest id.
    ends = [(k, e) for k in range(len(coords)) for e in (0, -1)]
    ept = shapely.points(np.array([coords[k][e] for k, e in ends]))
    a_, b_ = STRtree(ept).query(ept, predicate="dwithin", distance=0.5)
    root = list(range(len(ends)))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x
    for a, b in zip(a_, b_):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            root[max(ra, rb)] = min(ra, rb)          # ends are listed in id order: the root is the lowest id
    for q, (k, e) in enumerate(ends):
        r = find(q)
        if r != q:
            coords[k][e] = coords[ends[r][0]][ends[r][1]]

    # 2. Ends on a drivable road: exactly onto its line (a vertex within 5 cm, else a new vertex there).
    attach = {}     # (k, e) -> (segment, station)
    insert = {}     # segment -> {(x, y): station}
    for k, e in ends:
        p = coords[k][e]
        if otree is None:
            break
        P = shapely.Point(p)
        cand = [int(drv[c]) for c in otree.query(P, predicate="dwithin", distance=MSR_SNAP)]
        if not cand:
            continue
        j = min(cand, key=lambda c: (round(Sg["geom"][c].distance(P), 6), str(Sg["id"][c])))
        g = Sg["geom"][j]
        s = g.project(P)
        if _raised_at(Sg, j, s):
            continue          # a ground road does not join a bridge or flyover: its stub is cut below
        cj = np.asarray(g.coords)[:, :2]
        dv = np.hypot(*(cj - p).T)
        v = int(np.argmin(dv))
        if dv[v] < 0.05:
            q = cj[v]
        else:
            q = np.asarray(g.interpolate(s).coords[0][:2])
            insert.setdefault(j, {})[(float(q[0]), float(q[1]))] = s
        coords[k][e] = q
        attach[(k, e)] = (j, s)

    # 3. Cut where the road would run through a building or along (on top of) a mapped road.
    btree = STRtree(B["geom"]) if len(B["geom"]) else None
    pieces = []     # (geometry coords, id, [(end, segment)])
    for k, c in enumerate(coords):
        line = shapely.LineString(c)
        L = line.length
        if L < 0.5:
            continue
        st = np.append(np.arange(0.0, L, MSR_STEP), L)
        P = shapely.line_interpolate_point(line, st)
        bad_b = np.zeros(len(st), bool)
        if btree is not None:
            hit, _ = btree.query_nearest(P, max_distance=MSR_BLD, all_matches=False, return_distance=True)
            bad_b[hit[0]] = True
        zone = np.zeros(len(st), bool)
        carr = np.zeros(len(st), bool)      # on a mapped carriageway (buildings there are trimmed for that road)
        if otree is not None:
            for c_ in otree.query(line, predicate="dwithin", distance=40.0):
                j = int(drv[c_])
                d = shapely.distance(P, Sg["geom"][j])
                zone |= d < float(Sg["width"][j]) / 2 + MSR_W / 2 + MSR_GAP
                near = d < float(Sg["width"][j]) / 2 + 0.3
                if near.any():      # flat ends, as the building trim (_clear_of_carriageways) cuts them
                    cw = Sg["geom"][j].buffer(float(Sg["width"][j]) / 2 + 0.3, cap_style="flat")
                    carr[near] |= shapely.intersects(cw, P[near])
        # The stub that joins a road crosses that road's edge: keep it, unless it runs through a building.
        keep_stub = np.zeros(len(st), bool)
        for e, idx in ((0, range(len(st))), (-1, range(len(st) - 1, -1, -1))):
            if (k, e) in attach:
                for q in idx:
                    if not zone[q]:
                        break
                    keep_stub[q] = True
        good = ~((bad_b & ~carr) | (zone & ~keep_stub))
        if good.all():
            att = [(0 if e == 0 else 1, attach[(k, e)][0]) for e in (0, -1) if (k, e) in attach]
            pieces.append((c, f"msr-{num[k]}", att))
            continue
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
        q = 0
        while q < len(st):
            if not good[q]:
                q += 1
                continue
            r = q
            while r + 1 < len(st) and good[r + 1]:
                r += 1
            s0, s1 = st[q], st[r]
            if s1 - s0 >= MSR_STUB:
                inner = c[(cum > s0 + 1e-6) & (cum < s1 - 1e-6)]
                a0 = c[0] if q == 0 else np.asarray(line.interpolate(s0).coords[0][:2])
                a1 = c[-1] if r == len(st) - 1 else np.asarray(line.interpolate(s1).coords[0][:2])
                pc = np.vstack([a0, inner, a1])
                att = [(end, attach[(k, e)][0]) for end, e, ok in ((0, 0, q == 0), (1, -1, r == len(st) - 1))
                       if ok and (k, e) in attach]
                pieces.append((pc, f"msr-{num[k]}:{int(s0)}", att))
            q = r + 1

    # 4. The join points that are still used become vertices of the road they join. The game joins road lines
    # only at their ends (RoadNetwork.NextFrom), so the road's line in the road file is split there
    # (Sg["joins"], build_tile); the segment itself stays whole (ids, decks and furniture are unchanged).
    used = set()
    for pc, _, att in pieces:
        for end, j in att:
            p = pc[0] if end == 0 else pc[-1]
            used.add((j, (float(p[0]), float(p[1]))))
    for j, xy in used:
        cj = np.asarray(Sg["geom"][j].coords)[:, :2]
        if min(np.hypot(*(cj[[0, -1]] - xy).T)) > 0.01:
            Sg["joins"].setdefault(j, set()).add(xy)
    for j, pts in sorted(insert.items()):
        add = sorted((s, xy) for xy, s in pts.items() if (j, xy) in used)
        if not add:
            continue
        cj = np.asarray(Sg["geom"][j].coords)[:, :2]
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(cj, axis=0).T))])
        out, m = [], 0
        for v in range(len(cj)):
            while m < len(add) and add[m][0] < cum[v]:
                out.append(add[m][1]); m += 1
            out.append((float(cj[v][0]), float(cj[v][1])))
        out += [xy for _, xy in add[m:]]
        Sg["geom"][j] = shapely.LineString(out)

    # 5. Append.
    n = len(pieces)
    if not n:
        return
    Sg["geom"] = np.concatenate([Sg["geom"], np.array([shapely.LineString(pc) for pc, _, _ in pieces], dtype=object)])
    Sg["id"] = np.concatenate([Sg["id"], np.array([i for _, i, _ in pieces], dtype=object)])
    Sg["cls"] = np.concatenate([Sg["cls"], np.array(["unclassified"] * n, dtype=object)])
    Sg["oneway"] = np.concatenate([Sg["oneway"], np.zeros(n, dtype=Sg["oneway"].dtype)])
    Sg["surface"] = np.concatenate([Sg["surface"], np.array([None] * n, dtype=object)])
    Sg["link"] = np.concatenate([Sg["link"], np.zeros(n, dtype=bool)])
    Sg["name"] = np.concatenate([Sg["name"], np.array([None] * n, dtype=object)])
    Sg["width"] = np.concatenate([Sg["width"], np.full(n, MSR_W)])
    Sg["lanes"] = np.concatenate([Sg["lanes"], np.ones(n, dtype=Sg["lanes"].dtype)])
    Sg["src"] = np.concatenate([Sg["src"], np.array(["msr"] * n, dtype=object)])
    Sg["levels"] = list(Sg["levels"]) + [None] * n
    Sg["bridge"] = list(Sg["bridge"]) + [[] for _ in range(n)]
    Sg["conn"] = list(Sg["conn"]) + [[] for _ in range(n)]
    for q, (_, _, att) in enumerate(pieces):
        if att:
            Sg["msr_att"][n0 + q] = att
    km = sum(Sg["geom"][n0 + q].length for q in range(n)) / 1000
    print(f"  extra roads: {n:,} Microsoft road detections ({km:,.1f} km), {len(used):,} joined to mapped roads", flush=True)


def _msr_off_decks(Sg, net):
    """A detection joined to a way that the deck network lifts there (a flyover ramp) ends short of it on the
    ground instead. Returns True when a line changed (rebuild the road tree)."""
    changed = 0
    for i, att in sorted(Sg.get("msr_att", {}).items()):
        for end, j in att:
            if not net.has_deck(j):
                continue
            g = Sg["geom"][i]
            xy = g.coords[0] if end == 0 else g.coords[-1]
            p = shapely.Point(xy)
            if float(net.height(j, Sg["geom"][j].project(p))) <= 0.2:
                continue
            Sg.get("joins", {}).get(j, set()).discard((float(xy[0]), float(xy[1])))
            cut = float(Sg["width"][j]) / 2 + MSR_W / 2 + MSR_GAP
            if g.length - cut < MSR_MIN:
                Sg["cls"][i] = "msr_dropped"      # not drivable: nothing draws or routes it
            else:
                Sg["geom"][i] = shapely.ops.substring(g, cut, g.length) if end == 0 else shapely.ops.substring(g, 0, g.length - cut)
            changed += 1
    if changed:
        print(f"  extra roads: {changed} kept off flyover ramps", flush=True)
    return changed > 0


def _road_keep_out(poly, ox, oz, Sg, trees):
    """Carriageways plus sidewalks near a named building, in tile-local metres: extras drawn around the
    building (a school's boundary wall, gate pillars, flagpole) must stay off them (Hydra, 2026-12-16:
    "Several fences show up on streets that are drive through")."""
    near = [j for j in trees["roads"].query(poly.buffer(20.0)) if Sg["cls"][j] in S.DRIVABLE]
    if not near:
        return None
    shapes = [Sg["geom"][j].buffer(float(Sg["width"][j]) / 2 + 2.4) for j in near]
    return shapely.affinity.translate(shapely.union_all(shapes), -ox, -oz)


def _clear_of_carriageways(poly, Sg, trees):
    """The footprint trimmed back to the road edge, or None when little would be left (then the footprint
    is a wall mapped across the street, or a building drawn on the road: leave it out)."""
    cut = [Sg["geom"][j].buffer(float(Sg["width"][j]) / 2 + 0.3, cap_style="flat")
           for j in trees["roads"].query(poly.buffer(16.0)) if Sg["cls"][j] in S.DRIVABLE]
    if not cut:
        return poly
    rest = [q for q in _polys(poly.difference(shapely.union_all(cut))) if q.area > 1.0]
    if not rest:
        return None
    best = max(rest, key=lambda q: q.area)
    if best.area < 0.5 * poly.area or best.area < 12.0:
        return None
    return shapely.simplify(best, 0.05)


# ---- name labels (Hydra, 2026-12-16: "driving should not be boring, just like the former app, names of
# locations, businesses, etc from osm should be placed on top of buildings on their locations")
LABEL_CATS = [  # category word -> label group (colour in the game)
    ("worship", "w"), ("church", "w"), ("mosque", "w"), ("religious", "w"),
    ("school", "e"), ("learning", "e"), ("college", "e"), ("university", "e"), ("education", "e"),
    ("hospital", "h"), ("clinic", "h"), ("pharmacy", "h"), ("health", "h"), ("medical", "h"), ("doctor", "h"),
    ("restaurant", "f"), ("food", "f"), ("bar", "f"), ("cafe", "f"), ("bakery", "f"), ("eat", "f"),
    ("hotel", "s"), ("lodging", "s"), ("guest", "s"),
    ("gas_station", "g"), ("fuel", "g"), ("automotive", "g"), ("auto_", "g"), ("car_", "g"),
    ("bank", "b"), ("financial", "b"), ("atm", "b"), ("government", "b"), ("office", "b"), ("police", "b"),
    ("store", "m"), ("shop", "m"), ("market", "m"), ("mall", "m"), ("supermarket", "m"), ("boutique", "m"),
]
_PLACES = {}


def _label_group(cat):
    c = (cat or "").lower()
    for word, g in LABEL_CATS:
        if word in c:
            return g
    return "o"


def _places_table():
    """All named places of the loaded area (Overture places, from OSM and other open sources), once per worker."""
    if "pts" in _PLACES:
        return _PLACES
    cache = Path(_G.get("cache", "")) if _G.get("cache") else None
    path = cache / "places.parquet" if cache else None
    if path is None or not path.exists():
        _PLACES.update(pts=None); return _PLACES
    t = _read(path, _G.get("bbox"))
    names, cats, conf = t.column("name").to_pylist(), t.column("category").to_pylist(), t.column("confidence").to_pylist()
    keep = [k for k, (n, c) in enumerate(zip(names, conf)) if n and 2 < len(n) <= 34 and (c or 0) >= 0.45]
    pts = shapely.transform(shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)[keep]), _proj)
    _PLACES.update(pts=pts, tree=STRtree(pts), name=[names[k] for k in keep], cat=[cats[k] for k in keep],
                   conf=[conf[k] or 0 for k in keep])
    return _PLACES


FUEL_WORDS = ("filling station", "petrol station", "fuel station", "mega station", "gas station", "petroleum")


def _fuel_label(p, nm, cat, B, trees):
    """A filling station's label is its invented brand (grid3.brand), never the real company's name: the brand of
    the fuel building it stands on, else one picked from the name. Other places keep their name."""
    c, n = (cat or "").lower(), nm.lower()
    if not ("gas_station" in c or "fuel" in c or any(w in n for w in FUEL_WORDS)
            or any(f" {w.strip()} " in f" {n} " for w in G3.REAL_FUEL_BRANDS) and "automotive" in c):
        return nm
    for bi in trees["buildings"].query(p.buffer(30.0)):
        if B.get("kind") is not None and B["kind"][bi] == "fuel" and B["geom"][bi].distance(p) < 30.0:
            return B["pname"][bi]
    return G3.brand(nm)[0]


def _name_labels(tbox, ox, oz, B, trees, roof_h, free=None, cap=160):
    """[[name, group, x, z, y], ...]: each named place on this tile, over the building it is in (its roof),
    or 4 m up where it stands in the open. Busiest first, one label per name within 40 m. Overture places first,
    then GRID3 facilities (`free`, from _grid3_free) that Overture does not already name."""
    P = _places_table()
    out, seen = [], []
    hits = sorted(P["tree"].query(tbox, predicate="contains"), key=lambda k: -P["conf"][k]) if P.get("pts") is not None else []
    for k in hits:
        p = P["pts"][k]
        nm = _fuel_label(p, P["name"][k].strip(), P["cat"][k], B, trees)
        if any(nm == s_nm and abs(p.x - sx) < 40 and abs(p.y - sz) < 40 for s_nm, sx, sz in seen):
            continue
        y = 4.0
        for bi in trees["buildings"].query(p.buffer(25.0)):
            if bi in roof_h and B["geom"][bi].distance(p) < 3.0:
                y = roof_h[bi] + 1.2
                break
        seen.append((nm, p.x, p.y))
        out.append([nm, _label_group(P["cat"][k]), round(p.x - ox, 1), round(p.y - oz, 1), round(y, 1)])
        if len(out) >= cap:
            break
    for nm, grp, x, z, y in free or []:
        if len(out) >= cap:
            break
        if any((nm == s_nm or G3.similar(nm, s_nm)) and abs(x - sx) < 60 and abs(z - sz) < 60 for s_nm, sx, sz in seen):
            continue
        seen.append((nm, x, z))
        out.append([nm, grp, round(x - ox, 1), round(z - oz, 1), round(y, 1)])
    return out


# ---- GRID3 (grid3.py): facilities that are not on a drawn building, filling station forecourts, settlement names
def _g3_index(B):
    g = B.get("g3")
    if g is None:
        return None
    if "tree" not in g:
        g["tree"] = STRtree(g["pts"])
        g["by_bld"] = {}
        for k in np.argsort(np.array([str(v or "") for v in g["id"]], dtype=object), kind="stable"):
            if g["bld"][k] >= 0:
                g["by_bld"].setdefault(int(g["bld"][k]), int(k))
    return g


def _forecourt_spot(p, B, Sg, trees, W):
    """Where a forecourt for a station at point p fits: (canopy centre, along-street unit, away-from-street unit,
    with kiosk) in world metres, or None. The canopy faces the nearest drivable road, set back past the
    carriageway and sidewalk, slid along the road or further back until it is clear of roads, buildings and water."""
    near = [j for j in trees["roads"].query(p, predicate="dwithin", distance=70.0)
            if Sg["cls"][j] in S.DRIVABLE and not Sg["link"][j] and j not in Sg.get("decked", ())]
    if near:
        j = min(near, key=lambda j: (round(Sg["geom"][j].distance(p), 2), str(Sg["id"][j])))
        line = Sg["geom"][j]
        t = line.project(p)
        q = np.asarray(line.interpolate(t).coords[0][:2])
        a = np.asarray(line.interpolate(min(t + 3.0, line.length)).coords[0][:2]) - \
            np.asarray(line.interpolate(max(t - 3.0, 0.0)).coords[0][:2])
        ax = a / max(np.linalg.norm(a), 1e-6)
        n = np.array([p.x, p.y]) - q
        n = n - ax * (n @ ax)
        if np.linalg.norm(n) < 0.5:
            n = np.array([-ax[1], ax[0]])
        sd = n / np.linalg.norm(n)
        base = float(Sg["width"][j]) / 2 + 3.4 + A.CANOPY_D / 2
        tries = [(base + back, slide) for back in (0.0, 4.0, 8.0) for slide in (0.0, -7.0, 7.0, -14.0, 14.0)]
        origin = q
    else:
        ax, sd = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        tries = [(0.0, 0.0)]
        origin = np.array([p.x, p.y])
    for kiosk in (True, False):
        for back, slide in tries:
            cp = origin + sd * back + ax * slide
            fp = A._rect(cp, ax, sd, A.CANOPY_W + 2.0, A.CANOPY_D + 1.0)
            foot = shapely.Polygon(fp)
            if kiosk:
                foot = foot.union(shapely.Polygon(A._rect(cp + sd * (A.CANOPY_D / 2 + 4.5), ax, sd, 9.0, 5.5)))
            if _forecourt_blocked(foot, B, Sg, trees, W):
                continue
            return cp, ax, sd, kiosk
    return None


def _forecourt_blocked(foot, B, Sg, trees, W):
    for j in trees["roads"].query(foot.buffer(20.0)):
        if Sg["cls"][j] in S.DRIVABLE and foot.intersects(Sg["geom"][j].buffer(float(Sg["width"][j]) / 2 + 1.0)):
            return True
    for b in trees["buildings"].query(foot.buffer(60.0)):
        g = B["geom"][b]
        if foot.intersects(g) and foot.intersection(g).area > 1.0:
            return True
    for w in trees["water"].query(foot):
        if foot.intersects(W["geom"][w]):
            return True
    return False


def _grid3_free(tbox, ox, oz, B, Sg, trees, props, places, stats):
    """GRID3 facilities on this tile: labels for those matched to a building of this tile (over its roof) and for
    free points (where they stand); a whole forecourt (A.forecourt) for each free filling station. Free points go
    to the road file's places ("pl") too. Returns [(name, group, x, z, y)] in world metres for _name_labels."""
    g = _g3_index(B)
    if g is None:
        return []
    labels = []
    # matched: one label per building, over its roof
    for i in sorted(trees["buildings"].query(tbox, predicate="contains")):
        k = g["by_bld"].get(int(i))
        if k is None:
            continue
        stats["g3_on_building"] = stats.get("g3_on_building", 0) + 1
        p = g["pts"][k] if B["geom"][i].contains(g["pts"][k]) else shapely.centroid(B["geom"][i])
        y = (_G.get("roof_h") or {}).get(int(i))
        nm = B["pname"][i]
        if nm:
            labels.append((nm, G3.LABEL_GROUP.get(g["kind"][k], "o"), p.x, p.y, (y or 4.0) + 1.2))
    for k in sorted(g["tree"].query(tbox, predicate="contains"), key=lambda k: (str(g["id"][k] or ""), int(k))):
        if g["dup"][k]:
            stats["g3_same_as_overture"] = stats.get("g3_same_as_overture", 0) + 1
            continue
        if g["bld"][k] >= 0:
            continue
        p, kind, nm = g["pts"][k], g["kind"][k], g["name"][k]
        y = 4.0
        if kind == "fuel":
            spot = _forecourt_spot(p, B, Sg, trees, _G["W"])
            if spot is None:
                stats["g3_fuel_no_room"] = stats.get("g3_fuel_no_room", 0) + 1
                continue
            cp, ax, sd, kiosk = spot
            m = A.Mesh()
            A.FRONT["keep_out"] = _road_keep_out(shapely.Polygon(A._rect(cp, ax, sd, A.CANOPY_W + 8, A.CANOPY_D + 14)), ox, oz, Sg, trees)
            A.forecourt(m, cp - [ox, oz], ax, sd, G3.brand(g["id"][k]), kiosk=kiosk, name=nm)
            A.FRONT["keep_out"] = None
            arr = m.arrays()
            if arr is not None:
                props.add(arr[0], arr[1], arr[2], normals=arr[3])
            stats["g3_forecourts"] = stats.get("g3_forecourts", 0) + 1
            p = shapely.Point(cp)
            y = A.CANOPY_H + 1.6
        else:
            stats["g3_free"] = stats.get("g3_free", 0) + 1
        if nm:
            places.append([kind, nm, round(p.x - ox, 1), round(p.y - oz, 1)])
            labels.append((nm, G3.LABEL_GROUP.get(kind, "o"), p.x, p.y, y))
    return labels


_SETTLE = {}


def _settlements(tbox, ox, oz):
    """[[name, x, z, size 0..3, source "o"|"g"], ...]: settlement names whose point is on this tile (Overture
    localities and neighbourhoods, GRID3 settlements where Overture has none; grid3.settlements)."""
    if "tree" not in _SETTLE:
        cache = Path(_G["cache"]) if _G.get("cache") else None
        st = G3.settlements(cache, _G.get("bbox"), _proj, _G["trees"]["buildings"]) if cache else []
        _SETTLE.update(rows=st, tree=STRtree(shapely.points([(r[0], r[1]) for r in st])) if st else None)
    if _SETTLE["tree"] is None:
        return []
    out = []
    for k in sorted(_SETTLE["tree"].query(tbox, predicate="contains")):
        x, z, nm, size, src = _SETTLE["rows"][k]
        out.append([nm, round(x - ox, 1), round(z - oz, 1), int(size), src])
    return out


def _blocks_road(poly, Sg, trees):
    """True when the footprint covers part of a drivable carriageway (more than a 0.5 m sliver)."""
    # Query with the footprint grown by half the widest road: a road's own box is only its centre line, so a
    # building over the edge of a carriageway was missed when the centre line stayed outside its box.
    for j in trees["roads"].query(poly.buffer(16.0)):
        cls = Sg["cls"][j]
        if cls not in S.DRIVABLE:
            continue
        w = float(Sg["width"][j])
        carriage = Sg["geom"][j].buffer(max(w / 2 - 0.5, 1.0), cap_style="flat")
        if poly.intersects(carriage) and poly.intersection(carriage).area > 1.0:
            return True
    return False


def _kerb_runs(i, pts, width, ox, oz, Sg, trees):
    """Pieces of road i's centre line (tile-local, direction of travel) whose median kerb stays off every other
    carriageway. Where a carriageway splits at an exit or a slip road, the kerb's line runs across the other road:
    it stops there (Abuja, 2026-12-17: "a culvert at an exit is blocking the road"). Carriageways running the
    other way (the far side of the same dual road) do not count. The game applies the same rule
    (RoadNetwork.MedianKerb)."""
    ln = shapely.segmentize(shapely.LineString(pts), 1.0)
    c = np.asarray(ln.coords)
    if len(c) < 2:
        return []
    d = np.diff(c, axis=0); d = np.vstack([d, d[-1:]])
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    left = np.stack([-d[:, 1], d[:, 0]], axis=1)            # x east, z north: left of travel
    q = c + left * (width / 2 + 0.3)
    bad = np.zeros(len(q), bool)
    world = q + [ox, oz]
    for j in trees["roads"].query(shapely.LineString(world).buffer(12.0)):
        if j == i or Sg["cls"][j] not in S.DRIVABLE:
            continue
        g = Sg["geom"][j]
        half = (min(float(Sg["width"][j]), 5.0) if Sg["link"][j] else float(Sg["width"][j])) / 2
        dist = shapely.distance(shapely.points(world), g)
        near = dist < half + 0.2
        net = _G.get("net")
        if near.any() and net is not None and net.has_deck(j):
            # A flyover ramp counts only where it is still near the ground (where it leaves the road).
            near &= net.height_at_points(j, world) <= 0.6
        if not near.any():
            continue
        for k in np.where(near & ~bad)[0]:
            s0 = g.project(shapely.Point(world[k])); a = g.interpolate(max(s0 - 1, 0)); b = g.interpolate(min(s0 + 1, g.length))
            t = np.array([b.x - a.x, b.y - a.y])
            if int(Sg["oneway"][j]) == -1:
                t = -t
            n = np.linalg.norm(t)
            # The far side of the same dual road counts only well inside its lanes (kerbs stay along narrow
            # medians, but not where the two carriageways cross: Lagos, 2026-12-17).
            if n > 0 and (t @ d[k] >= -0.7 * n or dist[k] < half - 1.0):
                bad[k] = True
    runs, start = [], None
    for k in range(len(c) + 1):
        if k < len(c) and not bad[k]:
            start = k if start is None else start
        elif start is not None:
            if k - start >= 3:
                runs.append(c[start:k])
            start = None
    return runs


def _kerb(pts, offset, y):
    """Low concrete median kerb (0.35 m) as a thin box strip along the left edge."""
    a = M.ribbon(pts, 0.4, y + 0.35, offset)
    if a is None:
        return None
    top_pos, top_idx = a
    k = len(top_pos) // 2
    base = top_pos.copy(); base[:, 1] = y
    pos = np.concatenate([top_pos, base])
    idx = [top_idx]
    for side in (0, 1):
        for j in range(k - 1):
            t0, t1 = 2 * j + side, 2 * (j + 1) + side
            b0, b1 = t0 + 2 * k, t1 + 2 * k
            idx.append(np.array([[t0, t1, b1], [t0, b1, b0]]))
    idx = np.concatenate(idx)
    # Orient side faces outward from the strip centre line.
    centre = np.repeat((top_pos[0::2] + top_pos[1::2]) / 2, 2, axis=0)
    centre = np.concatenate([centre, centre])
    tri_c = pos[idx].mean(1); cen = centre[idx].mean(1)
    want = tri_c - cen; want[:, 1] = 0
    want[: len(top_idx)] = [0, 1, 0]
    return pos, M.orient(pos, idx, want)


def facade_uvs(pos, normals, height, seed, ox, oz, roads, trees):
    """One quad per edge. UV0 counts bays and floors, UV1 selects a stable style and entrance."""
    edges = pos.reshape(-1, 4, 3)[:, :2, ::2]
    delta = edges[:, 1] - edges[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    bays = np.maximum(1, np.rint(lengths / 3.2))
    grid = np.zeros((len(edges), 4, 2))
    grid[:, 2:, 1] = max(1, round(height / 3.4))
    outward = normals[::4, ::2]
    # Screen right as seen from outside in Unity's left-handed coordinates.
    forward = delta[:, 1] * outward[:, 0] > delta[:, 0] * outward[:, 1]
    grid[:, 0, 0] = grid[:, 3, 0] = np.where(forward, 0, bays)
    grid[:, 1, 0] = grid[:, 2, 0] = np.where(forward, bays, 0)
    layout = np.zeros((len(edges), 4, 2))
    layout[:, :, 0] = seed % 251
    # -2 blank return, -1 windows, >=0 door bay, -3 shop row.
    layout[:, :, 1] = np.where(lengths < 2.1, -2, -1)[:, None]
    front = int(lengths.argmax())
    best, shops = 45, False
    for k, mid in enumerate(edges.mean(axis=1) + [ox, oz]):
        if lengths[k] < 2.1:
            continue
        point = shapely.Point(mid)
        for j in trees["roads"].query(point, predicate="dwithin", distance=min(best, 32)):
            cls = roads["cls"][j]
            if cls not in S.DRIVABLE or roads["link"][j]:
                continue
            line = roads["geom"][j]
            nearest = line.interpolate(line.project(point))
            offset = np.asarray(nearest.coords[0][:2]) - mid
            distance = np.linalg.norm(offset)
            if distance >= best or offset @ outward[k] < 0.55 * distance:
                continue
            front, best = k, distance
            shops = S.RANK.get(cls, 0) >= 4 and distance < 24 and lengths[k] >= 3
    if lengths[front] >= 2.1:
        layout[front, :, 1] = -3 if shops else seed % int(bays[front])
    return grid.reshape(-1, 2), layout.reshape(-1, 2)


def _building(poly, B, i, ox, oz, walls, roofs, Sg, trees, props=None):
    rings = _rings(poly, ox, oz)
    if len(rings[0]) < 3:
        return None
    area = abs(M.ring_area(rings[0]))
    if area < 6:
        return None
    bid = B["id"][i]
    c = poly.centroid
    h = S.building_height(bid, B["cls"][i], B["height"][i], B["floors"][i], area, GH.cell(*geo.unproject(c.x, c.y)))
    tall = h > 14
    wall_c = S.pick(S.GLASS, bid) if tall and (geo.stable_hash(bid) % 3 == 0) else S.pick(S.WALLS, bid)
    kind = B["kind"][i] if "kind" in B else None
    roof_kind = None
    if kind and (area >= 30 or kind == "fuel"):
        m = A.Mesh()
        A.FRONT["dir"] = _front(poly, ox, oz, Sg, trees)
        A.FRONT["keep_out"] = _road_keep_out(poly, ox, oz, Sg, trees)
        A.FRONT["brand"] = G3.brand_named(B["pname"][i]) if kind == "fuel" else None
        A.FRONT["name"] = B["pname"][i]
        draw, colour, roof_kind, h = A.BUILDERS[kind](m, rings[0], h, geo.stable_hash(bid))
        A.FRONT["dir"] = None
        A.FRONT["keep_out"] = None
        A.FRONT["brand"] = A.FRONT["name"] = None
        out = m.arrays()
        if out is not None and props is not None:
            props.add(out[0], out[1], out[2], normals=out[3])
        if not draw:
            return rings[0], 2.5
        wall_c = colour or wall_c
    w, r = M.extrude(rings, h)
    if w:
        # Slightly darker toward the ground (dust line) via per-vertex shade.
        col = np.tile(np.array(wall_c), (len(w[0]), 1))
        col[w[0][:, 1] < 0.01] *= 0.82
        normals = M.wall_normals(*w)
        grid, layout = facade_uvs(w[0], normals, h, geo.stable_hash(bid), ox, oz, Sg, trees)
        walls.add(*w, col, normals=normals, uv0=grid, uv1=layout)
    if roof_kind == "none":
        return rings[0], h
    if roof_kind == "flat":
        roofs.add(r[0], r[1], S.pick(S.FLAT_ROOFS, bid, 3), normals=np.tile([0, 1, 0], (len(r[0]), 1)))
        return rings[0], h
    rect, rarea = (None, 0.0)
    if (roof_kind == "hip" or area < 450) and h < 8 and len(rings) == 1 and len(rings[0]) <= 8:
        rect, rarea = M.min_rect(rings[0])
    if rect is not None and rarea > 0 and area / rarea > 0.82:
        short = min(np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[1]))
        rise = min(3.0, 0.28 * short)
        fp, fi = M.hip_roof(rect, h, rise)
        roofs.add(fp, fi, S.pick(S.ZINC_ROOFS, bid, 7), normals=M.wall_normals(fp, fi))
    else:
        roofs.add(r[0], r[1], S.pick(S.FLAT_ROOFS, bid, 3), normals=np.tile([0, 1, 0], (len(r[0]), 1)))
    return rings[0], h


# ------------------------------------------------------------------------------------------------ main

_G = {}


def _init(cache, bbox=None):
    GH.load(cache)      # GHSL building heights and settlement types (Hydra, 2026-12-17), when in the cache
    B, Sg, W = load(Path(cache), bbox)
    cent = shapely.centroid(B["geom"])
    _PLACES.clear()
    _SETTLE.clear()
    FU.reset()
    _G.update(B=B, Sg=Sg, W=W, cache=cache, bbox=bbox, trees={"buildings": STRtree(cent), "roads": STRtree(Sg["geom"]),
                                                   "water": STRtree(W["geom"]),
                                                   "rail": STRtree(Sg["rail"]["geom"])})
    # Deck heights for the whole loaded network, once (decks.py): every tile of the load reads the same answer.
    _G["net"] = DK.Net(Sg, _G["trees"]["roads"])
    if _msr_off_decks(Sg, _G["net"]):
        _G["trees"]["roads"] = STRtree(Sg["geom"])
    Sg["decked"] = {i for i in _G["net"].H if _G["net"].has_deck(i)}
    print(f"  decks: {_G['net'].summary()}", flush=True)


def _work(args):
    tiles, out = args
    st = {"buildings": 0, "bad": 0, "road_m": 0.0, "bytes": 0, "tris": 0}
    done = []
    for tx, ty in tiles:
        build_tile(tx, ty, _G["B"], _G["Sg"], _G["W"], _G["trees"], Path(out), st)
        done.append([tx, ty])
    return done, st


def _work_chunk(args):
    """Country builds: one worker loads one 0.25-degree chunk (plus a margin) and builds its tiles."""
    cache, chunk, out = args
    m = 0.03
    _init(cache, (chunk[0] - m, chunk[1] - m, chunk[2] + m, chunk[3] + m))
    tiles = []
    for tx, ty in geo.tiles_in_bbox(chunk):
        lon0, lat0, _, _ = geo.tile_bounds(tx, ty)
        if chunk[0] <= lon0 < chunk[2] and chunk[1] <= lat0 < chunk[3]:
            tiles.append((tx, ty))
    if len(_G["B"]["geom"]) == 0 and len(_G["Sg"]["geom"]) == 0:
        return [], {"buildings": 0, "bad": 0, "road_m": 0.0, "bytes": 0, "tris": 0}  # empty bush: no tiles
    done, st = _work((tiles, out))
    marker = Path(out) / "chunks" / f"{chunk[0]:.2f}_{chunk[1]:.2f}.done"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(str(len(done)))
    return done, st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--area")
    ap.add_argument("--cache")
    ap.add_argument("--bbox")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunk-deg", type=float, default=0, help="country builds: work in chunks of this size")
    a = ap.parse_args(argv)
    areas = json.loads((HERE / "areas.json").read_text())
    if a.area:
        bbox, cache, name = areas[a.area]["bbox"], HERE / ".cache" / a.area, a.area
    else:
        bbox, cache, name = [float(v) for v in a.bbox.split(",")], Path(a.cache), Path(a.cache).name
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # Keep a 1-tile margin inside the fetched box so every tile has complete data.
    tiles = list(geo.tiles_in_bbox(bbox))
    print(f"{name}: {len(tiles)} tiles")
    t0 = time.time()
    total = {"buildings": 0, "bad": 0, "road_m": 0.0, "bytes": 0, "tris": 0}
    built = []
    if a.chunk_deg:
        # Whole-country mode: resumable chunks, each loaded on its own so memory stays small.
        chunks = []
        x = bbox[0]
        while x < bbox[2]:
            y = bbox[1]
            while y < bbox[3]:
                c = (round(x, 4), round(y, 4), round(min(x + a.chunk_deg, bbox[2]), 4), round(min(y + a.chunk_deg, bbox[3]), 4))
                if not (out / "chunks" / f"{c[0]:.2f}_{c[1]:.2f}.done").exists():
                    chunks.append(c)
                y += a.chunk_deg
            x += a.chunk_deg
        print(f"{len(chunks)} chunks to build")
        with ProcessPoolExecutor(max(1, a.workers)) as ex:
            res = list(ex.map(_work_chunk, [(str(cache), c, str(out)) for c in chunks]))
    elif a.workers <= 1:
        _init(cache)
        res = [_work((tiles, out))]
    else:
        chunks = [tiles[i::a.workers * 4] for i in range(a.workers * 4)]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(cache),)) as ex:
            res = list(ex.map(_work, [(c, str(out)) for c in chunks]))
    for done, st in res:
        built += done
        for k in ("buildings", "bad", "road_m", "bytes", "tris"):
            total[k] += st[k]
        total["on_road"] = total.get("on_road", 0) + st.get("on_road", 0)
        total["trimmed"] = total.get("trimmed", 0) + st.get("trimmed", 0)
        total["furn_tris"] = total.get("furn_tris", 0) + st.get("furn_tris", 0)
        for k, v in st.get("furn", {}).items():
            total.setdefault("furn", {})[k] = total.setdefault("furn", {}).get(k, 0) + v
        for k, v in st.items():
            if k.startswith("g3_"):
                total[k] = total.get(k, 0) + v
    (out / "index").mkdir(exist_ok=True)
    meta = {"name": name, "zoom": geo.ZOOM, "bbox": bbox, "tiles": sorted(built)}
    from . import extra_roads as XR
    credits = []                                # map credits beyond OSM/Overture used by this build
    if (Path(cache) / XR.FILE).exists():
        credits.append(XR.ATTRIBUTION)
    if (Path(cache) / G3.FILE).exists():
        credits.append(G3.ATTRIBUTION)
    if (Path(cache) / GH.FILE).exists():
        credits.append(GH.ATTRIBUTION)
    if credits:
        meta["credits"] = credits
    (out / "index" / f"{name}.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(f"built {len(built)} tiles in {time.time()-t0:.0f}s: {total['buildings']:,} buildings "
          f"({total['bad']} skipped), {total['road_m']/1000:.0f} km of road, {total['tris']:,} triangles, "
          f"{total['bytes']/1e6:.1f} MB; {total.get('on_road', 0):,} footprints on roads left out, {total.get('trimmed', 0):,} trimmed to the road edge; "
          f"{total.get('furn_tris', 0):,} triangles of street furniture {dict(sorted(total.get('furn', {}).items()))}; "
          f"GRID3 {dict(sorted((k, v) for k, v in total.items() if k.startswith('g3_')))}")


if __name__ == "__main__":
    sys.exit(main())
