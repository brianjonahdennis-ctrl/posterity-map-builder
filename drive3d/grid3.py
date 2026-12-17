"""GRID3 Nigeria points in the game: settlement names, named facilities and filling stations.

Source: GRID3 Nigeria (https://grid3.org), CC BY 4.0. Credit: "GRID3 Nigeria; CIESIN, Columbia University"
(ATTRIBUTION below; build.py writes it into each build's index credits). Only point layers are used: the
GRID3 roads and settlement extents are CC BY-SA and are NOT used.

Offline prep (on the Mac, once; the result goes to R2 as nigeria/v1/cache/grid3.parquet):
  python -m drive3d.grid3 --src <folder with the GRID3 downloads> --out .cache/nigeria/grid3.parquet

The GRID3 downloads, as published (shapefiles in zips, one GeoPackage, one GeoJSON):
  settlements.zip  ~292k named settlement points       -> kind "settlement"
  health.gpkg      ~70k health facilities               -> "hospital"
  schools.zip      ~108k schools                        -> "school"
  churches.zip, mosques.zip, markets.zip                -> "church", "mosque", "market"
  fuel.zip         ~7k filling stations                 -> "fuel" (name dropped: see below)
  police.zip, fire.zip, post.geojson, government.zip, factories.zip, substations.zip
                                                        -> "police", "fire", "post", "government", "factory",
                                                           "substation"
grid3.parquet columns (one row per point, sorted by zoom-10 block so bbox reads stay cheap):
  kind (str), name (str or null), sub (str: a short class, below), id (str: 12 hex of the GRID3 global id;
  null for settlements), lon, lat (float64; read() filters on them)
  sub: settlement "p" = the primary point of its settlement; hospital "1".."3" = primary/secondary/tertiary;
       school "primary"/"secondary"/...; government "federal"/"state"/"local"; fuel "n" = GRID3 had a name.
Filling stations keep no name at all: the game shows generic invented station brands (brand()), never a real
company's name or colours, whatever the source attribute says.

Build time (build.py): facilities are matched to the building outline they sit on (or the nearest within
archetypes.MATCH_M) where Overture places left that building plain; unmatched ones still get a name label,
and an unmatched filling station gets a whole forecourt (canopy, pumps, kiosk) at its point. Settlement names
merge with Overture's localities and neighbourhoods into the tile's "st" list for the HUD and the map.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import struct
import zipfile
from pathlib import Path

FILE = "grid3.parquet"
ATTRIBUTION = "Place names and facilities: GRID3 Nigeria; CIESIN, Columbia University (CC BY 4.0)"

# Kinds a building can be drawn as (archetypes.BUILDERS) and the label colour group (build.LABEL_CATS letters).
FACILITY_KINDS = ("hospital", "school", "church", "mosque", "market", "fuel", "police", "fire", "post",
                  "government", "factory", "substation")
LABEL_GROUP = {"hospital": "h", "school": "e", "church": "w", "mosque": "w", "market": "m", "fuel": "g",
               "police": "p", "fire": "p", "post": "b", "government": "b", "factory": "o", "substation": "o"}
# Which kind wins when two points want the same building (lower first); then the GRID3 id.
PRIORITY = {k: i for i, k in enumerate(("hospital", "police", "fire", "fuel", "market", "mosque", "church",
                                        "school", "post", "government", "factory", "substation"))}

NIGERIA = (2.6, 4.2, 14.8, 14.0)

# ---------------------------------------------------------------------------------------- invented fuel brands
# Made-up station brands for the game (Hydra: no real brands or logos). Names and colours are invented and are
# deliberately unlike the colours of the big Nigerian marketers. canopy band colour, kiosk trim colour.
BRANDS = [
    ("Kestrel Fuels", (0.05, 0.50, 0.52), (0.90, 0.90, 0.86)),
    ("Sunbird Petrol", (0.55, 0.20, 0.52), (0.95, 0.80, 0.30)),
    ("Palmline Energy", (0.36, 0.42, 0.14), (0.90, 0.86, 0.74)),
    ("Riverbend Fuel", (0.12, 0.30, 0.48), (0.86, 0.50, 0.20)),
    ("Ironwood Petroleum", (0.42, 0.24, 0.16), (0.88, 0.84, 0.70)),
    ("Bluehill Pumps", (0.22, 0.24, 0.30), (0.30, 0.75, 0.85)),
    ("Hornbill Oil", (0.60, 0.36, 0.08), (0.20, 0.20, 0.22)),
    ("Zenkora Energy", (0.30, 0.18, 0.40), (0.55, 0.85, 0.55)),
]


def brand(key: str):
    """(name, band colour, trim colour) of the invented brand for a station, stable per station."""
    h = 2166136261
    for ch in str(key).encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return BRANDS[h % len(BRANDS)]


def brand_named(name):
    """The brand tuple whose name this is (a station's colours follow its name), else brand(name)."""
    for b in BRANDS:
        if b[0] == name:
            return b
    return brand(name or "")


# Names of real fuel marketers: never shown, whatever Overture or GRID3 calls a station.
REAL_FUEL_BRANDS = ("nnpc", "total", "mobil", "oando", "conoil", "forte", "mrs", "ardova", "eterna", "nipco",
                    "rainoil", "bovas", "matrix", "a.a. rano", "aa rano", "rano", "northwest", "emadeb",
                    "pinnacle", "ascon", "shafa", "masters energy", "fatgbems", "petrocam", "salbas", "sobaz",
                    "ammasco", "optima", "dozzy", "capital oil", "chipet", "texaco", "chevron", "shell", "agip",
                    "african petroleum", " ap ", "mainland", "integrated", "heyden", "eunisell", "keonamex",
                    "fynefield", "rahamaniyya", "sahara", "puma", "ibeto", "obat", "a-z", "bobby", "dangote")


# ---------------------------------------------------------------------------------------- names

_WS = re.compile(r"\s+")
_JUNK = {"", "unknown", "none", "nil", "n/a", "na", "null", "no name", "unnamed", "0", "-"}


def clean(name):
    if name is None:
        return None
    s = _WS.sub(" ", str(name).replace("\x00", " ")).strip(" .,;:-_")
    if s.lower() in _JUNK or not re.search(r"[A-Za-z]", s):
        return None
    if s.isupper() or s.islower():          # SHOUTED or lower case: Title Case, keeping short words lower
        s = " ".join(w if w.lower() in ("of", "and", "the") and i else w.capitalize() for i, w in enumerate(s.split()))
    return s[:60]


_STOP = {"the", "of", "and", "a", "st", "saint", "nig", "ltd", "limited", "nigeria"}


def norm(name):
    """Comparable form: lower case letters and digits, common words dropped."""
    t = re.findall(r"[a-z0-9]+", (name or "").lower())
    return " ".join(w for w in t if w not in _STOP)


def similar(a, b):
    """Same place by name: equal after norm(), or one name's words inside the other's (2+ words), or most of
    the distinctive words shared."""
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    wa, wb = set(na.split()), set(nb.split())
    generic = {"church", "mosque", "school", "primary", "secondary", "market", "hospital", "clinic", "health",
               "centre", "center", "station", "police", "post", "office", "juma", "jumaat", "masjid", "central",
               "community", "general", "comprehensive", "high", "junior", "senior", "nursery", "model"}
    da, db = wa - generic, wb - generic
    if not da or not db:
        return False
    inter = da & db
    # one shared word is enough only for short names ("Dunia Hospital" / "Dunia Specialist Hospital"); longer
    # names must share two ("Ogba Central Mosque" is not "Ogba Ashade Royal Palace")
    return len(inter) >= max(1, min(len(da), len(db)) * 0.6) and (len(inter) >= 2 or max(len(da), len(db)) <= 2)


# ---------------------------------------------------------------------------------------- readers (no GDAL)

def _dbf(f):
    """Rows of a dBASE file (open binary stream) as dicts of stripped strings."""
    h = f.read(32)
    nrec, hlen, rlen = struct.unpack("<IHH", h[4:12])
    rest = f.read(hlen - 32)
    fields = []
    for i in range(0, len(rest) - 1, 32):
        d = rest[i:i + 32]
        if d[0] == 0x0D:
            break
        fields.append((d[:11].split(b"\0")[0].decode("ascii", "replace"), d[16]))
    for _ in range(nrec):
        r = f.read(rlen)
        if len(r) < rlen:
            break
        off, row = 1, {}
        for nm, ln in fields:
            row[nm] = r[off:off + ln].decode("utf-8", "replace").strip()
            off += ln
        row["_deleted"] = r[:1] == b"*"
        yield row


def _shp_points(f):
    """(x, y) of each record of a point shapefile (open binary stream), in record order."""
    f.read(100)
    while True:
        h = f.read(8)
        if len(h) < 8:
            return
        _, clen = struct.unpack(">ii", h)
        body = f.read(clen * 2)
        st = struct.unpack("<i", body[:4])[0]
        if st in (1, 11, 21):
            yield struct.unpack("<dd", body[4:20])
        elif st in (8, 18, 28) and struct.unpack("<i", body[36:40])[0] > 0:     # multipoint: first point
            yield struct.unpack("<dd", body[40:56])
        else:
            yield (float("nan"), float("nan"))


def read_shapefile_zip(path):
    """[(lon, lat, row)] from a zipped point shapefile (WGS84)."""
    z = zipfile.ZipFile(path)
    names = z.namelist()
    shp = next(n for n in names if n.lower().endswith(".shp"))
    dbf = next(n for n in names if n.lower().endswith(".dbf"))
    prj = next((n for n in names if n.lower().endswith(".prj")), None)
    if prj and "GCS_WGS_1984" not in z.read(prj).decode("ascii", "replace") and "WGS" not in z.read(prj).decode("ascii", "replace"):
        raise SystemExit(f"{path}: not in WGS84 lon/lat")
    with z.open(shp) as fs, z.open(dbf) as fd:
        return [(x, y, row) for (x, y), row in zip(_shp_points(fs), _dbf(fd)) if not row["_deleted"]]


def read_gpkg_health(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    t = con.execute("select table_name from gpkg_contents where data_type='features'").fetchone()[0]
    cols = [r[1] for r in con.execute(f'pragma table_info("{t}")')]
    want = [c for c in ("longitude", "latitude", "unique_id", "facility_name", "facility_level", "functional")
            if c in cols]
    out = []
    for r in con.execute(f'select {",".join(want)} from "{t}"'):
        row = dict(zip(want, r))
        out.append((row.get("longitude"), row.get("latitude"), row))
    return out


def read_geojson(path):
    d = json.loads(Path(path).read_text())
    out = []
    for ft in d["features"]:
        g = ft.get("geometry") or {}
        if g.get("type") != "Point":
            continue
        x, y = g["coordinates"][:2]
        out.append((x, y, ft.get("properties") or {}))
    return out


# ---------------------------------------------------------------------------------------- layers

def _short_id(s):
    h = re.sub(r"[^0-9a-fA-F]", "", s or "")
    return h[:12].lower() if len(h) >= 12 else None


def _health_level(v):
    v = (v or "").lower()
    return "3" if "tertiary" in v else "2" if "secondary" in v else "1"


def _gov_level(v):
    v = (v or "").lower()
    return "federal" if "federal" in v else "state" if "state" in v else "local" if "local" in v else ""


def _fire_name(r):
    lga = clean(r.get("lga_name"))
    return f"{lga} Fire Station" if lga else "Fire Station"


def _market_name(r):
    n = clean(r.get("market_nam"))
    if n:
        return n
    s = clean(r.get("mrkt_setnm"))
    return f"{s} Market" if s else None


# file, kind, reader, name(row), sub(row), id(row)
LAYERS = [
    ("settlements.zip", "settlement", "shp", lambda r: clean(r.get("set_name")),
     lambda r: "p" if r.get("is_primary", "").lower() == "yes" else "", lambda r: r.get("globalid")),
    ("health.gpkg", "hospital", "gpkg", lambda r: clean(r.get("facility_name")),
     lambda r: _health_level(r.get("facility_level")), lambda r: r.get("unique_id")),
    ("schools.zip", "school", "shp", lambda r: clean(r.get("name")),
     lambda r: (r.get("category") or "").lower()[:12], lambda r: r.get("globalid")),
    ("churches.zip", "church", "shp", lambda r: clean(r.get("name")), lambda r: "", lambda r: r.get("globalid")),
    ("mosques.zip", "mosque", "shp", lambda r: clean(r.get("name")), lambda r: "", lambda r: r.get("globalid")),
    ("markets.zip", "market", "shp", _market_name, lambda r: (r.get("set_type") or "").lower(),
     lambda r: r.get("globalid")),
    # Filling stations: the name is dropped on purpose (real brands); "n" only records that it had one.
    ("fuel.zip", "fuel", "shp", lambda r: None, lambda r: "n" if clean(r.get("poi_name")) else "",
     lambda r: r.get("globalid")),
    ("police.zip", "police", "shp", lambda r: clean(r.get("plc_st_nam")), lambda r: "", lambda r: r.get("globalid")),
    ("fire.zip", "fire", "shp", _fire_name, lambda r: "", lambda r: r.get("global_id")),
    ("post.geojson", "post", "geojson", lambda r: clean(r.get("postoffc_n")), lambda r: "", lambda r: r.get("globalid")),
    ("government.zip", "government", "shp", lambda r: clean(r.get("poi_name")),
     lambda r: _gov_level(r.get("category")), lambda r: r.get("globalid")),
    ("factories.zip", "factory", "shp", lambda r: clean(r.get("fctry_st_n")),
     lambda r: "" if (r.get("fctry_st_s") or "").lower() in ("", "in use") else "disused",
     lambda r: r.get("globalid")),
    ("substations.zip", "substation", "shp", lambda r: clean(r.get("ecity_nam")), lambda r: "",
     lambda r: r.get("globalid")),
]


def prep(src: Path, out: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from . import geo

    rows = []
    for fname, kind, how, fname_fn, sub_fn, id_fn in LAYERS:
        p = src / fname
        if not p.exists():
            print(f"  {fname}: missing, skipped")
            continue
        recs = read_shapefile_zip(p) if how == "shp" else read_gpkg_health(p) if how == "gpkg" else read_geojson(p)
        n0, seen, kept = len(recs), {}, 0
        for x, y, r in recs:
            try:
                lon, lat = float(x), float(y)
            except (TypeError, ValueError):
                continue
            if not (NIGERIA[0] <= lon <= NIGERIA[2] and NIGERIA[1] <= lat <= NIGERIA[3]):
                continue
            name = fname_fn(r)
            if name is None and kind not in ("fuel",):
                continue
            # exact duplicates (same kind, same name, within ~30 m) are dropped
            key = (norm(name), round(lat * 3000), round(lon * 3000))
            if key in seen:
                continue
            seen[key] = 1
            sid = None if kind == "settlement" else (
                _short_id(id_fn(r)) or f"{geo.stable_hash(f'{kind}{lon:.6f}{lat:.6f}'):08x}")
            rows.append((geo.tile_of(lon, lat, 10), kind, name, sub_fn(r) or "", sid, round(lon, 7), round(lat, 7)))
            kept += 1
        print(f"  {fname:18s} {kind:11s} {n0:7,} points, {kept:7,} kept")
    rows.sort(key=lambda t: (t[0], t[6], t[5], t[1], t[4]))
    tbl = pa.table({
        "kind": pa.array([r[1] for r in rows], pa.string()),
        "name": pa.array([r[2] for r in rows], pa.string()),
        "sub": pa.array([r[3] for r in rows], pa.string()),
        "id": pa.array([r[4] for r in rows], pa.string()),
        "lon": pa.array([r[5] for r in rows], pa.float64()),
        "lat": pa.array([r[6] for r in rows], pa.float64()),
    })
    tbl = tbl.replace_schema_metadata({"source": "GRID3 Nigeria (grid3.org) point layers", "licence": "CC BY 4.0",
                                       "attribution": ATTRIBUTION})
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, out, compression="zstd", row_group_size=8192)
    print(f"wrote {out}: {len(rows):,} points, {out.stat().st_size / 1e6:.1f} MB")


# ---------------------------------------------------------------------------------------- build time

def read(cache: Path, bbox=None, kinds=None):
    """Rows of grid3.parquet in bbox (lon/lat) as a pyarrow table, or None when the file is not there."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    p = Path(cache) / FILE
    if not p.exists():
        return None
    f = None
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        f = (pc.field("lon") >= x0) & (pc.field("lon") <= x1) & (pc.field("lat") >= y0) & (pc.field("lat") <= y1)
    if kinds is not None:
        k = pc.field("kind").isin(list(kinds))
        f = k if f is None else f & k
    return ds.dataset(str(p), format="parquet").to_table(filter=f)


_CODE = re.compile(r"^(?:[A-Za-z]\d*|\d+[A-Za-z]?|[IVX]+|I{1,3}[AB]?)$")


def settlement_name(name):
    """A settlement name fit for the HUD: GRID3's ward sub-codes dropped ("Kofar Marusa A 1" -> "Kofar Marusa"),
    and None for street-level descriptions ("Zanguna Layin Gidan Alhaji Marwana": more than 4 words or 30
    letters), which name a lane, not a place."""
    if not name:
        return None
    w = name.split()
    while len(w) > 1 and _CODE.match(w[-1]):
        w.pop()
    if len(w) > 4 or len(" ".join(w)) > 30:
        return None
    return " ".join(w)


OVERTURE_SIZE = {"megacity": 3, "city": 3, "town": 2, "suburb": 1, "village": 1, "hamlet": 0,
                 "neighborhood": 1, "macrohood": 2, "microhood": 0}


def settlements(cache: Path, bbox, proj, building_tree=None):
    """Named settlements of the loaded area, Overture's first, GRID3's where Overture has no such name nearby:
    list of (x, z, name, size 0..3, source "o"|"g") in world metres, sorted (deterministic)."""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import shapely

    def read_div(path, cols, extra=None):
        d = ds.dataset(str(path), format="parquet")
        f = None
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            f = ((pc.field("bbox", "xmax") >= x0) & (pc.field("bbox", "xmin") <= x1) &
                 (pc.field("bbox", "ymax") >= y0) & (pc.field("bbox", "ymin") <= y1))
        if extra is not None:
            f = extra if f is None else f & extra
        return d.to_table(columns=cols, filter=f)

    out = []
    dv = cache / "divisions.parquet"
    if dv.exists():
        t = read_div(dv, ["names", "subtype", "class", "geometry"],
                 pc.field("subtype").isin(["locality", "neighborhood", "macrohood", "microhood"]))
        g = shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False))
        for nm, st, cl, pt in zip(t.column("names").to_pylist(), t.column("subtype").to_pylist(),
                                  t.column("class").to_pylist(), g):
            name = clean((nm or {}).get("primary"))
            if not name or pt is None or pt.geom_type != "Point":
                continue
            size = OVERTURE_SIZE.get(cl, OVERTURE_SIZE.get(st, 1))
            out.append([pt.x, pt.y, name, size, "o"])
    t = read(cache, bbox, ["settlement"])
    if t is not None:
        for name, sub, lon, lat in zip(t.column("name").to_pylist(), t.column("sub").to_pylist(),
                                       t.column("lon").to_pylist(), t.column("lat").to_pylist()):
            name = settlement_name(name)
            if name:
                out.append([lon, lat, name, 1 if sub == "p" else 0, "g"])
    if not out:
        return []
    xy = proj(np.array([[o[0], o[1]] for o in out], dtype=float))
    for o, (x, z) in zip(out, xy):
        o[0], o[1] = float(x), float(z)
    # Size from the buildings around the point (300 m): a city quarter is 3, a few houses 0.
    if building_tree is not None:
        pts = shapely.points(xy)
        circles = shapely.buffer(pts, 300.0, quad_segs=4)
        hit_c, _ = building_tree.query(circles)
        cnt = np.bincount(hit_c, minlength=len(out))
        for o, c in zip(out, cnt):
            o[3] = max(o[3], 3 if c >= 1500 else 2 if c >= 400 else 1 if c >= 60 else 0)
    # Overture first (stable order), then GRID3 points in a stable order; a GRID3 name is dropped where Overture
    # or an earlier GRID3 point has the same name within 3 km, or any kept name stands within 400 m.
    order = sorted(range(len(out)), key=lambda i: (out[i][4] != "o", -out[i][3], out[i][2], round(out[i][0], 1), round(out[i][1], 1)))
    kept, by_name, cell = [], {}, {}
    for i in order:
        x, z, name, size, src = out[i]
        key = norm(name)
        if not key:
            continue
        if any((x - a) ** 2 + (z - b) ** 2 < 3000.0 ** 2 for a, b in by_name.get(key, [])):
            continue
        if src == "g":
            cx, cz = int(x // 400), int(z // 400)
            close = False
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for a, b in cell.get((cx + dx, cz + dz), []):
                        if (x - a) ** 2 + (z - b) ** 2 < 400.0 ** 2:
                            close = True
            if close:
                continue
        by_name.setdefault(key, []).append((x, z))
        cell.setdefault((int(x // 400), int(z // 400)), []).append((x, z))
        kept.append((x, z, name, size, src))
    return kept


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="folder with the GRID3 downloads")
    ap.add_argument("--out", required=True, help="grid3.parquet to write")
    a = ap.parse_args(argv)
    prep(Path(a.src), Path(a.out))


if __name__ == "__main__":
    main()
