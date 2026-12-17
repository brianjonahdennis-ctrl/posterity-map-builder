"""Download OpenStreetMap-based map data for a bounding box from Overture Maps (public, no account).

Overture's buildings, roads and water come from OpenStreetMap (plus Google/Microsoft footprints for
buildings OSM hasn't mapped yet, which matters a lot in Nigeria). Licence: ODbL / CDLA, attribution
"OpenStreetMap contributors, Overture Maps Foundation" is shown in the game's credits.

Usage:
  python -m drive3d.fetch --area madalla-zuma          # one test area from areas.json
  python -m drive3d.fetch --bbox 2.6,4.2,14.75,13.95 --name nigeria   # the whole country (several GB, ~1-2 h)

Writes .cache/<name>/{buildings,segments,connectors,water}.parquet. Re-running skips files that exist.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq

RELEASE = os.environ.get("OVERTURE_RELEASE", "2026-11-18.0")
BUCKET = "overturemaps-us-west-2"
HERE = Path(__file__).resolve().parent.parent

THEMES = {
    "buildings": ("buildings/type=building",
                  ["id", "height", "num_floors", "class", "subtype", "roof_shape", "roof_color", "facade_color",
                   "is_underground", "has_parts", "geometry", "bbox"]),
    "segments": ("transportation/type=segment",
                 ["id", "subtype", "class", "subclass", "connectors", "road_surface", "road_flags", "width_rules",
                  "level_rules", "access_restrictions", "geometry", "bbox"]),
    "connectors": ("transportation/type=connector", ["id", "geometry", "bbox"]),
    "water": ("base/type=water", ["id", "subtype", "class", "is_intermittent", "geometry", "bbox"]),
}


def s3fs() -> pafs.S3FileSystem:
    kw = dict(anonymous=True, region="us-west-2", connect_timeout=30, request_timeout=180)  # slow links (phone data)
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        p = urlparse(proxy)
        opts = {"scheme": p.scheme, "host": p.hostname, "port": p.port}
        if p.username:
            opts.update(username=p.username, password=p.password or "")
        kw["proxy_options"] = opts
    return pafs.S3FileSystem(**kw)


def fetch_rail(bbox, name: str, out_root: Path | None = None) -> Path:
    """Railway lines (Overture transportation segments, subtype rail): id, class, level rules, geometry.
    Writes .cache/<name>/rail.parquet. Used for track geometry and the trains that run on it."""
    out = (out_root or HERE / ".cache") / name
    dest = out / "rail.parquet"
    if dest.exists():
        print(f"  rail: cached ({dest})")
        return dest
    t = time.time()
    dset = ds.dataset(f"{BUCKET}/release/{RELEASE}/theme=transportation/type=segment/", filesystem=s3fs(), format="parquet")
    flt = bbox_filter(bbox) & (pc.field("subtype") == "rail")
    cols = {"id": pc.field("id"), "class": pc.field("class"), "level_rules": pc.field("level_rules"),
            "name": pc.field("names", "primary"), "geometry": pc.field("geometry"), "bbox": pc.field("bbox")}
    tmp = dest.with_suffix(".part")
    writer, n = None, 0
    for batch in dset.to_batches(columns=cols, filter=flt, batch_size=65536):
        if batch.num_rows == 0:
            continue
        if writer is None:
            writer = pq.ParquetWriter(tmp, batch.schema, compression="zstd")
        writer.write_batch(batch)
        n += batch.num_rows
    if writer:
        writer.close()
        os.replace(tmp, dest)
    print(f"  rail: {n:,} segments in {time.time() - t:.0f}s")
    return dest


def fetch_road_names(bbox, name: str, out_root: Path | None = None) -> Path:
    """Street names for roads already fetched: id + primary name only (small), same release and filter
    as segments.parquet, so ids match. Writes .cache/<name>/segment_names.parquet."""
    out = (out_root or HERE / ".cache") / name
    dest = out / "segment_names.parquet"
    if dest.exists():
        print(f"  segment_names: cached ({dest})")
        return dest
    t = time.time()
    fs = s3fs()
    dset = ds.dataset(f"{BUCKET}/release/{RELEASE}/theme=transportation/type=segment/", filesystem=fs, format="parquet")
    flt = bbox_filter(bbox) & (pc.field("subtype") == "road") & pc.field("names", "primary").is_valid()
    cols = {"id": pc.field("id"), "name": pc.field("names", "primary")}
    tmp = dest.with_suffix(".part")
    writer, n = None, 0
    for batch in dset.to_batches(columns=cols, filter=flt, batch_size=65536):
        if batch.num_rows == 0:
            continue
        if writer is None:
            writer = pq.ParquetWriter(tmp, batch.schema, compression="zstd")
        writer.write_batch(batch)
        n += batch.num_rows
    if writer:
        writer.close()
        tmp.rename(dest)
    print(f"  segment_names: {n:,} named roads in {time.time() - t:.0f}s")
    return dest


def _stream(dset, cols, flt, dest: Path, label: str):
    """Write the rows of dset matching flt (columns `cols`) to dest via a .part file; returns rows written."""
    t = time.time()
    tmp = dest.with_name(dest.name + f".{os.getpid()}.part")
    writer, n = None, 0
    for batch in dset.to_batches(columns=cols, filter=flt, batch_size=65536):
        if batch.num_rows == 0:
            continue
        if writer is None:
            writer = pq.ParquetWriter(tmp, batch.schema, compression="zstd")
        writer.write_batch(batch)
        n += batch.num_rows
    if writer is None:
        return 0
    writer.close()
    os.replace(tmp, dest)
    print(f"  {label}: {n:,} rows in {time.time() - t:.0f}s", flush=True)
    return n


def fetch_power(bbox, name: str, out_root: Path | None = None) -> Path:
    """Power infrastructure (Overture base/infrastructure, subtype power: lines, minor lines, towers, poles,
    substations...) for the high-voltage lines and pylons in furniture.py. Writes .cache/<name>/power.parquet."""
    dest = (out_root or HERE / ".cache") / name / "power.parquet"
    if dest.exists():
        print(f"  power: cached ({dest})")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dset = ds.dataset(f"{BUCKET}/release/{RELEASE}/theme=base/type=infrastructure/", filesystem=s3fs(), format="parquet")
    cols = {"id": pc.field("id"), "subtype": pc.field("subtype"), "class": pc.field("class"),
            "height": pc.field("height"), "names": pc.field("names"), "geometry": pc.field("geometry"),
            "bbox": pc.field("bbox")}
    _stream(dset, cols, bbox_filter(bbox) & (pc.field("subtype") == "power"), dest, "power")
    return dest


def fetch_divisions(bbox, name: str, out_root: Path | None = None, country: str = "NG") -> Path:
    """Towns and cities with population (Overture divisions, type division: points) for the town names and
    distances on km posts and direction signs. Writes .cache/<name>/divisions.parquet."""
    dest = (out_root or HERE / ".cache") / name / "divisions.parquet"
    if dest.exists():
        print(f"  divisions: cached ({dest})")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dset = ds.dataset(f"{BUCKET}/release/{RELEASE}/theme=divisions/type=division/", filesystem=s3fs(), format="parquet")
    cols = {"id": pc.field("id"), "names": pc.field("names"), "subtype": pc.field("subtype"), "class": pc.field("class"),
            "population": pc.field("population"), "country": pc.field("country"), "geometry": pc.field("geometry"),
            "bbox": pc.field("bbox")}
    _stream(dset, cols, bbox_filter(bbox) & (pc.field("country") == country), dest, "divisions")
    return dest


def bbox_filter(b):
    x0, y0, x1, y1 = b
    return ((pc.field("bbox", "xmax") >= x0) & (pc.field("bbox", "xmin") <= x1) &
            (pc.field("bbox", "ymax") >= y0) & (pc.field("bbox", "ymin") <= y1))


def fetch(bbox, name: str, themes=None, out_root: Path | None = None) -> Path:
    out = (out_root or HERE / ".cache") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "bbox.json").write_text(json.dumps({"bbox": list(bbox), "release": RELEASE}))
    fs = s3fs()
    for key, (path, cols) in THEMES.items():
        if themes and key not in themes:
            continue
        dest = out / f"{key}.parquet"
        if dest.exists():
            print(f"  {key}: cached ({dest})")
            continue
        t = time.time()
        dset = ds.dataset(f"{BUCKET}/release/{RELEASE}/theme={path}/", filesystem=fs, format="parquet")
        names = [f.name for f in dset.schema]
        use = [c for c in cols if c in names]
        flt = bbox_filter(bbox)
        if key == "segments":
            flt = flt & (pc.field("subtype") == "road")
        tmp = dest.with_suffix(".part")
        writer = None
        n = 0
        # Stream batch by batch so the whole-country run fits in memory.
        for batch in dset.to_batches(columns=use, filter=flt, batch_size=65536):
            if batch.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(tmp, batch.schema, compression="zstd")
            writer.write_batch(batch)
            n += batch.num_rows
        if writer is None:
            pq.write_table(pa.table({c: pa.array([], type=dset.schema.field(c).type) for c in use}), tmp)
        else:
            writer.close()
        tmp.rename(dest)
        print(f"  {key}: {n:,} rows in {time.time() - t:.0f}s")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", help="name from areas.json")
    ap.add_argument("--bbox", help="lon0,lat0,lon1,lat1")
    ap.add_argument("--name")
    ap.add_argument("--themes", help="comma list: buildings,segments,connectors,water")
    a = ap.parse_args(argv)
    if a.area:
        area = json.loads((HERE / "areas.json").read_text())[a.area]
        bbox, name = area["bbox"], a.area
    elif a.bbox:
        bbox, name = [float(v) for v in a.bbox.split(",")], a.name or "custom"
    else:
        ap.error("give --area or --bbox")
    print(f"Fetching Overture {RELEASE} for {name} {bbox}")
    fetch(bbox, name, a.themes.split(",") if a.themes else None)


if __name__ == "__main__":
    sys.exit(main())
