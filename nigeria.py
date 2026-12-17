"""Whole-Nigeria world build, in resumable blocks uploaded to Cloudflare R2 (bucket posterity-world).

Runs on this Mac or on the rented cloud machine (cloud/README.md). Steps (Hydra, 2026-12-16: Nigeria only,
sorted data, cities first, parallel workers, on a cloud machine):

  1. --fetch       Overture extract for Nigeria's box + street names + Nigeria's border (resumable)
  2. --partition   one pass that splits buildings by zoom-10 block, keeping only buildings in Nigeria
                   (border + 1 km), so each block later loads in seconds instead of scanning 7 GB
  3. build         blocks touching Nigeria only, ordered by distance to the big cities, N workers;
                   each block: build tiles -> pack -> upload -> delete local -> mark done in R2

A block is one zoom-10 tile = 32 x 32 game tiles (zoom 15), about 39 km across. Per block, two objects:
  nigeria/v1/10/<x10>/<y10>.bin       concatenated files, each still gzip
  nigeria/v1/10/<x10>/<y10>.idx.json  {"t": {"x/y": [offset, length]}, "r": {...}}
                                       t = tiles/15/x/y.glb.gz, r = roads/15/x/y.json (gzipped)
  nigeria/v1/state/<x10>_<y10>.json   done marker (stats); re-runs skip these
The game reads the index once per block, then each tile with an HTTP Range request (AssetSource.cs),
through the live server's read-only /world route.

Upload: S3 API with R2 keys from the environment (R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY),
or wrangler on the Mac when those are unset.

  python nigeria.py --fetch --partition            # prepare data
  python nigeria.py --plan                         # list blocks to build, cities first
  python nigeria.py --all --workers 12             # build everything (resumable)
  python nigeria.py --only 521,493 --no-upload     # one block, kept on disk (timing)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from drive3d import build, geo  # noqa: E402

DATA = Path(os.environ.get("NIGERIA_DATA", HERE / ".cache"))
CACHE = DATA / "nigeria"
WORK = DATA / "nigeria-blocks"
BUCKET = "posterity-world"
VERSION = os.environ.get("WORLD_VERSION", "v1")
PREFIX = f"nigeria/{VERSION}"
BOX = [2.6, 4.2, 14.75, 13.95]
WRANGLER = HERE.parents[1] / "testdrive/handoff/tools/wrangler/node_modules/.bin/wrangler"
PROXY = {"HTTPS_PROXY": "http://127.0.0.1:18080", "HTTP_PROXY": "http://127.0.0.1:18080"}
BORDER_MARGIN_DEG = 0.01   # ~1 km: keep border towns whole

# Built first, nearest first. Population centres (lat, lon).
CITIES = [
    ("Lagos", 6.52, 3.38), ("Abuja", 9.06, 7.49), ("Port Harcourt", 4.82, 7.03), ("Kano", 12.00, 8.52),
    ("Ibadan", 7.38, 3.94), ("Benin City", 6.34, 5.62), ("Enugu", 6.45, 7.51), ("Kaduna", 10.52, 7.44),
    ("Onitsha", 6.15, 6.79), ("Aba", 5.12, 7.37), ("Jos", 9.90, 8.86), ("Ilorin", 8.50, 4.55),
    ("Warri", 5.52, 5.75), ("Owerri", 5.48, 7.03), ("Calabar", 4.96, 8.33), ("Uyo", 5.04, 7.91),
    ("Abeokuta", 7.16, 3.35), ("Akure", 7.25, 5.19), ("Maiduguri", 11.85, 13.16), ("Zaria", 11.09, 7.72),
    ("Sokoto", 13.06, 5.24), ("Bauchi", 10.31, 9.84), ("Yola", 9.21, 12.48), ("Makurdi", 7.73, 8.54),
    ("Lokoja", 7.80, 6.74), ("Asaba", 6.20, 6.73), ("Osogbo", 7.77, 4.56), ("Minna", 9.61, 6.56),
]


# ------------------------------------------------------------------------------------------------ data

def fetch_all():
    from drive3d import fetch
    fetch.fetch(BOX, "nigeria", themes=["buildings", "segments", "water"], out_root=DATA)
    fetch.fetch_road_names(BOX, "nigeria", out_root=DATA)
    fetch.fetch_rail(BOX, CACHE.name, CACHE.parent)
    for get in OPTIONAL.values():
        get()
    lanes = CACHE / "osm_lanes.parquet"
    if not lanes.exists() and os.environ.get("R2_ENDPOINT"):
        # Road lanes/widths from OpenStreetMap (osm_lanes.mjs + osm_lanes_parquet in build.py), put in R2 once.
        _s3().download_file(BUCKET, "build/osm_lanes.parquet", str(lanes) + ".part")
        os.rename(str(lanes) + ".part", lanes)
        print("  osm lanes: fetched", flush=True)
    places = CACHE / "places.parquet"
    if not places.exists():
        # Named places (churches, mosques, schools, markets...) for real building types and mission pins.
        import pyarrow.dataset as ds, pyarrow.compute as pc, pyarrow.parquet as pq
        d = ds.dataset(f"{fetch.BUCKET}/release/{fetch.RELEASE}/theme=places/type=place/", filesystem=fetch.s3fs(), format="parquet")
        cols = {"id": pc.field("id"), "name": pc.field("names", "primary"), "category": pc.field("basic_category"),
                "confidence": pc.field("confidence"), "geometry": pc.field("geometry"), "bbox": pc.field("bbox")}
        w, n = None, 0
        for b in d.to_batches(columns=cols, filter=fetch.bbox_filter(BOX), batch_size=65536):
            if b.num_rows:
                w = w or pq.ParquetWriter(str(places) + ".part", b.schema, compression="zstd")
                w.write_batch(b); n += b.num_rows
        w.close(); os.rename(str(places) + ".part", places)
        print(f"  places: {n:,}", flush=True)
    dest = CACHE / "border.parquet"
    if not dest.exists():
        import pyarrow.dataset as ds, pyarrow.compute as pc, pyarrow.parquet as pq
        d = ds.dataset(f"{fetch.BUCKET}/release/{fetch.RELEASE}/theme=divisions/type=division_area/",
                       filesystem=fetch.s3fs(), format="parquet")
        tab = d.to_table(columns=["id", "country", "subtype", "class", "geometry"],
                         filter=(pc.field("country") == "NG") & (pc.field("subtype") == "country"))
        pq.write_table(tab, dest)
        print(f"  border: {tab.num_rows} rows", flush=True)


def border():
    """Nigeria's land border (lon/lat), with a small margin."""
    import pyarrow.parquet as pq, shapely
    t = pq.read_table(CACHE / "border.parquet")
    geoms = shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False))
    cls = t.column("class").to_pylist()
    land = [g for g, c in zip(geoms, cls) if c in (None, "land")] or list(geoms)
    return shapely.union_all(land).buffer(BORDER_MARGIN_DEG)


def partition():
    """Buildings in Nigeria, split by zoom-10 block: buildings_by_block/<x10>_<y10>/part-<n>.parquet."""
    import numpy as np, pyarrow as pa, pyarrow.parquet as pq, shapely
    src = CACHE / "buildings.parquet"
    out = CACHE / "buildings_by_block"
    done = out / ".done"
    if done.exists():
        print("partition: done already", flush=True)
        return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    ng = border()
    shapely.prepare(ng)
    f = pq.ParquetFile(src)
    n2 = 2 ** 10
    kept = 0
    t0 = time.time()
    for g in range(f.num_row_groups):
        t = f.read_row_group(g)
        bb = t.column("bbox").combine_chunks()
        cx = ((bb.field("xmin").to_numpy() + bb.field("xmax").to_numpy()) / 2)
        cy = ((bb.field("ymin").to_numpy() + bb.field("ymax").to_numpy()) / 2)
        inside = shapely.contains_xy(ng, cx, cy)
        if not inside.any():
            continue
        t = t.filter(pa.array(inside)); cx = cx[inside]; cy = cy[inside]
        bx = np.floor((cx + 180) / 360 * n2).astype(int)
        lat = np.radians(cy)
        by = np.floor((1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / math.pi) / 2 * n2).astype(int)
        key = bx * 10000 + by
        for k in np.unique(key):
            sel = key == k
            d = out / f"{k // 10000}_{k % 10000}"
            d.mkdir(exist_ok=True)
            pq.write_table(t.filter(pa.array(sel)), d / f"part-{g:05d}.parquet", compression="zstd")
        kept += len(cx)
        if g % 100 == 0:
            print(f"partition: group {g}/{f.num_row_groups}, {kept:,} buildings kept, {time.time()-t0:.0f}s", flush=True)
    done.write_text(str(kept))
    print(f"partition: {kept:,} buildings in Nigeria, {time.time()-t0:.0f}s", flush=True)


def blocks():
    """Blocks touching Nigeria, nearest-to-a-city first."""
    import shapely
    from shapely.geometry import box as sbox
    ng = border()
    shapely.prepare(ng)
    lon0, lat0, lon1, lat1 = ng.bounds
    x0, y0 = geo.tile_of(lon0, lat1, 10)
    x1, y1 = geo.tile_of(lon1, lat0, 10)
    out = []
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            b0, a0, b1, a1 = geo.tile_bounds(x, y, 10)
            if not ng.intersects(sbox(min(b0, b1), min(a0, a1), max(b0, b1), max(a0, a1))):
                continue
            clon, clat = (b0 + b1) / 2, (a0 + a1) / 2
            d = min(math.hypot((clon - lo) * math.cos(math.radians(la)), clat - la) for _, la, lo in CITIES)
            out.append((d, x, y))
    return [(x, y) for _, x, y in sorted(out)]


# ------------------------------------------------------------------------------------------------ build

# ------------------------------------------------------------------------------------------------ cloud data
# CACHE_FROM_R2=1 (GitHub Actions): the prepared source data lives in R2 under nigeria/v1/cache/ (cloud/
# cache_sync.py up, 2026-12-16). A runner downloads the small shared files once and, per block, only the
# building partitions of that block and its 8 neighbours, never the 7 GB national buildings file.
R2_CACHE = "nigeria/v1/cache/"
SHARED = ["bbox.json", "border.parquet", "osm_lanes.parquet", "places.parquet", "rail.parquet",
          "segment_names.parquet", "segments.parquet", "water.parquet"]


# Street furniture data (furniture.py), small: taken from the R2 cache when it holds them, else fetched straight
# from Overture's public bucket (anonymous S3, same release) on each runner. The build skips what is missing.
def _fetch_power():
    from drive3d import fetch
    fetch.fetch_power(BOX, CACHE.name, CACHE.parent)


def _fetch_divisions():
    from drive3d import fetch
    fetch.fetch_divisions(BOX, CACHE.name, CACHE.parent)


def _missing_roads():
    # Microsoft Road Detections conflated against Overture (drive3d/extra_roads.py), made offline on the Mac and
    # put in R2 by hand as nigeria/v1/cache/ms_missing_roads.parquet: it cannot be fetched on a runner.
    if not (CACHE / "ms_missing_roads.parquet").exists():
        print("  ms_missing_roads.parquet: not in the R2 cache; building without the extra roads", flush=True)


def _grid3():
    # GRID3 Nigeria points (drive3d/grid3.py: settlement names, facilities, filling stations), made offline on the
    # Mac with `python -m drive3d.grid3` and put in R2 by hand as nigeria/v1/cache/grid3.parquet.
    if not (CACHE / "grid3.parquet").exists():
        print("  grid3.parquet: not in the R2 cache; building without GRID3 places", flush=True)


def _ghsl():
    # GHSL building heights and settlement types (drive3d/ghsl.py), made offline on the Mac with
    # `python -m drive3d.ghsl` and put in R2 by hand as nigeria/v1/cache/ghsl_nigeria.npz.
    if not (CACHE / "ghsl_nigeria.npz").exists():
        print("  ghsl_nigeria.npz: not in the R2 cache; building with guessed heights", flush=True)


OPTIONAL = {"power.parquet": _fetch_power, "divisions.parquet": _fetch_divisions,
            "ms_missing_roads.parquet": _missing_roads, "grid3.parquet": _grid3, "ghsl_nigeria.npz": _ghsl}


def _manifest():
    return json.loads(_s3().get_object(Bucket=BUCKET, Key=R2_CACHE + "manifest.json")["Body"].read())["files"]


def _get(rel, size=None):
    dest = CACHE / rel
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".{os.getpid()}.part")
    _s3().download_file(BUCKET, R2_CACHE + rel, str(tmp))
    os.replace(tmp, dest)


def shared_data():
    """Shared source files, plus an empty buildings.parquet with the right schema (the loader reads only
    its schema when the per-block partition is there)."""
    import pyarrow.parquet as pq
    files = _manifest()
    for rel in SHARED:
        _get(rel, files.get(rel))
    for rel, get in OPTIONAL.items():
        try:
            if rel not in files:
                # uploaded after the last cache_sync.py manifest: use it when the object is there
                try:
                    files[rel] = _s3().head_object(Bucket=BUCKET, Key=R2_CACHE + rel)["ContentLength"]
                except Exception:
                    pass
            if rel in files:
                _get(rel, files[rel])
            else:
                get()
        except Exception as e:   # furniture data is optional: build without it rather than not at all
            print(f"  {rel}: not available ({e!r:.200}); building without it", flush=True)
    stub = CACHE / "buildings.parquet"
    if not stub.exists():
        first = next(r for r in files if r.startswith("buildings_by_block/") and r.endswith(".parquet"))
        _get(first, files[first])
        pq.write_table(pq.read_schema(CACHE / first).empty_table(), stub)
    (CACHE / "buildings_by_block").mkdir(exist_ok=True)
    return files


def block_data(x10, y10, files):
    for x in (x10 - 1, x10, x10 + 1):
        for y in (y10 - 1, y10, y10 + 1):
            for rel, size in files.items():
                if rel.startswith(f"buildings_by_block/{x}_{y}/"):
                    _get(rel, size)


def block_tiles(x10, y10):
    return [(x10 * 32 + i, y10 * 32 + j) for j in range(32) for i in range(32)]


def build_block(job):
    """Worker: load only this block's rows (+ margin), build its tiles, pack them into one archive."""
    x10, y10 = job[:2]
    if len(job) > 2 and job[2]:
        block_data(x10, y10, job[2])
    lon0, lat0, lon1, lat1 = geo.tile_bounds(x10, y10, 10)
    lo, hi = min(lat0, lat1), max(lat0, lat1)
    m = 0.03
    out = WORK / f"{x10}_{y10}"
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.time()
    build._init(str(CACHE), (lon0 - m, lo - m, lon1 + m, hi + m))
    if len(build._G["B"]["geom"]) == 0 and len(build._G["Sg"]["geom"]) == 0:
        return {"block": [x10, y10], "empty": True, "secs": round(time.time() - t0)}
    load_s = time.time() - t0
    done, st = build._work((block_tiles(x10, y10), str(out)))
    idx = {"t": {}, "r": {}}
    archive = out / "block.bin"
    with archive.open("wb") as fo:
        for tx, ty in done:
            for kind, rel in (("t", f"tiles/15/{tx}/{ty}.glb.gz"), ("r", f"roads/15/{tx}/{ty}.json")):
                p = out / rel
                if not p.exists():
                    continue
                data = p.read_bytes()
                if kind == "r":
                    data = gzip.compress(data, 9)
                idx[kind][f"{tx}/{ty}"] = [fo.tell(), len(data)]
                fo.write(data)
    # The archive gets its own name from its content, and the index names it: a rebuild never overwrites bytes a
    # phone is reading, and a phone holding an old index keeps reading the old archive it describes (2026-12-17:
    # tiles failed while the nationwide rebuild replaced <y>.bin under a cached index).
    digest = hashlib.sha1(archive.read_bytes()).hexdigest()[:12]
    # Digits only: the live server (posterity-live, src/world.ts) serves nigeria/vN/10/<x>/<digits>.bin names only.
    idx["bin"] = f"{y10}{int(digest, 16) % 10 ** 12:012d}.bin"
    (out / "block.idx.json").write_text(json.dumps(idx, separators=(",", ":")))
    for d in ("tiles", "roads"):
        shutil.rmtree(out / d, ignore_errors=True)
    return {"block": [x10, y10], "empty": False, "tiles": len(idx["t"]), "buildings": st["buildings"],
            "bad": st["bad"], "road_km": round(st["road_m"] / 1000), "tris": st["tris"],
            "mb": round(archive.stat().st_size / 1e6, 1), "load_s": round(load_s), "secs": round(time.time() - t0)}


# ------------------------------------------------------------------------------------------------ R2

def _s3():
    import boto3
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto",
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])


def put(key, path=None, body=None, ctype="application/octet-stream"):
    if os.environ.get("R2_ENDPOINT"):
        s3 = _s3()
        for attempt in range(5):
            try:
                if path is not None:
                    s3.upload_file(str(path), BUCKET, key, ExtraArgs={"ContentType": ctype})
                else:
                    s3.put_object(Bucket=BUCKET, Key=key, Body=body, ContentType=ctype)
                return
            except Exception as e:  # network blips: retry with backoff
                if attempt == 4:
                    raise
                print(f"upload retry {key}: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
    else:
        tmp = None
        if path is None:
            tmp = WORK / f"_{key.replace('/', '_')}"
            tmp.write_bytes(body); path = tmp
        env = {**os.environ, **PROXY}
        r = subprocess.run([str(WRANGLER), "r2", "object", "put", f"{BUCKET}/{key}", "--file", str(path),
                            "--content-type", ctype, "--remote"], env=env, capture_output=True, text=True, cwd=str(WORK))
        if tmp:
            tmp.unlink(missing_ok=True)
        if r.returncode:
            raise RuntimeError(f"upload failed {key}: {r.stderr[-400:]}")


# Done markers. "state2" since 2026-12-16 (overpass railings and pillars, railway tracks): blocks with
# only an old "state" marker are built again so the whole country has them.
STATE = "state9"   # state9: GHSL building heights and settlement types (2026-12-17); state8: kerb cuts, GRID3, compound walls, lamps on smaller streets


def done_blocks():
    """Blocks already finished (markers in R2, or local markers without R2 keys)."""
    out = set()
    if os.environ.get("R2_ENDPOINT"):
        pg = _s3().get_paginator("list_objects_v2")
        for page in pg.paginate(Bucket=BUCKET, Prefix=f"{PREFIX}/{STATE}/"):
            for o in page.get("Contents", []):
                x, y = o["Key"].rsplit("/", 1)[1].split(".")[0].split("_")
                out.add((int(x), int(y)))
    else:
        for f in (WORK / STATE).glob("*.json"):
            x, y = f.stem.split("_"); out.add((int(x), int(y)))
    return out


def finish(res, upload):
    x10, y10 = res["block"]
    if not res["empty"] and upload:
        d = WORK / f"{x10}_{y10}"
        name = json.loads((d / "block.idx.json").read_text())["bin"]
        put(f"{PREFIX}/10/{x10}/{name}", d / "block.bin")                 # new, immutable: before the index
        put(f"{PREFIX}/10/{x10}/{y10}.bin", d / "block.bin")              # old app builds still read this name
        put(f"{PREFIX}/10/{x10}/{y10}.idx.json", d / "block.idx.json", ctype="application/json")
        shutil.rmtree(d, ignore_errors=True)
        res["uploaded"] = True
    if upload:
        marker = json.dumps({**res, "at": time.strftime("%Y-%m-%d %H:%M:%S")}).encode()
        if os.environ.get("R2_ENDPOINT"):
            put(f"{PREFIX}/{STATE}/{x10}_{y10}.json", body=marker, ctype="application/json")
        else:
            (WORK / STATE).mkdir(parents=True, exist_ok=True)
            (WORK / STATE / f"{x10}_{y10}.json").write_bytes(marker)


def write_index(upload):
    """nigeria/<v>/blocks.json: which blocks hold tiles (the app can skip sea and empty bush)."""
    if not upload or not os.environ.get("R2_ENDPOINT"):
        return
    s3 = _s3()
    have = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{PREFIX}/10/"):
        for o in page.get("Contents", []):
            if o["Key"].endswith(".idx.json"):
                _, _, _, x, y = o["Key"].split("/")
                have.append([int(x), int(y.split(".")[0])])
    put(f"{PREFIX}/blocks.json", body=json.dumps({"zoom": 10, "blocks": sorted(have)}).encode(), ctype="application/json")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--partition", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", help="x10,y10 of one block")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    files = shared_data() if os.environ.get("CACHE_FROM_R2") == "1" else None
    if a.fetch:
        fetch_all()
    if a.partition:
        partition()
    if not (a.plan or a.all or a.blocks or a.only):
        return
    allb = blocks()
    finished = done_blocks()
    # Blocks built earlier whose upload failed (internet drop, 2026-12-17): upload them now instead of rebuilding.
    if not a.no_upload and not a.plan:
        for d in sorted(WORK.glob("*_*")):
            if not ((d / "block.bin").exists() and (d / "block.idx.json").exists()):
                continue
            x, y = (int(v) for v in d.name.split("_"))
            if (x, y) in finished:
                continue
            try:
                finish({"block": [x, y], "empty": False, "reuploaded": True}, True)
                finished.add((x, y)); print(json.dumps({"block": [x, y], "uploaded": True, "reupload": True}), flush=True)
            except Exception as e:
                print(json.dumps({"block": [x, y], "reupload_error": repr(e)[:300]}), flush=True)
    # Several machines share the work: SHARD=i of SHARDS=n builds every n-th block (by the fixed plan
    # order, so the split never changes between restarts). Done markers in R2 are shared by all.
    shards, shard = int(os.environ.get("SHARDS", "1")), int(os.environ.get("SHARD", "0"))
    todo = [b for k, b in enumerate(allb) if k % shards == shard and b not in finished]
    # FIRST="x,y;x,y": these blocks go to the front (Hydra, 2026-12-17: Lagos first, all of it at once).
    first = [tuple(int(v) for v in t.split(",")) for t in os.environ.get("FIRST", "").split(";") if t.strip()]
    if first:
        todo = [b for b in first if b in todo] + [b for b in todo if b not in first]
    if a.only:
        todo = [tuple(int(v) for v in a.only.split(","))]
    print(f"{len(allb)} blocks touch Nigeria, {len(finished)} done, {len(todo)} to build", flush=True)
    if a.plan:
        print("first:", todo[:12], flush=True)
        return
    if not a.all and not a.only:
        todo = todo[: a.blocks or 1]
    upload = not a.no_upload
    # DEADLINE_MIN: start no new block after this many minutes (a GitHub job stops at 6 hours; a block
    # started late would be lost). The next run picks up where this one stopped.
    deadline = time.time() + 60 * float(os.environ.get("DEADLINE_MIN", "1e9"))
    log = (WORK / "log.jsonl").open("a")
    t0, n = time.time(), 0
    queue = list(todo)
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        futs = {}
        def top_up():
            while queue and len(futs) < max(1, a.workers) and time.time() < deadline:
                b = queue.pop(0); futs[ex.submit(build_block, (b[0], b[1], files))] = b
        top_up()
        while futs:
            fut = next(as_completed(futs))
            try:
                res = fut.result()
                finish(res, upload)
            except Exception as e:   # one bad block must not stop the country: log it, carry on
                res = {"block": list(futs[fut]), "error": repr(e)[:500]}
            del futs[fut]
            top_up()
            n += 1
            res["progress"] = f"{n}/{len(todo)}"; res["elapsed_min"] = round((time.time() - t0) / 60, 1)
            print(json.dumps(res), flush=True)
            log.write(json.dumps({**res, "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n"); log.flush()
    write_index(upload)


if __name__ == "__main__":
    main()
