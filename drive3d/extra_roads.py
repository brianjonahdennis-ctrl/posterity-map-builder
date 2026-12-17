"""Roads that Microsoft's AI road detections show in Nigeria but OpenStreetMap/Overture lacks.

Source: Microsoft Road Detections (github.com/microsoft/RoadDetections), ODbL 1.0, the same licence as
OpenStreetMap. Credit it next to the OSM/Overture credit, e.g. "Extra roads: Microsoft Road Detections (ODbL)".

The cache file .cache/nigeria/ms_missing_roads.parquet is made offline by conflating the detections
against Overture roads (only the parts more than ~13 m from any mapped road, path or railway, with
offset duplicates, building-roof noise and tiny squiggles removed). Columns:
    id (str "msr-<n>"), geometry (WKB LineString, lon/lat), length_m (float32), connected (bool),
    xmin, ymin, xmax, ymax (float, for bbox reads; rows are sorted by area so reads are cheap).
Ends within 25 m of a mapped drivable road already end ON that road (a short connector was added), so
they share a point with the road line, though not necessarily one of its vertices. `connected` is False for
pieces whose whole group of detections touches no mapped road; the route finder cannot reach those.

Wiring into build.py (suggested): after segments are loaded, append each returned line as
    class "unclassified", no name, 2 lanes, two-way (oneway 0), surface unknown, not a link or bridge,
    id = the "msr-<n>" id, source "msr" (for the attribution line).
Project it with the same _proj used for Overture segments. If the road graph is built from shared vertices,
snap msr ends to the nearest road point (they are already within ~0.5 m of it).
Limits: no names, no one-way info, no road class or width, some false positives (field edges, dry
riverbeds, building rows) remain.
"""
from __future__ import annotations
from pathlib import Path

FILE = "ms_missing_roads.parquet"
ATTRIBUTION = "Extra roads: Microsoft Road Detections (ODbL)"
_SEARCH = [Path(__file__).resolve().parent / ".cache" / "nigeria", Path.cwd() / ".cache" / "nigeria",
           Path("/Users/briandennis/posterity-testdrive/tools/drive3d/.cache/nigeria")]


def load_missing(bbox_lonlat, cache=None, connected_only=False):
    """Return [(shapely LineString lon/lat, id), ...] for missing roads touching bbox
    (lon_min, lat_min, lon_max, lat_max). `cache` is the area cache dir (build.py's `cache`, holding
    segments.parquet); without it the usual .cache/nigeria folders are tried. Returns [] if no file exists."""
    dirs = [Path(cache)] if cache else _SEARCH
    p = next((d / FILE for d in dirs if (d / FILE).exists()), None)
    if p is None:
        return []
    import shapely
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    x0, y0, x1, y1 = bbox_lonlat
    f = (pc.field("xmax") >= x0) & (pc.field("xmin") <= x1) & (pc.field("ymax") >= y0) & (pc.field("ymin") <= y1)
    if connected_only:
        f = f & (pc.field("connected") == True)  # noqa: E712
    t = ds.dataset(str(p), format="parquet").to_table(columns=["id", "geometry"], filter=f)
    if t.num_rows == 0:
        return []
    geoms = shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False))
    return list(zip(geoms, t.column("id").to_pylist()))
