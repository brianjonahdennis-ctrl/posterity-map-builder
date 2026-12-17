"""Shared map maths for the whole of Nigeria.

World coordinates: Web Mercator metres scaled by K = cos(9 deg), so one unit is about one real metre
anywhere in Nigeria (error under 3% between Lagos and Maiduguri). Unity uses x = east, z = north, y = up.
The same constants live in Unity (Assets/Scripts/World/GeoProjection.cs); keep them in step.

Tiles: slippy-map tiles at zoom 15 (about 1.2 km a side in Nigeria). A tile's 3D file holds its geometry
in metres relative to the tile's south-west corner, so floats stay small. Unity places each tile at
(tile corner - floating origin).
"""
from __future__ import annotations
import math

R = 6378137.0
K = math.cos(math.radians(9.0))
ZOOM = 15

# Nigeria with a small margin (lon_min, lat_min, lon_max, lat_max).
NIGERIA_BBOX = (2.60, 4.20, 14.75, 13.95)


def project(lon: float, lat: float) -> tuple[float, float]:
    """lon/lat (degrees) -> world metres (x east, z north)."""
    x = R * math.radians(lon) * K
    z = R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * K
    return x, z


def unproject(x: float, z: float) -> tuple[float, float]:
    lon = math.degrees(x / (R * K))
    lat = math.degrees(2 * math.atan(math.exp(z / (R * K))) - math.pi / 2)
    return lon, lat


def tile_of(lon: float, lat: float, zoom: int = ZOOM) -> tuple[int, int]:
    n = 2 ** zoom
    tx = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    ty = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return tx, ty


def tile_bounds(tx: int, ty: int, zoom: int = ZOOM) -> tuple[float, float, float, float]:
    """(lon_min, lat_min, lon_max, lat_max) of a tile."""
    n = 2 ** zoom
    lon0 = tx / n * 360.0 - 180.0
    lon1 = (tx + 1) / n * 360.0 - 180.0
    lat1 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))
    lat0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + 1) / n))))
    return lon0, lat0, lon1, lat1


def tile_origin(tx: int, ty: int, zoom: int = ZOOM) -> tuple[float, float]:
    """World metres of the tile's south-west corner."""
    lon0, lat0, _, _ = tile_bounds(tx, ty, zoom)
    return project(lon0, lat0)


def tiles_in_bbox(bbox, zoom: int = ZOOM):
    lon0, lat0, lon1, lat1 = bbox
    x0, y1 = tile_of(lon0, lat0, zoom)
    x1, y0 = tile_of(lon1, lat1, zoom)
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            yield tx, ty


def stable_hash(s: str) -> int:
    """Deterministic 32-bit hash (Python's hash() is salted per run)."""
    h = 2166136261
    for ch in s.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h
