"""How OSM things look in Posterity's 3D Nigeria. Tweak colours and widths here, then rebuild tiles."""
from __future__ import annotations
from .geo import stable_hash

# Road widths in metres: (two-way width, one carriageway width for one-way/dual roads, lanes per direction)
ROADS = {   # (two-way width m, one carriageway width m, lanes per direction): defaults where the map
            # has no lanes/width. Widened 2026-12-16 to match Nigerian streets (Hydra: "too narrow").
    "motorway":      (24.0, 12.0, 3),
    "trunk":         (16.0, 8.5, 2),
    "primary":       (14.0, 7.5, 2),
    "secondary":     (11.0, 7.0, 1),
    "tertiary":      (9.0, 6.0, 1),
    "unclassified":  (7.5, 5.0, 1),
    "residential":   (7.0, 4.5, 1),
    "living_street": (5.5, 4.0, 1),
    "service":       (4.5, 3.5, 1),
    "track":         (4.0, 3.5, 1),
    "unknown":       (6.0, 4.0, 1),
}
DRIVABLE = set(ROADS)
# Draw order (higher = drawn on top at junctions), metres above ground.
RANK = {"track": 0, "service": 1, "unknown": 1, "living_street": 2, "residential": 2, "unclassified": 3,
        "tertiary": 4, "secondary": 5, "primary": 6, "trunk": 7, "motorway": 8}
SPEED_KMH = {"motorway": 100, "trunk": 90, "primary": 70, "secondary": 60, "tertiary": 50, "unclassified": 40,
             "residential": 30, "living_street": 20, "service": 20, "track": 25, "unknown": 30}


def road_y(cls: str) -> float:
    return 0.05 + 0.012 * RANK.get(cls, 1)


ASPHALT = (0.19, 0.19, 0.20)
ASPHALT_WORN = (0.27, 0.26, 0.25)
LATERITE = (0.63, 0.37, 0.22)   # red earth roads
WHITE_PAINT = (0.88, 0.88, 0.84)
YELLOW_PAINT = (0.92, 0.74, 0.18)
KERB = (0.70, 0.69, 0.66)
MEDIAN_GRASS = (0.34, 0.42, 0.20)
GROUND = (0.55, 0.50, 0.36)     # dry savanna earth around Abuja
WATER = (0.20, 0.36, 0.45)

WALLS = [(0.93, 0.90, 0.82), (0.95, 0.93, 0.88), (0.92, 0.85, 0.66), (0.90, 0.78, 0.66), (0.80, 0.84, 0.86),
         (0.88, 0.88, 0.86), (0.78, 0.62, 0.48), (0.95, 0.88, 0.75), (0.84, 0.90, 0.80), (0.94, 0.80, 0.74)]
ZINC_ROOFS = [(0.45, 0.30, 0.22), (0.52, 0.35, 0.25), (0.60, 0.62, 0.64), (0.25, 0.36, 0.55), (0.55, 0.20, 0.17),
              (0.27, 0.45, 0.33), (0.40, 0.27, 0.20), (0.68, 0.69, 0.70)]
FLAT_ROOFS = [(0.62, 0.61, 0.58), (0.70, 0.69, 0.66), (0.55, 0.54, 0.52)]
GLASS = [(0.38, 0.52, 0.62), (0.30, 0.42, 0.50), (0.45, 0.58, 0.60)]


def pick(palette, key: str, salt: int = 0):
    return palette[(stable_hash(key) + salt) % len(palette)]


def building_height(bid: str, cls, height, floors, area: float) -> float:
    """Real height when OSM/Overture has it, else a guess from the footprint (most Nigerian buildings
    in OSM have no height). Bungalows dominate; big footprints become 2 to 4 storeys."""
    if height and height > 1:
        return float(min(height, 250))
    if floors and floors > 0:
        return float(min(floors, 60)) * 3.2 + 0.6
    j = (stable_hash(bid) % 1000) / 1000.0
    if area < 25:
        return 2.6 + j * 0.6          # boys' quarters, kiosks
    if area < 220:
        return 3.3 + j * 0.9          # bungalow
    if area < 600:
        return 3.6 + j * 3.8          # bungalow or 1-storey
    if area < 2000:
        return 7.0 + j * 6.0
    return 9.0 + j * 9.0              # big halls, markets, offices
