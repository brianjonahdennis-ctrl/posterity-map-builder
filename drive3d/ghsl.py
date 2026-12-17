"""Building heights and settlement types from the EU's Global Human Settlement Layer (GHSL).

Sources (European Commission, Joint Research Centre; CC BY 4.0, https://ghsl.jrc.ec.europa.eu):
  GHS-BUILT-H R2023A, ANBH (average net building height, 2018), 3 arc-seconds (~90 m), WGS84 tiles R8/R9 x C19/C20
  GHS-SMOD R2023A, 2020 settlement model (degree of urbanisation), 30 arc-seconds (~1 km), WGS84
Credit line: "Building heights and settlement types: GHSL, European Commission JRC (CC BY 4.0)"

Why (Hydra, 2026-12-17): fewer than 0.01% of Nigeria's 71 M buildings carry a height or a floor count, so the
builder guessed from footprint size and Victoria Island came out as low as Ikorodu. GHSL measured from
satellites: Marina and Victoria Island cells reach 45-50 m on average, suburbs 10-13 m, villages under 3 m.

Offline prep (on the Mac, once; the result goes to R2 as nigeria/v1/cache/ghsl_nigeria.npz):
  python -m drive3d.ghsl --src <folder with the GHSL GeoTIFFs> --out .cache/nigeria/ghsl_nigeria.npz
The prep reads the LZW GeoTIFFs with the small reader below (numpy only, no GDAL).

ghsl_nigeria.npz: "h" uint8 ANBH in 0.5 m steps (0 = no buildings), "s" uint8 SMOD class, "box" [west, south,
east, north], "hstep"/"sstep" degrees per cell. Cell (r, c) covers north - r*step .. and west + c*step ...
SMOD classes: 30 urban centre, 23 dense urban cluster, 22 semi-dense urban cluster, 21 suburban or peri-urban,
13 rural cluster, 12 low-density rural, 11 very low-density rural, 10 water.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

FILE = "ghsl_nigeria.npz"
ATTRIBUTION = "Building heights and settlement types: GHSL, European Commission JRC (CC BY 4.0)"
BOX = (2.6, 4.1, 14.8, 14.0)          # west, south, east, north: Nigeria with a margin
HSTEP = 1.0 / 1200                    # 3 arc-seconds
SSTEP = 1.0 / 120                     # 30 arc-seconds
URBAN_CENTRE, DENSE, SEMI_DENSE, SUBURBAN, RURAL_CLUSTER, LOW_RURAL, VERY_LOW_RURAL, WATER = 30, 23, 22, 21, 13, 12, 11, 10


# ---------------------------------------------------------------------------------------------- GeoTIFF reader

def _lzw(data: bytes) -> bytes:
    out = bytearray(); table = [bytes([i]) for i in range(256)] + [b"", b""]
    width, bitpos, n, prev = 9, 0, len(data) * 8, None
    while bitpos + width <= n:
        byte = bitpos >> 3
        chunk = int.from_bytes(data[byte:byte + 3].ljust(3, b"\0"), "big")
        code = (chunk >> (24 - (bitpos & 7) - width)) & ((1 << width) - 1)
        bitpos += width
        if code == 256:
            table = table[:258]; width = 9; prev = None; continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]; out += entry; prev = entry; continue
        entry = table[code] if code < len(table) else prev + prev[:1]
        out += entry
        table.append(prev + entry[:1]); prev = entry
        if len(table) + 1 >= (1 << width) and width < 12:
            width += 1
    return bytes(out)


class _Tiff:
    """Tiled, LZW or uncompressed, predictor 1, one band (the GHSL layout). TIFF or BigTIFF."""

    def __init__(self, path):
        self.f = open(path, "rb"); d = self.f.read(16)
        bo = self.bo = "<" if d[:2] == b"II" else ">"
        big = struct.unpack(bo + "H", d[2:4])[0] == 43
        off = struct.unpack(bo + ("Q" if big else "I"), d[8:16] if big else d[4:8])[0]; self.f.seek(off)
        n = struct.unpack(bo + ("Q" if big else "H"), self.f.read(8 if big else 2))[0]
        ent, cf, inline = (20, "Q", 8) if big else (12, "I", 4)
        size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}
        fmt = {1: "B", 3: "H", 4: "I", 11: "f", 12: "d", 16: "Q"}
        t = {}
        for _ in range(n):
            e = self.f.read(ent); tag, typ = struct.unpack(bo + "HH", e[:4])
            cnt = struct.unpack(bo + cf, e[4:4 + inline])[0]; val = e[4 + inline:]
            sz = size.get(typ, 1) * cnt
            if sz > inline:
                pos = self.f.tell(); self.f.seek(struct.unpack(bo + cf, val)[0]); raw = self.f.read(sz); self.f.seek(pos)
            else:
                raw = val[:sz]
            if typ in fmt:
                t[tag] = struct.unpack(bo + fmt[typ] * cnt, raw)
        self.w, self.h = t[256][0], t[257][0]
        self.tw, self.th = t[322][0], t[323][0]
        bits, self.comp = t[258][0], t[259][0]
        if t.get(317, (1,))[0] != 1 or self.comp not in (1, 5):
            raise ValueError(f"{path}: unsupported layout")
        kind = {1: "u", 2: "i", 3: "f"}[t.get(339, (1,))[0]]
        self.dtype = np.dtype(kind + str(bits // 8)).newbyteorder(bo)
        self.offs, self.cnts = t[324], t[325]
        self.sx, self.sy = t[33550][:2]
        self.west, self.north = t[33922][3], t[33922][4]
        self.across = -(-self.w // self.tw)
        self._cache = {}

    def _tile(self, i, j):
        k = (i, j)
        if k not in self._cache:
            n = i * self.across + j
            self.f.seek(self.offs[n]); raw = self.f.read(self.cnts[n])
            b = _lzw(raw) if self.comp == 5 else raw
            need = self.tw * self.th * self.dtype.itemsize
            self._cache[k] = np.frombuffer(b[:need].ljust(need, b"\0"), self.dtype).reshape(self.th, self.tw)
        return self._cache[k]

    def window(self, r0, r1, c0, c1):
        """Pixels [r0, r1) x [c0, c1), clipped to the raster (outside reads as 0)."""
        out = np.zeros((r1 - r0, c1 - c0), np.float32)
        for ti in range(max(r0, 0) // self.th, (min(r1, self.h) - 1) // self.th + 1):
            for tj in range(max(c0, 0) // self.tw, (min(c1, self.w) - 1) // self.tw + 1):
                a = self._tile(ti, tj)
                rr0, rr1 = max(r0, ti * self.th), min(r1, (ti + 1) * self.th, self.h)
                cc0, cc1 = max(c0, tj * self.tw), min(c1, (tj + 1) * self.tw, self.w)
                if rr0 < rr1 and cc0 < cc1:
                    out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = a[rr0 - ti * self.th:rr1 - ti * self.th,
                                                                  cc0 - tj * self.tw:cc1 - tj * self.tw]
            self._cache.clear()
        return out


def _resample(tiffs, step):
    """Nearest-neighbour sample of the tiffs onto the BOX grid at `step` degrees (cell centres)."""
    w, s, e, n = BOX
    rows, cols = int(round((n - s) / step)), int(round((e - w) / step))
    out = np.zeros((rows, cols), np.float32)
    lats = n - (np.arange(rows) + 0.5) * step
    lons = w + (np.arange(cols) + 0.5) * step
    for t in tiffs:
        r = np.floor((t.north - lats) / t.sy).astype(int)
        c = np.floor((lons - t.west) / t.sx).astype(int)
        ri = np.where((r >= 0) & (r < t.h))[0]; ci = np.where((c >= 0) & (c < t.w))[0]
        if len(ri) == 0 or len(ci) == 0:
            continue
        r0, r1, c0, c1 = r[ri].min(), r[ri].max() + 1, c[ci].min(), c[ci].max() + 1
        win = t.window(r0, r1, c0, c1)
        out[np.ix_(ri, ci)] = win[np.ix_(r[ri] - r0, c[ci] - c0)]
        print(f"  {Path(t.f.name).name}: rows {len(ri)}, cols {len(ci)}", flush=True)
    return out


def prep(src: Path, out: Path):
    src = Path(src)
    hs = [_Tiff(p) for p in sorted(src.glob("GHS_BUILT_H_ANBH_*_4326_3ss_*.tif"))]
    ss = [_Tiff(p) for p in sorted(src.glob("GHS_SMOD_*_4326_30ss_*.tif"))]
    if not hs or not ss:
        raise SystemExit(f"{src}: need the GHS_BUILT_H ANBH 3ss tiles and the GHS_SMOD 30ss file")
    h = _resample(hs, HSTEP)
    s = _resample(ss, SSTEP)
    h8 = np.clip(np.round(np.nan_to_num(h, nan=0.0) * 2), 0, 255).astype(np.uint8)
    s8 = np.clip(s, 0, 255).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, h=h8, s=s8, box=np.array(BOX), hstep=HSTEP, sstep=SSTEP)
    print(f"{out}: heights {h8.shape} ({(h8 > 0).mean():.1%} built), settlement {s8.shape}, "
          f"{out.stat().st_size / 1e6:.1f} MB", flush=True)


# ------------------------------------------------------------------------------------------------- lookups

_D = {}


def load(cache) -> bool:
    """Load ghsl_nigeria.npz from the cache folder once per process. False when it is not there."""
    if "h" in _D:
        return True
    p = Path(cache) / FILE
    if not p.exists():
        return False
    z = np.load(p)
    _D.update(h=z["h"], s=z["s"], box=tuple(float(v) for v in z["box"]), hstep=float(z["hstep"]),
              sstep=float(z["sstep"]))
    return True


def available() -> bool:
    return "h" in _D


def cell(lon: float, lat: float):
    """(average building height in m of the ~90 m cell or 0, highest of it and its 8 neighbours, SMOD class)
    at lon/lat, or None outside the grid or when not loaded."""
    if "h" not in _D:
        return None
    w, s, e, n = _D["box"]
    if not (w <= lon < e and s <= lat < n):
        return None
    H = _D["h"]
    r = int((n - lat) / _D["hstep"]); c = int((lon - w) / _D["hstep"])
    here = H[r, c] / 2.0
    nb = H[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].max() / 2.0
    S = _D["s"]
    sc = int(S[min(int((n - lat) / _D["sstep"]), S.shape[0] - 1), min(int((lon - w) / _D["sstep"]), S.shape[1] - 1)])
    return here, nb, sc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with the GHSL GeoTIFFs")
    ap.add_argument("--out", required=True, help=f"{FILE} to write")
    a = ap.parse_args(argv)
    prep(Path(a.src), Path(a.out))


if __name__ == "__main__":
    main()
