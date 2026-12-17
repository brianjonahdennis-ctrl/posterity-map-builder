"""Deck heights for flyovers, bridges and their ramps, worked out once for the whole loaded road network.

Hydra, 2026-12-17: "the flyover ramps in Abuja are too steep for the car to climb", "several incomplete
bridges in Abuja", "reduce the steepness of all bridges while going down without reducing the height".
Heights used to be drawn way by way: a deck that needed 5.8 m over a road rose and fell inside its own
way, so where the way was short (Abuja splits a flyover into a 61 m bridge way between two junctions) the
ramp was 50-99 % steep, or it ended 5.8 m up where the next way carried on at ground level.

Here the drivable ways form one graph, joined at Overture connectors (shared nodes), each way sampled
every STEP metres. Height comes from sources:
  crossing   where a raised way (Overture level, or a bridge flag without a level) passes over a lower
             drivable road: the deck must stand CLEARANCE above that road's own surface over the road's
             whole width (at least FLAT either side of the crossing, wider at a slant)
  level      a raised stretch (level >= 1, joined across ways) of 50 m or more stands min(6 m a level,
             3.2 % of its length) high, the height it always had; its ramps start inside it
From each source the ramp runs down along the graph (through junctions, into every branch) at
RAMP_GRADE, with short vertical curves top and bottom (max grade = RAMP_GRADE). A junction with a road
at ground level (3+ ways, none of them raised there) or a dead end is an anchor: the ramp must be down by
then. Where an anchor is too close, the ramp in that direction steepens, up to MAX_GRADE; where even that
is too short the junction is lifted with the deck (its other roads get ramps of their own), except at a
dead end or a road that itself passes under a deck: there the ramp gets as steep as it must, and it is
reported. The height anywhere is the highest of all sources' ramps; clearance is checked again against
the lower road's final height. Everything depends only on the map within a few hundred metres, so tiles
and CI blocks built apart agree at their edges (blocks load 0.03 deg, about 3.3 km, of margin).
"""
from __future__ import annotations
import heapq, math, time
from collections import defaultdict

import numpy as np
import shapely
import shapely.ops

from . import geo, style as S

FLAT = 16.0          # m level either side of a crossed road's centre line (more where it crosses at a slant)
RAMP_GRADE = 0.07    # normal ramp
MAX_GRADE = 0.12     # the steepest a ramp gets before a ground junction is lifted instead
CLEARANCE = 5.8      # deck surface above the road it crosses: ~4.8 m free under the 0.8 m fascia
LEVEL_H = 6.0        # m a level, for a raised stretch with nothing (no road) under it
MIN_DECK = 50.0      # raised stretches shorter than this stay flat bridges unless they cross a road
STEP = 5.0           # m between samples along a way
CURVE = 0.2          # fraction of a ramp's run spent in each vertical curve
UNDER_HOLD = 40.0    # m either side of where a road passes under a deck that it is held at ground
JOIN_TOL = 3.0       # m: a junction this close to a raised interval stands on the bridge


def run_for(need, grade):
    """Ramp length (m) to come down `need` m at `grade` (vertical curves included)."""
    return need / (grade * (1 - CURVE))


def shape(u):
    """1 at u <= 0, 0 at u >= 1: constant slope in the middle, parabolic vertical curves at both ends."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    b = CURVE
    h = np.where(u < b, u * u / (2 * b), np.where(u < 1 - b, b / 2 + (u - b), (1 - b) - (1 - u) ** 2 / (2 * b)))
    return 1.0 - h / (1 - b)


def _rule_level(rules, f):
    v = 0
    for r in rules or []:
        lo, hi = r.get("between") or (0.0, 1.0)
        if lo - 1e-9 <= f <= hi + 1e-9:
            v = max(v, r.get("value") or 0)
    return v


class Net:
    def __init__(self, Sg, tree):
        t0 = time.time()
        self.Sg, self.tree = Sg, tree
        n = len(Sg["geom"])
        self.n = n
        # Microsoft road detections (extra_roads.py, src "msr") are ground roads: never lifted, never a deck's
        # junction, and not a road a deck must clear (they keep off mapped roads anyway).
        src = Sg.get("src")
        self.drv = np.array([c in S.DRIVABLE and (src is None or src[k] != "msr") for k, c in enumerate(Sg["cls"])], bool)
        self.L = shapely.length(Sg["geom"]) if n else np.zeros(0)
        self.sid = [str(x) for x in Sg["id"]]
        conn = Sg.get("conn") or [[] for _ in range(n)]
        self.at = defaultdict(list)          # connector -> [(segment, station)]
        self.seg_conn = [[] for _ in range(n)]
        for i in range(n):
            if not self.drv[i]:
                continue
            for cid, a in conn[i] or []:
                s = float(np.clip(a, 0, 1)) * self.L[i]
                self.at[cid].append((i, s))
                self.seg_conn[i].append((s, cid))
        # The two ends of every way without a connector of its own still join ways ending at the same point.
        ends = defaultdict(list)
        for i in range(n):
            if not self.drv[i]:
                continue
            have = {round(s / max(self.L[i], 1e-9), 3) for s, _ in self.seg_conn[i]}
            c = np.asarray(Sg["geom"][i].coords)
            for f, p in ((0.0, c[0]), (1.0, c[-1])):
                if f not in have:
                    ends[(round(p[0] * 2), round(p[1] * 2))].append((i, f * self.L[i]))
        for k, lst in ends.items():
            cid = f"end:{k[0]}:{k[1]}"
            for i, s in lst:
                self.at[cid].append((i, s))
                self.seg_conn[i].append((s, cid))
        self.deg = {}
        for cid, lst in self.at.items():
            self.deg[cid] = sum(1 if (s < 0.5 or s > self.L[i] - 0.5) else 2 for i, s in lst)
        self.st = {}        # segment -> stations
        self.cat = {}       # segment -> {station index: connector}
        self.H = {}         # segment -> heights at stations
        self.report = []
        self.under = defaultdict(list)  # way -> stations where it passes under a deck
        self.raised_iv = {}
        self._anc = {}
        self._sources()
        self.secs = time.time() - t0

    # ---------------------------------------------------------------- levels
    def level(self, i, f, implied=True):
        rules = self.Sg["levels"][i]
        if rules:
            return _rule_level(rules, f)
        if implied:
            for lo, hi in self.Sg["bridge"][i]:
                if lo - 1e-9 <= f <= hi + 1e-9:
                    return 1
        return 0

    def raised_intervals(self, i, implied=True):
        """[(lo m, hi m, level)] of way i."""
        key = (i, implied)
        if key in self.raised_iv:
            return self.raised_iv[key]
        L = self.L[i]
        out = []
        rules = self.Sg["levels"][i]
        if rules:
            for r in rules:
                v = r.get("value") or 0
                if v > 0:
                    lo, hi = r.get("between") or (0.0, 1.0)
                    out.append((lo * L, hi * L, v))
        elif implied:
            out = [(lo * L, hi * L, 1) for lo, hi in self.Sg["bridge"][i]]
        self.raised_iv[key] = out
        return out

    def elevated_junction(self, cid):
        for i, s in self.at[cid]:
            for lo, hi, v in self.raised_intervals(i, implied=False):
                if lo - JOIN_TOL <= s <= hi + JOIN_TOL:
                    return True
        return False

    # ---------------------------------------------------------------- graph
    def stations(self, i):
        if i not in self.st:
            L = self.L[i]
            k = max(1, int(math.ceil(L / STEP)))
            extra = [s for s, _ in self.seg_conn[i]]
            for lo, hi, _ in self.raised_intervals(i, implied=False):
                extra += [lo, hi]
            st = np.unique(np.clip(np.round(np.concatenate([np.linspace(0, L, k + 1), extra]), 4), 0, L))
            # merge stations closer than 0.5 m (keep connector stations exact)
            keep = [0]
            for q in range(1, len(st)):
                if st[q] - st[keep[-1]] >= 0.5:
                    keep.append(q)
            st = st[keep]
            st[-1] = L
            cat = defaultdict(list)
            for s, cid in self.seg_conn[i]:
                cat[int(np.argmin(np.abs(st - s)))].append(cid)
            self.st[i] = st
            self.cat[i] = cat
        return self.st[i]

    def neighbours(self, node):
        i, k = node
        st = self.stations(i)
        if k > 0:
            yield (i, k - 1), st[k] - st[k - 1]
        if k < len(st) - 1:
            yield (i, k + 1), st[k + 1] - st[k]
        for cid in self.cat[i].get(k, ()):
            for j, s in self.at[cid]:
                if j == i:
                    continue
                stj = self.stations(j)
                yield (j, int(np.argmin(np.abs(stj - s)))), 0.0

    def node_conn(self, node):
        self.stations(node[0])
        return self.cat[node[0]].get(node[1], ())

    def anchor(self, node):
        """None, 'soft' (a ground junction, may be lifted) or 'hard' (dead end, or a road that passes under
        a deck)."""
        cids = self.node_conn(node)
        i, k = node
        st = self.stations(i)
        at_end = k == 0 or k == len(st) - 1
        if not cids:
            return "hard" if at_end else None
        degree = max(self.deg[c] for c in cids)
        if degree == 1 and at_end:
            return "hard"
        if degree >= 3 and not any(self.elevated_junction(c) for c in cids):
            # right beside where it passes under a deck, a road stays at ground level
            if any(abs(s - u) < UNDER_HOLD for c in cids for j, s in self.at[c] for u in self.under.get(j, ())):
                return "hard"
            return "soft"
        return None

    def key(self, node):
        return (self.sid[node[0]], node[1])

    # ---------------------------------------------------------------- ramps from one source
    def spread(self, starts, half, need, where):
        """starts: [(node, distance)]; the zone is every node within `half` of a start. Returns
        {node: height}."""
        R0 = run_for(need, RAMP_GRADE)
        Rmin = run_for(need, MAX_GRADE)
        lifted = set()
        for _ in range(8):
            dist, label, D, Dh = {}, {}, {}, {}
            heap = []
            for node, d0 in starts:
                if d0 < dist.get(node, 1e18):
                    dist[node] = d0
                    heapq.heappush(heap, (d0, self.key(node), node))
            done = set()
            soft_at = defaultdict(list)
            while heap:
                d, _, u = heapq.heappop(heap)
                if u in done:
                    continue
                done.add(u)
                lu = label.get(u)
                a = None if u in lifted else self._anchor(u)
                # Ground junctions inside the level zone stand on the deck; a dead end or a road that passes
                # under a deck never does.
                if a is not None and d <= half + 1e-6 and a == "hard" and u not in lifted:
                    # a dead end or a road under a deck right on the level part: carried up (a cliff is worse)
                    lifted.add(u)
                    self.report.append((99.0, self.point(u), where))
                elif a is not None and d > half + 1e-6:
                    r = max(d - half, 0.0)
                    D[lu] = min(D.get(lu, 1e18), r)
                    if a == "hard":
                        Dh[lu] = min(Dh.get(lu, 1e18), r)
                    else:
                        soft_at[lu].append((r, u))
                    continue
                if d - half >= R0:
                    continue
                for v, w in self.neighbours(u):
                    nd = d + w
                    if nd < dist.get(v, 1e18) - 1e-9:
                        dist[v] = nd
                        label[v] = lu if lu is not None else (v if nd > half else None)
                        heapq.heappush(heap, (nd, self.key(v), v))
            more = False
            for lu, lst in soft_at.items():
                for r, u in lst:
                    if r < Rmin and u not in lifted:
                        lifted.add(u)
                        more = True
            if not more:
                break
        out = {}
        Rl = {}
        for node, d in dist.items():
            if node not in done:
                continue
            lu = label.get(node)
            if lu not in Rl:
                Dl = D.get(lu, 1e18)
                R = R0 if Dl >= R0 else max(Dl, 1e-3)
                if R < Rmin - 1e-6:
                    self.report.append((need / (R * (1 - CURVE)), self.point(lu if lu is not None else node), where))
                Rl[lu] = R
            h = need * float(shape((d - half) / Rl[lu]))
            if h > 0.005:
                out[node] = h
        for u in sorted(lifted, key=self.key):
            self.lifted.append((self.point(u), where, round(need, 1)))
        return out

    def _anchor(self, u):
        a = self._anc.get(u, 0)
        if a == 0:
            a = self._anc[u] = self.anchor(u)
        return a

    def point(self, node):
        i, k = node
        p = self.Sg["geom"][i].interpolate(self.stations(i)[k])
        return (p.x, p.y)

    def start_at(self, i, s):
        st = self.stations(i)
        k = int(np.clip(np.searchsorted(st, s) - 1, 0, len(st) - 2))
        return [((i, k), max(s - st[k], 0.0)), ((i, k + 1), max(st[k + 1] - s, 0.0))]

    # ---------------------------------------------------------------- sources
    def _sources(self):
        Sg = self.Sg
        self.lifted = []
        cand = [i for i in range(self.n) if self.drv[i] and self.raised_intervals(i)]
        # crossings
        cross = []
        seen = set()
        for i in cand:
            full = Sg["geom"][i]
            for lo, hi, v in self.raised_intervals(i):
                lo, hi = max(lo, 0.0), min(hi, self.L[i])
                if hi - lo < 1.0:
                    continue
                piece = shapely.ops.substring(full, lo, hi)
                for j in self.tree.query(piece.buffer(1.0)):
                    if j == i or not self.drv[j]:
                        continue
                    x = Sg["geom"][j].intersection(piece)
                    for pt in getattr(x, "geoms", [x]):
                        if pt.is_empty or pt.geom_type != "Point":
                            continue
                        # A road that ends on the deck is a junction, not a road passing underneath. A road that
                        # carries on past it is a crossing, even near the deck's ends (Sagamu interchange 3.8 m).
                        if pt.distance(Sg["geom"][j].boundary) < 3.0:
                            continue
                        si, sj = full.project(pt), Sg["geom"][j].project(pt)
                        if self._shared(i, si, j, sj):
                            continue
                        li = self.level(i, si / max(self.L[i], 1e-9))
                        lj = self.level(j, sj / max(self.L[j], 1e-9))
                        if lj >= li:
                            continue
                        k = (i, j, round(si))
                        if k in seen:
                            continue
                        seen.add(k)
                        a = np.asarray(full.interpolate(min(si + 1, self.L[i])).coords[0]) - np.asarray(full.interpolate(max(si - 1, 0)).coords[0])
                        b = np.asarray(Sg["geom"][j].interpolate(min(sj + 1, self.L[j])).coords[0]) - \
                            np.asarray(Sg["geom"][j].interpolate(max(sj - 1, 0)).coords[0])
                        sin = abs(a[0] * b[1] - a[1] * b[0]) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
                        half = float(np.clip((float(Sg["width"][j]) / 2 + 3.0) / max(sin, 0.2), FLAT, 40.0))
                        cross.append((i, si, j, sj, half, lj, (pt.x, pt.y)))
                        self.under[j].append(sj)
        self.crossings = cross
        # raised stretches of 50 m or more, joined across ways, per level
        levels = []
        for v in (1, 2, 3):
            nodes = set()
            for i in cand:
                if not self.Sg["levels"][i]:
                    continue
                st = self.stations(i)
                for lo, hi, lv in self.raised_intervals(i, implied=False):
                    if lv >= v:
                        nodes.update((i, k) for k in np.nonzero((st >= lo - 1e-6) & (st <= hi + 1e-6))[0].tolist())
            if not nodes:
                break
            levels += self._chains(nodes, v)
        self.levels = levels
        # spread, then once more with the clearance over the lower road's own final height
        need = [CLEARANCE + LEVEL_H * 0 for _ in cross]
        for rnd in range(3):
            self.H = {}
            self.report, self.lifted = [], []
            for (i, si, j, sj, half, lj, p), nd in zip(cross, need):
                self._add(self.spread(self.start_at(i, si), half, nd, p))
            for starts, nd, p in levels:
                self._add(self.spread(starts, 0.0, nd, p))
            self._closure()
            new = [CLEARANCE + self.height(j, sj) for (i, si, j, sj, half, lj, p) in cross]
            if all(abs(a - b) < 0.2 for a, b in zip(new, need)):
                break
            need = new
        self.need = need

    def _shared(self, i, si, j, sj):
        for s, cid in self.seg_conn[i]:
            if abs(s - si) < JOIN_TOL and any(jj == j and abs(ss - sj) < JOIN_TOL for jj, ss in self.at[cid]):
                return True
        return False

    def _chains(self, nodes, v):
        """Connected raised stretches: [(starts, height, where)] for those of MIN_DECK metres or more."""
        out = []
        left = set(nodes)
        order = sorted(nodes, key=self.key)
        for seed in order:
            if seed not in left:
                continue
            comp, stack = set(), [seed]
            left.discard(seed)
            while stack:
                u = stack.pop()
                comp.add(u)
                for w_, d in self.neighbours(u):
                    if w_ in left:
                        left.discard(w_)
                        stack.append(w_)
            length = sum(d for u in comp for w_, d in self.neighbours(u) if w_ in comp) / 2
            if length < MIN_DECK:
                continue
            need = min(LEVEL_H * v, 0.032 * length)
            # distance from the stretch's ends, inside it
            bound = []
            for u in comp:
                if any(w_ not in nodes for w_, _ in self.neighbours(u)) or self.anchor_end(u):
                    bound.append(u)
            dout = {}
            heap = [(0.0, self.key(u), u) for u in bound]
            heapq.heapify(heap)
            while heap:
                d, _, u = heapq.heappop(heap)
                if u in dout:
                    continue
                dout[u] = d
                for w_, dd in self.neighbours(u):
                    if w_ in comp and w_ not in dout:
                        heapq.heappush(heap, (d + dd, self.key(w_), w_))
            if not dout:
                continue
            r_in = run_for(need, RAMP_GRADE)
            core = [u for u in comp if dout.get(u, 1e18) >= r_in]
            if core:
                starts = [(u, 0.0) for u in core]
            else:
                top = max(dout.values())
                starts = [(u, top - dout[u]) for u in comp if dout.get(u, -1) >= top - 0.5 * r_in]
            mid = sorted(comp, key=self.key)[len(comp) // 2]
            out.append((starts, need, self.point(mid)))
        return out

    def anchor_end(self, node):
        i, k = node
        st = self.stations(i)
        if not (k == 0 or k == len(st) - 1):
            return False
        cids = self.node_conn(node)
        return not cids or max(self.deg[c] for c in cids) == 1

    def _closure(self):
        """Nowhere steeper than MAX_GRADE, and one height where ways meet: where two sources' ramps meet
        badly, or a ramp had to stop short at a dead end, the lower side is raised (never lowered)."""
        heap = []
        for i, h in self.H.items():
            for k in np.nonzero(h > 0.005)[0].tolist():
                heap.append((-float(h[k]), self.key((i, k)), (i, k)))
        heapq.heapify(heap)
        while heap:
            nh, _, u = heapq.heappop(heap)
            hu = -nh
            if hu < self.H[u[0]][u[1]] - 1e-9:
                continue
            for v, w in self.neighbours(u):
                c = hu - MAX_GRADE * w
                if c <= 0.005:
                    continue
                if v[0] not in self.H:
                    self.H[v[0]] = np.zeros(len(self.stations(v[0])))
                if c > self.H[v[0]][v[1]] + 1e-3:
                    if self._anchor(v) == "hard" and c > 0.3:
                        self.report.append((MAX_GRADE + 1, self.point(v), "raised at a dead end or a road under a deck"))
                    self.H[v[0]][v[1]] = c
                    heapq.heappush(heap, (-c, self.key(v), v))

    def _add(self, hs):
        for (i, k), h in hs.items():
            if i not in self.H:
                self.H[i] = np.zeros(len(self.stations(i)))
            if h > self.H[i][k]:
                self.H[i][k] = h

    # ---------------------------------------------------------------- queries
    def has_deck(self, i):
        return i in self.H and self.H[i].max() > 0.01

    def height(self, i, s):
        """Deck height (m) of way i at distance(s) s along it."""
        if i not in self.H:
            return np.zeros_like(np.asarray(s, dtype=float)) if np.ndim(s) else 0.0
        return np.interp(s, self.st[i], self.H[i])

    def height_at_points(self, i, xz):
        if i not in self.H:
            return np.zeros(len(xz))
        return self.height(i, shapely.line_locate_point(self.Sg["geom"][i], shapely.points(xz)))

    def summary(self):
        return {"crossings": len(self.crossings), "stretches": len(self.levels), "ways": len(self.H),
                "lifted": len({(round(p[0]), round(p[1])) for p, _, _ in self.lifted}), "steep": len(self.report), "secs": round(self.secs, 1)}
