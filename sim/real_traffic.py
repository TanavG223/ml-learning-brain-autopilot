"""Real recorded traffic on real roads: NGSIM US-101 (Hollywood Fwy, LA) and I-80 (Emeryville, CA).

The road is rebuilt from the recordings: lane centres are the median lateral positions of the vehicles
that drove in each lane, and the length and the merge/weave lane extents come from where vehicles were
recorded. Every other car on the road is a real car from the log, at its recorded position, speed and
lateral position, including its real lane changes, merges and stop-and-go waves.

The ego was not in the recording, so log cars can't know about it. A log car switches to *reactive*
mode (IDM car-following on its own recorded path, gap-checked lane changes) the moment its recorded
future would bring it too close to the ego or to another reactive car, the same way the real driver
would have reacted to a car that was there. Reactive cars use car-following parameters measured from
NGSIM (learn/calibration.json) where available.

The ego brain gets none of this: it sees these cars only through its 4 cameras, like any other car.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

from .agents import Vehicle
from .geometry import Polyline
from .roadmap import MPH, Destination, Lane, RoadMap

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "datasets" / "ngsim" / "ngsim_raw.parquet"
CACHE = ROOT / "runs" / "real_traffic"
FT = 0.3048
DTLOG = 0.1
RUNOUT = 160.0

SITES = {
    "us101": dict(loc="us-101", name="US-101 Hollywood Fwy (NGSIM, Los Angeles, CA)", state="CA",
                  road="US-101 Hollywood Fwy", main_lanes=(1, 2, 3, 4, 5), aux_lanes=(6, 7, 8),
                  aux=(140.0, 465.0), aux_kind="weave", limit=65 * MPH,
                  desc="Ventura Blvd on-ramp to Cahuenga Blvd off-ramp, 7:50–8:35 am rush hour, 2005"),
    "i80": dict(loc="i-80", name="I-80 Eastshore Fwy (NGSIM, Emeryville, CA)", state="CA",
                road="I-80 Eastshore Fwy", main_lanes=(1, 2, 3, 4, 5, 6), aux_lanes=(7,),
                aux=(80.0, 210.0), aux_kind="on", limit=65 * MPH,
                desc="Powell St on-ramp merge, 4:00–4:15 pm and 5:00–5:30 pm congestion build-up, 2005"),
}


# ---------------------------------------------------------------- data
def _build_cache(site: str) -> Path:
    import pyarrow.parquet as pq
    from scipy.signal import savgol_filter

    cfg = SITES[site]
    tab = pq.read_table(RAW, columns=["vehicle_id", "global_time", "local_x", "local_y", "v_length",
                                      "v_width", "v_class", "lane_id", "location"],
                        filters=[("location", "=", cfg["loc"])]).to_pandas()
    tab = tab.drop_duplicates(["vehicle_id", "global_time"]).sort_values(["global_time"])
    gt = np.sort(tab.global_time.unique())
    cuts = np.where(np.diff(gt) > 60_000)[0]
    starts = [gt[0]] + [gt[c + 1] for c in cuts]
    ends = [gt[c] for c in cuts] + [gt[-1]]
    # lane geometry from where vehicles actually drove
    lane_c = {int(k): float(np.median(g.local_x)) * FT for k, g in tab.groupby("lane_id")}
    length = float(np.percentile(tab.local_y, 99.5)) * FT
    out = {"lane_ids": np.array(sorted(lane_c)), "lane_c": np.array([lane_c[k] for k in sorted(lane_c)]),
           "length": np.array(length), "periods": np.array([[s, e] for s, e in zip(starts, ends)], float) / 1000.0}
    T0, N, OFF, LEN, WID, CLS, PER = [], [], [], [], [], [], []
    LON, LAT, V, A = [], [], [], []
    off = 0
    for pi, (ps, pe) in enumerate(zip(starts, ends)):
        sub = tab[(tab.global_time >= ps) & (tab.global_time <= pe)]
        pieces = []
        for vid, g in sub.groupby("vehicle_id", sort=False):
            g = g.sort_values("global_time")
            t = (g.global_time.to_numpy() - ps) / 1000.0
            # ids are reused across the sub-recordings: a time gap (or a jump back upstream) is a new car
            brk = np.nonzero((np.diff(t) > 1.0) | (np.diff(g.local_y.to_numpy()) * FT < -5.0))[0]
            for a_, b_ in zip(np.r_[0, brk + 1], np.r_[brk + 1, len(t)]):
                pieces.append((g.iloc[a_:b_], t[a_:b_]))
        for g, t in pieces:
            if len(t) < 15:
                continue
            # resample to an exact 10 Hz grid (the raw export has the odd dropped frame)
            tg = np.arange(round(t[0], 1), t[-1] + 1e-6, DTLOG)
            lon = np.interp(tg, t, g.local_y.to_numpy() * FT)
            lat = np.interp(tg, t, g.local_x.to_numpy() * FT)
            if len(tg) >= 21:  # raw NGSIM positions are noisy: 2.1 s cubic Savitzky-Golay (as in learn/)
                lon = savgol_filter(lon, 21, 3)
                lat = savgol_filter(lat, 31 if len(tg) >= 31 else 21, 2)
            v = np.clip(np.gradient(lon, DTLOG), 0.0, None)
            if len(v) >= 21:
                v = np.clip(savgol_filter(v, 21, 2), 0.0, None)
            a = np.gradient(v, DTLOG)
            T0.append(tg[0]); N.append(len(tg)); OFF.append(off); PER.append(pi)
            LEN.append(float(g.v_length.iloc[0]) * FT); WID.append(float(g.v_width.iloc[0]) * FT)
            CLS.append(int(g.v_class.iloc[0]))
            LON.append(lon); LAT.append(lat); V.append(v); A.append(a)
            off += len(tg)
    out.update(t0=np.array(T0), n=np.array(N), off=np.array(OFF), per=np.array(PER),
               length_m=np.array(LEN), width_m=np.array(WID), cls=np.array(CLS),
               lon=np.concatenate(LON).astype(np.float32), lat=np.concatenate(LAT).astype(np.float32),
               v=np.concatenate(V).astype(np.float32), a=np.concatenate(A).astype(np.float32))
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{site}.npz"
    np.savez_compressed(p, **out)
    return p


_LOADED: dict = {}


def load_site(site: str) -> dict:
    if site in _LOADED:
        return _LOADED[site]
    p = CACHE / f"{site}.npz"
    if not p.exists():
        if not RAW.exists():
            raise FileNotFoundError(f"{RAW} missing — run data/download/ngsim.py first")
        _build_cache(site)
    z = dict(np.load(p))
    _LOADED[site] = z
    return z


# ---------------------------------------------------------------- road
def road_layout(site: str):
    """Lane centres (lateral m from the left road edge, + = rightwards) and longitudinal extents."""
    cfg = SITES[site]
    z = load_site(site)
    c = dict(zip(z["lane_ids"].tolist(), z["lane_c"].tolist()))
    main = [c[k] for k in cfg["main_lanes"]]
    w = float(np.median(np.diff(main)))
    aux_c = main[-1] + w
    return main, aux_c, w, float(z["length"])


def build_real(site: str, seed: int = 0) -> RoadMap:
    cfg = SITES[site]
    main, aux_c, W, L = road_layout(site)
    a0, a1 = cfg["aux"]
    bounds = [0.0, a0, a1, L + RUNOUT]  # past the recorded section: an empty run-out, then a new lap
    m = RoadMap(f"real:{site}")
    ids = {}
    nmain = len(main)

    def pts(x0, x1, lat):
        xs = np.arange(x0, x1 + 1e-6, 2.0)
        if xs[-1] < x1:
            xs = np.append(xs, x1)
        return np.stack([xs, np.full_like(xs, -lat)], 1)

    for si in range(3):
        ks = list(range(nmain)) + ([nmain] if si == 1 else [])
        for k in ks:
            lid = f"hw:{si}:{k}"
            lat = main[k] if k < nmain else aux_c
            ln = Lane(lid, Polyline(pts(bounds[si], bounds[si + 1], lat)), W, "drive", cfg["road"], cfg["limit"])
            if k == nmain:
                ln.aux = "on"  # merge / weave lane: the brain treats it as a lane to merge out of
            m.add_lane(ln)
            ids[(si, k)] = lid
        for k in range(1, nmain):
            m.lanes[ids[(si, k)]].left = ids[(si, k - 1)]
            m.lanes[ids[(si, k - 1)]].right = ids[(si, k)]
        if si == 1:
            m.lanes[ids[(1, nmain)]].left = ids[(1, nmain - 1)]
    for si in range(2):
        for k in range(nmain):
            m.link(ids[(si, k)], ids[(si + 1, k)])
    for k in range(nmain):  # one trip end per lane: the route never forces a lane change
        lid = ids[(2, k)]
        m.destinations.append(Destination(f"d_end_{k}", f"End of recorded {cfg['road']} section (lane {k + 1})",
                                          lid, m.lanes[lid].length - 5.0))
    m.spawn_lanes = []
    m.real_site = site
    m.real_lat = (main, aux_c, W, L, bounds)

    # render
    left_edge = main[0] - W / 2
    right_edge = main[-1] + W / 2
    surf = [{"kind": "grass", "poly": [[-150, 150], [L + 150, 150], [L + 150, -right_edge - 150], [-150, -right_edge - 150]]},
            {"kind": "median", "poly": [[-40, -left_edge + 4], [L + 40, -left_edge + 4], [L + 40, -left_edge], [-40, -left_edge]]},
            {"kind": "road", "poly": [[-40, -left_edge + 0.6], [L + 40, -left_edge + 0.6], [L + 40, -right_edge - 0.6], [-40, -right_edge - 0.6]]},
            {"kind": "road", "poly": [[a0 - 60, -right_edge], [a1 + 60, -right_edge], [a1 + 60, -right_edge - W - 0.6], [a0 - 60, -right_edge - W - 0.6]]}]
    marks = [{"pts": [[-40, -left_edge], [L + 40, -left_edge]], "color": "yellow", "style": "solid"}]
    for k in range(1, nmain):
        y = -(main[k - 1] + main[k]) / 2
        marks.append({"pts": [[-40, y], [L + 40, y]], "color": "white", "style": "dashed"})
    marks.append({"pts": [[-40, -right_edge], [a0, -right_edge]], "color": "white", "style": "solid"})
    marks.append({"pts": [[a0, -right_edge], [a1, -right_edge]], "color": "white", "style": "dashed"})
    marks.append({"pts": [[a1, -right_edge], [L + 40, -right_edge]], "color": "white", "style": "solid"})
    marks.append({"pts": [[a0 - 60, -right_edge - W], [a1 + 60, -right_edge - W]], "color": "white", "style": "solid"})
    labels = [{"text": cfg["road"] + " — real recorded traffic", "x": 30.0, "y": -(main[0] - W), "heading": 0.0},
              {"text": cfg["desc"], "x": L * 0.55, "y": -(main[0] - W), "heading": 0.0}]
    m.render = {"surfaces": surf, "marks": marks, "stoplines": [], "labels": labels}
    m.bounds = (-60.0, -right_edge - 80.0, L + 60.0, 80.0)
    m.finalize()
    return m


# ---------------------------------------------------------------- calibrated reactive drivers
def _calib_sampler(rng: random.Random):
    """Car-following style of a real freeway driver: one joint sample of the NGSIM IDM fit
    (learn/calibration.json), falling back to typical values."""
    try:
        from .calibration import Calibration
        cal = Calibration.load()
    except Exception:
        cal = None
    nrng = np.random.default_rng(rng.randrange(1 << 30))

    def draw():
        if cal is not None:
            p = cal.sample_idm(nrng, "freeway")
            return dict(T=min(max(p["T"], 0.6), 2.2), s0=min(max(p["s0"], 1.5), 5.0),
                        amax=min(max(p["amax"], 0.7), 2.5), bcomf=min(max(p["bcomf"], 1.2), 3.5))
        return dict(T=rng.uniform(0.9, 1.5), s0=rng.uniform(1.8, 3.0), amax=rng.uniform(1.0, 1.8),
                    bcomf=rng.uniform(1.6, 2.6))
    return draw


class RealTraffic:
    """Plays the recorded cars and makes the ones the ego disturbs reactive."""

    def __init__(self, world, site: str, rng: random.Random):
        self.site = site
        self.z = load_site(site)
        self.rng = rng
        self.sample = _calib_sampler(rng)
        main, aux_c, W, L, bounds = world.map.real_lat
        self.main, self.aux_c, self.W, self.L, self.bounds = main, aux_c, W, L, bounds
        self.nmain = len(main)
        z = self.z
        per = z["periods"]
        self.period = rng.randrange(len(per))
        p0, p1 = per[self.period]
        self.p_len = p1 - p0
        self.t_start = rng.uniform(30.0, max(31.0, self.p_len - 400.0))
        sel = np.nonzero(z["per"] == self.period)[0]
        self.order = sel[np.argsort(z["t0"][sel], kind="stable")]
        self.t0s = z["t0"][self.order]
        self.ptr = 0
        self.recs: dict[int, dict] = {}  # vehicle id -> record
        self.by_track: set = set()
        self.n_react = 0
        self.dropped = 0
        self.laps = 0
        world.replay = self
        self._spawn_due(world, initial=True)
        self.place_ego(world, first=True)

    def __deepcopy__(self, memo):
        """Counterfactual branches copy the session: share the (read-only) recording, copy the rest."""
        import copy as _copy
        new = RealTraffic.__new__(RealTraffic)
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, v if k in ("z", "order", "t0s", "sample") else _copy.deepcopy(v, memo))
        return new

    # ---------------------------------------------------- helpers
    def t_log(self, w):
        return self.t_start + w.t

    def _log_at(self, ti, tl):
        z = self.z
        i0, n = int(z["off"][ti]), int(z["n"][ti])
        f = (tl - float(z["t0"][ti])) / DTLOG
        if f < 0 or f > n - 1:
            return None
        k = int(f)
        r = f - k
        k1 = min(k + 1, n - 1)
        g = lambda arr: float(arr[i0 + k] * (1 - r) + arr[i0 + k1] * r)  # noqa: E731
        return g(z["lon"]), g(z["lat"]), g(z["v"]), g(z["a"])

    def _path(self, rec):
        if "plon" not in rec:
            z = self.z
            ti = rec["ti"]
            i0, n = int(z["off"][ti]), int(z["n"][ti])
            lon = np.maximum.accumulate(z["lon"][i0:i0 + n].astype(float))
            lat = z["lat"][i0:i0 + n].astype(float)
            keep = np.concatenate([[True], np.diff(lon) > 0.05])
            rec["plon"], rec["plat"] = lon[keep], lat[keep]
        return rec["plon"], rec["plat"]

    def _frenet(self, lon, lat):
        """(lane, s, d) for a straight road: segment by lon, nearest lane centre that exists there."""
        si = 0 if lon < self.bounds[1] else (1 if lon < self.bounds[2] else 2)
        cands = list(range(self.nmain)) + ([self.nmain] if si == 1 else [])
        cs = [self.main[k] if k < self.nmain else self.aux_c for k in cands]
        j = int(np.argmin([abs(lat - c) for c in cs]))
        return f"hw:{si}:{cands[j]}", lon - self.bounds[si], lat - cs[j]

    def _set_pose(self, w, veh, lon, lat, v, a, lat_rate):
        lid, s, d = self._frenet(lon, lat)
        veh.lane = w.map.lanes[lid]
        veh.s, veh.d = s, d
        veh.d_dot = lat_rate
        veh.v = max(0.0, v)
        veh.a = a
        veh.route = []
        veh.dead = False
        veh.lc_T = 0.0
        veh.lc_dir = None
        veh.lc_yaw = 0.0  # (the pose comes from the recording, below)
        veh.update_pose()
        # straight road: exact pose from the recording (heading from the lateral motion)
        veh.x, veh.y = lon, -lat
        veh.h = -math.atan2(lat_rate, max(v, 1.0))

    # ---------------------------------------------------- spawning
    def _blocked(self, w, lon, lat, L, W, v):
        """Would a car appearing here overlap / immediately crowd the ego or a reactive car?"""
        for o in w.vehicles.values():
            r = self.recs.get(o.id)
            if r is not None and r["mode"] == "log":
                continue
            if abs(-o.y - lat) < (W + o.width) / 2 + 0.4:
                dx = o.x - lon
                if -(L + o.length) / 2 - 3.0 - 1.0 * max(0.0, o.v - v) < dx < (L + o.length) / 2 + 3.0 + 1.0 * max(0.0, v - o.v):
                    return True
        return False

    def _spawn_due(self, w, initial=False):
        z = self.z
        tl = self.t_log(w)
        while self.ptr < len(self.order) and self.t0s[self.ptr] <= tl:
            ti = int(self.order[self.ptr])
            self.ptr += 1
            end = float(z["t0"][ti]) + (int(z["n"][ti]) - 1) * DTLOG
            if end < tl + 1.0 or ti in self.by_track:
                continue
            st = self._log_at(ti, tl)
            if st is None:
                continue
            lon, lat, v, a = st
            L, W = float(z["length_m"][ti]), float(z["width_m"][ti])
            L = min(max(L, 3.0), 20.0)
            W = min(max(W, 1.4), 2.7)
            if not initial and self._blocked(w, lon, lat, L, W, v):
                self.dropped += 1
                continue
            cls = int(z["cls"][ti])
            kind = "moto" if cls == 1 else ("truck" if cls == 3 or L > 8.0 else "car")
            if kind == "truck" and L > 11.5:
                kind = "bus" if self.rng.random() < 0.3 else "truck"
            veh = Vehicle(w._id(), kind, w.map.lanes["hw:0:0"], 0.0, v, length=L, width=W)
            veh.scripted = True
            veh.stall_until = float("inf")
            veh.flags.add("real")
            veh.signal_habit = 0.75 if self.rng.random() < 0.8 else 0.0
            w.vehicles[veh.id] = veh
            self.recs[veh.id] = {"ti": ti, "mode": "log", "lon": lon, "lat": lat, "hold": False}
            self.by_track.add(ti)
            self._set_pose(w, veh, lon, lat, v, a, 0.0)

    def place_ego(self, w, first=False):
        """Drop the ego into a real gap in the first part of the section, at the local traffic speed.
        Tries roomy gaps first, then tighter ones (dense jams); returns False if none (retry later)."""
        ego = w.ego
        others = [o for o in w.vehicles.values() if not o.is_ego]
        lanes = list(range(1, self.nmain - 1))
        self.rng.shuffle(lanes)
        for ka, kb in ((6.0, 1.0), (4.0, 0.8), (3.0, 0.6)):
            for k in lanes:
                lat = self.main[k]
                inlane = sorted([o for o in others if abs(-o.y - lat) < (self.W + o.width) / 2], key=lambda o: o.x)
                near = [o.v for o in others if abs(-o.y - lat) < self.W * 1.6 and o.x < 280]
                v = float(np.median(near)) if near else 15.0
                for lon in np.arange(45.0, 280.0, 4.0):
                    ahead = [o for o in inlane if o.x >= lon]
                    behind = [o for o in inlane if o.x < lon]
                    ga = ahead[0].x - ahead[0].length / 2 - (lon + ego.length / 2) if ahead else 1e9
                    gb = lon - ego.length / 2 - (behind[-1].x + behind[-1].length / 2) if behind else 1e9
                    vs = min(v, ahead[0].v if ahead else v)
                    vb = behind[-1].v if behind else 0.0
                    if ga > ka + kb * vs * 1.0 and gb > ka + kb * 1.2 * vb:
                        lid, s, d = self._frenet(lon, lat)
                        ego.lane = w.map.lanes[lid]
                        ego.s, ego.d, ego.d_dot = s, 0.0, 0.0
                        ego.lc_T = 0.0
                        ego.lc_dir = None
                        ego.route = []
                        ego.v = vs
                        ego.a = ego.a_cmd = 0.0
                        ego.update_pose()
                        self.laps += 0 if first else 1
                        w.event("info", f"Lap {self.laps}: joining the recorded traffic in lane {k + 1} "
                                        f"(real traffic clock {self.t_log(w):.0f}s)")
                        return True
        if first:  # total gridlock at the start: begin stopped in the empty run-out, then rejoin
            lid, s, d = self._frenet(self.L + 60.0, self.main[self.nmain // 2])
            ego.lane, ego.s, ego.v, ego.d = w.map.lanes[lid], s, 0.0, 0.0
            ego.route = []
            ego.update_pose()
        return False

    # ---------------------------------------------------- per tick
    def pre(self, w):
        """Before physics: decide which log cars must react, and the reactive cars' accelerations."""
        veh = w.vehicles
        if not veh:
            return
        objs = list(veh.values())
        X = np.array([o.x for o in objs])
        Y = np.array([o.y for o in objs])
        V = np.array([o.v for o in objs])
        Ln = np.array([o.length for o in objs])
        Wd = np.array([o.width for o in objs])
        islog = np.array([self.recs.get(o.id, {}).get("mode") == "log" for o in objs])
        tl = self.t_log(w)
        nonlog = np.nonzero(~islog)[0]
        # 1) log cars whose recorded future runs into a non-log car (ego / reactive) start reacting
        for i in np.nonzero(islog)[0]:
            o = objs[i]
            rec = self.recs[o.id]
            if not len(nonlog):
                break
            near = nonlog[(np.abs(X[nonlog] - X[i]) < 70.0) & (np.abs(Y[nonlog] - Y[i]) < 6.0)]
            if not len(near):
                continue
            hit = False
            lat_now = rec["lat"]
            for tau in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
                st = self._log_at(rec["ti"], tl + tau)
                if st is None:
                    break
                lon_f, lat_f, v_f, _ = st
                for j in near:
                    ox = X[j] + V[j] * tau
                    if abs(-Y[j] - lat_f) >= (Wd[i] + Wd[j]) / 2 + 0.3:
                        continue
                    half = (Ln[i] + Ln[j]) / 2
                    if ox >= lon_f:  # the other car is ahead of where the log would put us
                        if ox - lon_f - half < 2.0 + 0.5 * v_f:
                            hit = True
                    elif abs(lat_f - lat_now) > 0.5 and lon_f - ox - half < 1.5 + 0.4 * V[j]:
                        hit = True  # the recorded lane change would cut in right in front of it
                    if hit:
                        break
                if hit:
                    break
            if hit:
                self._make_reactive(o, rec)
        # 2) reactive cars: IDM on their own recorded path, lane changes only into a real gap
        for i, o in enumerate(objs):
            rec = self.recs.get(o.id)
            if rec is None or rec["mode"] != "react":
                continue
            plon, plat = self._path(rec)
            lon, lat = rec["lon"], rec["lat"]
            tgt = float(np.interp(lon + 4.0 + 0.6 * o.v, plon, plat))
            moving = abs(tgt - lat) > 0.3
            dy_lim = (Wd + o.width) / 2 + 0.25
            same = (np.abs(Y + lat) < dy_lim)
            if moving:
                same = same | (np.abs(Y + tgt) < dy_lim)
            ahead = same & (X > X[i])
            ahead[i] = False
            acc = None
            p = rec["p"]
            if ahead.any():
                j = np.nonzero(ahead)[0]
                gaps = X[j] - X[i] - (Ln[j] + o.length) / 2
                k = int(np.argmin(gaps))
                gap, dv = float(gaps[k]), o.v - float(V[j[k]])
                sstar = p["s0"] + max(0.0, o.v * p["T"] + o.v * dv / (2 * math.sqrt(p["amax"] * p["bcomf"])))
                acc = p["amax"] * (1 - (o.v / p["v0"]) ** 4 - (sstar / max(gap, 0.1)) ** 2)
                if gap < 0.8:
                    acc = -8.5
            if acc is None:
                acc = p["amax"] * (1 - (o.v / p["v0"]) ** 4)
            # a merge lane ends: stop at its end rather than drive off the road
            if lat > self.aux_c - self.W * 0.6 and self.bounds[1] - 20 < lon < self.bounds[2]:
                gap_end = self.bounds[2] - lon - o.length / 2
                acc = min(acc, p["amax"] * (1 - (p["s0"] / max(gap_end, 0.1)) ** 2) if gap_end < 60 else acc)
            o.a_cmd = float(max(-8.5, min(p["amax"], acc)))
            # lane-change gate: hold the current lateral position until the target lane has a real gap
            hold = False
            if moving:
                corr = np.abs(Y + tgt) < dy_lim
                corr[i] = False
                dx = X - X[i]
                lo = -(Ln + o.length) / 2 - 2.5 - np.maximum(0.0, V - o.v) * 2.0
                hi = (Ln + o.length) / 2 + 2.5 + np.maximum(0.0, o.v - V) * 1.5
                hold = bool(np.any(corr & (dx > lo) & (dx < hi)))
            rec["hold"] = hold
            rec["tgt"] = tgt

    def _make_reactive(self, o, rec):
        rec["mode"] = "react"
        p = self.sample()
        z = self.z
        ti = rec["ti"]
        i0, n = int(z["off"][ti]), int(z["n"][ti])
        vmax = float(np.percentile(z["v"][i0:i0 + n], 95))
        p["v0"] = min(36.0, max(10.0, vmax * 1.1, o.v * 1.15))
        rec["p"] = p
        o.flags.add("reactive")
        self.n_react += 1

    def post(self, w, dt):
        """After physics: put every real car where the recording (or its reactive driver) says."""
        tl = self.t_log(w)
        if tl > self.p_len - 2.0:  # recording ran out: start the clock again from the top
            for vid, rec in list(self.recs.items()):
                if rec["mode"] == "log":
                    w.vehicles.pop(vid, None)
                    self.recs.pop(vid)
            self.t_start = 20.0 - w.t
            self.ptr = 0
            self.by_track = {r["ti"] for r in self.recs.values()}
            w.event("info", "Real traffic recording restarted from the beginning")
        self._spawn_due(w)
        gone = []
        for vid, rec in self.recs.items():
            o = w.vehicles.get(vid)
            if o is None:
                gone.append(vid)
                continue
            if rec["mode"] == "log":
                st = self._log_at(rec["ti"], tl)
                if st is None:
                    gone.append(vid)
                    continue
                lon, lat, v, a = st
                nxt = self._log_at(rec["ti"], tl + DTLOG)
                lat_rate = (nxt[1] - lat) / DTLOG if nxt else 0.0
                if o.crashed_at >= 0:  # it was hit: it stops being a recording
                    self._make_reactive(o, rec)
                    rec["lon"], rec["lat"] = lon, lat
                    continue
                rec["lon"], rec["lat"] = lon, lat
                self._set_pose(w, o, lon, lat, v, a, lat_rate)
                self._blink(o, rec, tl)
            else:
                plon, _ = self._path(rec)
                rec["lon"] += o.v * dt
                if rec["lon"] > plon[-1] + 1.0 or rec["lon"] > self.L + 20.0:
                    gone.append(vid)
                    continue
                tgt = rec.get("tgt", rec["lat"])
                rate = 0.0
                if not rec["hold"] and o.crashed_at < 0:
                    lim = min(1.4, 0.25 * o.v + 0.3) * dt
                    step = max(-lim, min(lim, tgt - rec["lat"]))
                    rec["lat"] += step
                    rate = step / dt
                o.blinker = None if abs(tgt - rec["lat"]) < 0.3 or o.signal_habit <= 0 else (
                    "right" if tgt > rec["lat"] else "left")
                a = o.a
                self._set_pose(w, o, rec["lon"], rec["lat"], o.v, a, rate)
        for vid in gone:
            w.vehicles.pop(vid, None)
            self.recs.pop(vid, None)
        ego = w.ego
        if ego.x > self.L + 40.0 and w.tick % 10 == 0:
            self.place_ego(w)  # no gap right now: keep rolling in the run-out and try again shortly

    def _blink(self, o, rec, tl):
        """Turn signals the real driver could have shown: on ~2.5 s before a recorded lane change."""
        if o.signal_habit <= 0:
            o.blinker = None
            return
        st = self._log_at(rec["ti"], tl + 2.5)
        if st is None:
            o.blinker = None
            return
        dlat = st[1] - rec["lat"]
        o.blinker = None if abs(dlat) < 1.4 else ("right" if dlat > 0 else "left")

    def summary(self):
        return {"site": self.site, "clock": None, "cars": len(self.recs),
                "reactive": sum(1 for r in self.recs.values() if r["mode"] == "react"), "dropped": self.dropped,
                "laps": self.laps}
