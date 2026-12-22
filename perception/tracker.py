"""From detections (one picture at a time, noisy, doubled across cameras) to road users with a speed and a history.

A Kalman filter per road user in map coordinates. Distance from one camera is much less certain than direction, so
every measurement keeps its own shape (long along the line of sight, thin across it). A new thing is only reported
once it has been seen twice, or straight away when the detector is sure and it is close; one that is not seen for
`COAST` seconds is carried on at its last speed and then dropped.
"""
from __future__ import annotations

import math

import numpy as np

from .mapmatch import wrap

COAST = 1.0
ACC = {"vehicle": 3.5, "cyclist": 2.0, "person": 1.6, "object": 1.2}  # how suddenly each can change speed (m/s2)
KIN = {"vehicle": ("vehicle", "cyclist"), "cyclist": ("cyclist", "person", "vehicle"),
       "person": ("person", "cyclist", "object"), "object": ("object", "person", "vehicle")}


class Track:
    __slots__ = ("id", "x", "P", "votes", "l", "w", "z", "h", "t", "born", "hits", "score", "brake", "blink", "blink_t", "a",
                 "lane", "still", "stop_lane", "stop_t", "v_prev", "seen", "hw", "misses")

    def __init__(self, i, d, x, y, h, t, R, v0, Pv):
        self.id = i
        self.x = np.array([x, y, v0[0], v0[1]], float)
        self.P = np.zeros((4, 4))
        self.P[:2, :2], self.P[2:, 2:] = R, Pv
        self.votes = {d["cls"]: d["score"]}
        self.l, self.w, self.z, self.h = d["l"], d["w"], d["z"], h
        self.t = self.born = t
        self.hits, self.misses, self.score = 1, 0, d["score"]
        self.brake, self.blink, self.blink_t, self.a, self.lane = 0.6 * d["brake"], None, -9.0, 0.0, None
        self.still, self.stop_lane, self.stop_t = -1.0, "", -1.0
        self.v_prev, self.seen = None, True

    @property
    def cls(self):
        return max(self.votes, key=self.votes.get)

    @property
    def speed(self):
        return math.hypot(self.x[2], self.x[3])


class Tracker:
    def __init__(self, matcher):
        self.mm = matcher
        self.tracks: list[Track] = []
        self.n = 0
        self.t = None

    # ------------------------------------------------------------------ one round of pictures
    def update(self, dets, ego, t):
        """dets: Detector output (car frame) taken at time t from pose ego = (x, y, h, v, length, width)."""
        ce, se = math.cos(ego[2]), math.sin(ego[2])
        Z = []
        for d in dets:
            if d["cls"].startswith("sig") or d["range"] > 170.0:
                continue
            if abs(d["x"]) < ego[4] / 2 - 0.1 and abs(d["y"]) < ego[5] / 2 - 0.1:
                continue  # our own body
            if d["z"] < -4.0 or d["z"] > 6.0:
                continue
            az = d["az"] + ego[2]
            c, s = math.cos(az), math.sin(az)
            U = np.array([[c, -s], [s, c]])
            R = U @ np.diag([d["sd_r"] ** 2, d["sd_t"] ** 2]) @ U.T
            Z.append({"d": d, "p": np.array([ego[0] + d["x"] * ce - d["y"] * se, ego[1] + d["x"] * se + d["y"] * ce]),
                      "R": R, "h": d["h"] + ego[2]})
        Z = self._merge(Z)
        self._predict(t)
        self._match(Z, t)
        self.tracks = [k for k in self.tracks if t - k.t <= (COAST if k.hits >= 3 else 0.35)]
        self.t = t

    def _merge(self, Z):
        """The same road user seen by two cameras (or in the near and far front pictures): one measurement."""
        Z.sort(key=lambda z: z["d"]["sd_r"])
        out = []
        for z in Z:
            hit = None
            for o in out:
                if z["d"]["view"] in o["views"] or z["d"]["cls"] not in KIN[o["d"]["cls"]]:
                    continue
                e = z["p"] - o["p"]
                S = z["R"] + o["R"] + np.eye(2) * (0.15 * min(max(o["d"]["l"], 0.6), 6.0)) ** 2
                if float(e @ np.linalg.solve(S, e)) < 9.0:
                    hit = o
                    break
            if hit is None:
                z["views"] = {z["d"]["view"]}
                out.append(z)
                continue
            A, B = np.linalg.inv(hit["R"]), np.linalg.inv(z["R"])
            hit["R"] = np.linalg.inv(A + B)
            hit["p"] = hit["R"] @ (A @ hit["p"] + B @ z["p"])
            hit["views"].add(z["d"]["view"])
            a, b = hit["d"], z["d"]
            hit["d"] = dict(a, score=1 - (1 - a["score"]) * (1 - b["score"]), brake=a["brake"] or b["brake"],
                            blink=a["blink"] or b["blink"])
        return out

    def _predict(self, t):
        if self.t is None or t <= self.t:
            return
        dt = t - self.t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        for k in self.tracks:
            k.x = F @ k.x
            q = ACC[k.cls] ** 2
            G = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
            Q = np.zeros((4, 4))
            Q[np.ix_((0, 2), (0, 2))] = G
            Q[np.ix_((1, 3), (1, 3))] = G
            k.P = F @ k.P @ F.T + Q + np.diag([1e-3, 1e-3, 0, 0])
            k.seen = False

    def _match(self, Z, t):
        pairs = []
        for i, k in enumerate(self.tracks):
            kin = KIN[k.cls]
            for j, z in enumerate(Z):
                e = z["p"] - k.x[:2]
                if abs(e[0]) + abs(e[1]) > 25.0 or z["d"]["cls"] not in kin:
                    continue
                S = k.P[:2, :2] + z["R"]
                m = float(e @ np.linalg.solve(S, e))
                if m < 13.8:
                    pairs.append((m + math.log(max(np.linalg.det(S), 1e-9)) * 0.5 + (0 if z["d"]["cls"] == k.cls else 2.0), i, j))
        pairs.sort()
        ti, zj = set(), set()
        for _, i, j in pairs:
            if i in ti or j in zj:
                continue
            ti.add(i)
            zj.add(j)
            self._feed(self.tracks[i], Z[j], t)
        for i, k in enumerate(self.tracks):
            if i not in ti:
                k.misses += 1
        for j, z in enumerate(Z):
            if j in zj:
                continue
            # right on top of something already tracked, only less sure: the detector stuttering, not a new car
            if any(float(np.hypot(*(z["p"] - k.x[:2]))) < 0.35 * max(k.l, 0.8) + 0.3 and k.seen for k in self.tracks):
                continue
            self._new(z, t)

    def _new(self, z, t):
        d, (x, y), h = z["d"], z["p"], z["h"]
        v0, Pv = (0.0, 0.0), np.eye(2) * 2.0 ** 2
        if d["cls"] in ("vehicle", "cyclist"):
            # nothing is known of its speed yet, except that vehicles move the way they point
            top = 9.0 if d["cls"] == "vehicle" else 4.0
            c, s = math.cos(h), math.sin(h)
            U = np.array([[c, -s], [s, c]])
            Pv = U @ np.diag([top ** 2, 1.0]) @ U.T
            m = self.mm.vehicle(x, y, h)
            if m is not None:
                g = 0.55 * m[0].speed_limit if d["cls"] == "vehicle" else 3.0
                g = 0.0 if d["brake"] else g
                v0 = (g * c, g * s)
        self.n += 1
        self.tracks.append(Track(self.n, d, x, y, h, t, z["R"], v0, Pv))

    def _feed(self, k, z, t):
        d = z["d"]
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1
        S = k.P[:2, :2] + z["R"]
        K = k.P @ H.T @ np.linalg.inv(S)
        k.x = k.x + K @ (z["p"] - k.x[:2])
        k.P = (np.eye(4) - K @ H) @ k.P
        k.votes = {c: 0.9 * v for c, v in k.votes.items()}
        k.votes[d["cls"]] = k.votes.get(d["cls"], 0.0) + d["score"]
        g = max(1.0 / (k.hits + 1), 0.08)
        k.l += (d["l"] - k.l) * g
        k.w += (d["w"] - k.w) * g
        k.z += (d["z"] - k.z) * 0.3
        cls = k.cls
        if cls in ("vehicle", "cyclist"):
            # which way it points: what the pictures say, and (once it moves) the way it goes
            k.h = wrap(k.h + wrap(z["h"] - k.h) * (0.5 if abs(wrap(z["h"] - k.h)) < 1.2 else 0.35))
            v = k.speed
            if v > 2.5 and k.hits > 4:
                go = math.atan2(k.x[3], k.x[2])
                if abs(wrap(go - k.h)) < 0.6:
                    k.h = wrap(k.h + wrap(go - k.h) * min(0.05 * v, 0.4))
            # a vehicle does not slide sideways: hold the sideways speed down to what its turning allows
            c, s = math.cos(k.h), math.sin(k.h)
            H2 = np.array([[0, 0, -s, c]])
            r = 0.6 + 0.08 * v
            S2 = float((H2 @ k.P @ H2.T)[0, 0]) + r * r
            K2 = (k.P @ H2.T) / S2
            k.x = k.x + K2[:, 0] * (0.0 - float((H2 @ k.x)[0]))
            k.P = (np.eye(4) - K2 @ H2) @ k.P
        elif k.speed > 0.5:
            k.h = math.atan2(k.x[3], k.x[2])
        k.brake += (float(d["brake"]) - k.brake) * 0.5
        if d["blink"]:
            k.blink, k.blink_t = d["blink"], t
        elif t - k.blink_t > 0.9:
            k.blink = None
        dt = max(t - k.t, 0.05)
        v = k.x[2] * math.cos(k.h) + k.x[3] * math.sin(k.h)
        if k.v_prev is not None and k.hits > 4:
            k.a += (min(max((v - k.v_prev) / dt, -10.0), 5.0) - k.a) * 0.25
        k.v_prev = v
        k.t, k.seen, k.misses = t, True, 0
        k.hits += 1
        k.score = 0.7 * k.score + 0.3 * d["score"]

    # ------------------------------------------------------------------ what is worth telling the driver
    def reported(self, ego):
        for k in self.tracks:
            near = math.hypot(k.x[0] - ego[0], k.x[1] - ego[1]) < 25.0
            if k.hits >= 3 or (k.hits >= 2 and (near or k.score > 0.5)) or (near and k.score > 0.75):
                yield k
