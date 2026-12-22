"""Open-loop check of LearnedPredictor inside the simulator (reads sim/, changes nothing).

    uv run python -m learn.sim_check

Runs 30 s of the city and highway maps, predicts every agent within 75 m of the ego every 2 s through
HistoryBuffer + predict() (the integration path in learn/README.md), and scores the predictions
against where the sim agents actually are 5 s later. Also compares with constant velocity.
"""
import time
import numpy as np
from sim.agents import Ped
from harness.session import Session
from learn.predictor import LearnedPredictor, HistoryBuffer, headings_from_xy

def main():
    for m in ("city", "highway"):
        s = Session(map_name=m, seed=1)
        w = s.world
        ego = s.ego if hasattr(s, "ego") else w.ego
        pred, hist = LearnedPredictor.load(), HistoryBuffer()
        kind = lambda o: "ped" if isinstance(o, Ped) else o.kind
        errs, ts, ns, cverr, top1, spd = [], [], [], [], [], []
        pending = []
        for k in range(int(30 / w.dt) if hasattr(w, "dt") else 600):
            s.step()
            objs = [o for o in w.objs if not getattr(o, "dead", False)]
            hist.push(w.t, [o.id for o in objs], [(o.x, o.y) for o in objs])
            # score pending predictions made 5 s ago against where agents actually are now
            for (t0, ids, fut, cvp, pr, sp) in [p for p in pending if abs(w.t - p[0] - 5.0) < 1e-6]:
                pos = {o.id: (o.x, o.y) for o in objs}
                for i, oid in enumerate(ids):
                    if oid in pos:
                        e = np.linalg.norm(fut[i, :, -1] - np.array(pos[oid]), axis=-1)
                        errs.append(e.min()); top1.append(e[pr[i].argmax()])
                        cverr.append(np.linalg.norm(cvp[i] - np.array(pos[oid])))
                        spd.append(sp[i])
            if abs(w.t * 10 - round(w.t * 10)) < 1e-6 and round(w.t * 10) % 20 == 0 and w.t > 2.5:
                others = [o for o in objs if o is not ego and (o.x - ego.x) ** 2 + (o.y - ego.y) ** 2 < 75 ** 2]
                if not others:
                    continue
                H, V = hist.get([o.id for o in others], w.t)
                EH, EV = hist.get([ego.id], w.t)
                a = time.perf_counter()
                fut, pr = pred.predict(H, V, [kind(o) for o in others], np.array([o.h for o in others]),
                                       context_xy=EH, context_valid=EV, context_kinds=["car"])
                heads = headings_from_xy(fut, H[:, -1], np.array([o.h for o in others]))
                ts.append(time.perf_counter() - a)
                ns.append(len(others))
                assert np.isfinite(fut).all() and np.isfinite(heads).all()
                v = (H[:, -1] - H[:, -6]) / 0.5
                pending.append((w.t, [o.id for o in others], fut, H[:, -1] + 5 * v, pr, np.linalg.norm(v, axis=1)))
        print(m, "calls", len(ts), "mean N", np.mean(ns).round(1), "max N", max(ns), "median ms", round(np.median(ts) * 1e3, 2),
              "| minFDE6 over", len(errs), "agents: median", round(float(np.median(errs)), 2),
              "mean", round(float(np.mean(errs)), 2), "MR", round(float(np.mean(np.array(errs) > 2)), 3), "| top1 FDE", round(float(np.median(top1)), 2),
              "CV FDE", round(float(np.median(cverr)), 2), "| means: top1", round(float(np.mean(top1)), 2), "CV", round(float(np.mean(cverr)), 2), "CV MR", round(float(np.mean(np.array(cverr) > 2)), 3), "speed q", np.quantile(spd, [.1, .5, .9]).round(1))


if __name__ == "__main__":
    main()
