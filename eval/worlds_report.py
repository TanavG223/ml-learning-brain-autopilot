"""Sum up a random-world run of the overseer: our planner and the simple baseline driver on the same worlds.

    python -m eval.oversee --worlds 200 --seed0 12000 --profile mix --baselines naive --out runs/worlds.jsonl
    python -m eval.worlds_report runs/worlds.jsonl --out docs/benchmarks/worlds.md
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DRIVERS = (("planner", "Planner"), ("naive", "NaiveDriver (simple baseline)"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval for a fraction of worlds."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def crashed(r) -> bool:
    return bool(r["ego_collision_rows"])


def first(r) -> str | None:
    return r["ego_collision_rows"][0]["category"] if crashed(r) else None


def load(path: str) -> dict:
    """driver -> seed -> record, only for seeds every driver finished."""
    by: dict = {d: {} for d, _ in DRIVERS}
    for line in open(path):
        r = json.loads(line)
        if "error" not in r and r.get("driver") in by:
            by[r["driver"]][r["job"][3]] = r
    both = set.intersection(*(set(v) for v in by.values()))
    return {d: {s: v[s] for s in sorted(both)} for d, v in by.items()}


def report(by: dict) -> str:
    seeds = list(by["planner"])
    n = len(seeds)
    cols = [[by[d][s] for s in seeds] for d, _ in DRIVERS]

    def row(label, f):
        return f"| {label} | " + " | ".join(str(f(q)) for q in cols) + " |"

    def crash_share(q):
        k = sum(map(crashed, q))
        lo, hi = wilson(k, len(q))
        return f"{k} ({100 * k / len(q):.1f}%, {100 * lo:.1f}–{100 * hi:.1f})"

    def per_100km(q):
        return f"{100 * sum(map(crashed, q)) / max(sum(r['ego_km'] for r in q), 0.1):.1f}"

    cats = sorted({first(r) for q in cols for r in q if crashed(r)})
    out = [
        "# Random worlds: planner next to a simple baseline",
        "",
        f"{n} generated worlds (seeds {seeds[0]}–{seeds[-1]}), each with its own roads, weather and traffic, "
        "driven for up to 4 minutes by both drivers. A drive ends early at a crash.",
        "",
        "| | " + " | ".join(name for _, name in DRIVERS) + " |",
        "|---|" + "---:|" * len(DRIVERS),
        row("Kilometres driven", lambda q: f"{sum(r['ego_km'] for r in q):.0f}"),
        row("Worlds with a crash (95% interval)", crash_share),
        row("Crashes per 100 km", per_100km),
    ]
    out += [row(f"… first crash is `{c}`", lambda q, c=c: sum(first(r) == c for r in q)) for c in cats]
    out += [
        row("Near misses", lambda q: sum(r["incidents"].get("near_miss", 0) for r in q)),
        row("Missed turns", lambda q: sum(r["missed_turns"] for r in q)),
        row("Stood still over 75 s", lambda q: sum(r["longest_stop"][0] > 75.0 for r in q)),
        row("Traffic-law violations", lambda q: sum(sum(r["violations"].values()) for r in q)),
    ]
    a, b = by["planner"], by["naive"]
    only_a = sum(crashed(a[s]) and not crashed(b[s]) for s in seeds)
    only_b = sum(crashed(b[s]) and not crashed(a[s]) for s in seeds)
    both = sum(crashed(a[s]) and crashed(b[s]) for s in seeds)
    out += [
        "",
        f"World by world: only the planner crashed in {only_a}, only the baseline in {only_b}, both in {both}, "
        f"neither in {n - only_a - only_b - both}.",
        "",
        "Crash categories come from the simulator's own judge (`at_fault` = the ego caused it). The other "
        "traffic is scripted and includes erratic and wrong-way drivers, so some crashes cannot be avoided.",
        "",
    ]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jsonl")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    text = report(load(a.jsonl))
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
