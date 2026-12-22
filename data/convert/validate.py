"""Sanity checks over converted trajectories (schema, ranges, outliers).

    uv run --project data python -I data/convert/validate.py

Prints, per source/location: rows, scenarios, agent-type mix, NaN-heading
share, speed percentiles, the share of rows above a physical speed limit
(vehicles 70 m/s, pedestrians 4 m/s, cyclists 15 m/s), and duplicate
(scenario, track, timestamp) keys. Exits non-zero on schema mismatch or
duplicate keys.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from schema import AGENT_TYPES, SCHEMA  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TRAJ = REPO / "datasets" / "processed" / "trajectories"


def main():
    files = sorted(TRAJ.glob("*/*.parquet"))
    bad = 0
    for f in files:
        if not pq.read_schema(f).equals(SCHEMA, check_metadata=False):
            print(f"SCHEMA MISMATCH: {f}")
            bad += 1
    glob = str(TRAJ / "*" / "*.parquet")
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    print(con.execute(f"""
        SELECT source, location, count(*) AS rows, count(DISTINCT scenario_id) AS scenarios,
               round(avg((heading_rad IS NULL)::INT), 4) AS nan_heading,
               round(quantile_cont(sqrt(vx_mps*vx_mps + vy_mps*vy_mps), 0.5), 2) AS v_p50,
               round(quantile_cont(sqrt(vx_mps*vx_mps + vy_mps*vy_mps), 0.999), 2) AS v_p999,
               round(avg((sqrt(vx_mps*vx_mps + vy_mps*vy_mps) > CASE agent_type
                    WHEN 'pedestrian' THEN 4 WHEN 'cyclist' THEN 15 ELSE 70 END)::INT), 6) AS over_limit,
               count(*) FILTER (WHERE agent_type NOT IN {AGENT_TYPES}) AS bad_type
        FROM read_parquet('{glob}') GROUP BY ALL ORDER BY ALL
    """).df().to_string())
    print(con.execute(f"""
        SELECT source, agent_type, count(*) AS rows
        FROM read_parquet('{glob}') GROUP BY ALL ORDER BY source, rows DESC
    """).df().to_string())
    dups = con.execute(f"""
        SELECT count(*) FROM (SELECT scenario_id, track_id, timestamp_s, count(*) c
        FROM read_parquet('{glob}') GROUP BY ALL HAVING c > 1)
    """).fetchone()[0]
    print(f"duplicate (scenario, track, timestamp) keys: {dups}")
    print(f"{len(files)} files, schema mismatches: {bad}")
    return 1 if (bad or dups) else 0


if __name__ == "__main__":
    sys.exit(main())
