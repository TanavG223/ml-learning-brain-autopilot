"""Build datasets/index.duckdb: per-scenario stats over all converted trajectories.

Scans datasets/processed/trajectories/*/*.parquet (every converter's output)
and writes:

  scenarios   one row per scenario_id:
                source, location, split, file,
                n_rows, n_tracks, n_vehicle, n_pedestrian, n_cyclist,
                n_motorcycle, n_bus, n_truck, n_unknown,
                duration_s, n_timesteps,
                has_pedestrians, has_cyclists, has_motorcycles,
                max_density        max # agents present at one timestamp (all types)
                max_density_road_users   same, excluding agent_type='unknown'
                                         (AV2 static/background objects)
                max_vru_density    max # pedestrians+cyclists at one timestamp
                mean_speed_mps, max_speed_mps (over road users),
                x_min, x_max, y_min, y_max
  sources     row/scenario totals per source/location/split
  trajectories  VIEW over the Parquet files (absolute paths; rebuild the
                index if datasets/ moves)

Usage:
    uv run --project data python -I data/convert/build_index.py
Example:
    duckdb datasets/index.duckdb "SELECT * FROM scenarios WHERE has_pedestrians
        AND n_cyclist > 0 ORDER BY max_vru_density DESC LIMIT 20"
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb

REPO = Path(__file__).resolve().parents[2]
TRAJ = REPO / "datasets" / "processed" / "trajectories"
DB = REPO / "datasets" / "index.duckdb"


def main():
    files = sorted(TRAJ.glob("*/*.parquet"))
    if not files:
        sys.exit(f"no parquet under {TRAJ}; run the converters first")
    glob = str(TRAJ / "*" / "*.parquet")
    tmp = DB.with_suffix(".tmp.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute("SET memory_limit='10GB'")
    con.execute("SET preserve_insertion_order=false")
    t0 = time.time()
    src = f"read_parquet('{glob}', filename=true)"
    con.execute(f"""
    CREATE TABLE scenarios AS
    WITH t AS (
        SELECT *, CAST(round(timestamp_s * 10) AS BIGINT) AS tick,
               sqrt(vx_mps * vx_mps + vy_mps * vy_mps) AS speed
        FROM {src}
    ),
    per_tick AS (
        SELECT scenario_id,
               max(n_all) AS max_density,
               max(n_ru) AS max_density_road_users,
               max(n_vru) AS max_vru_density,
               count(*) AS n_timesteps
        FROM (
            SELECT scenario_id, tick,
                   count(*) AS n_all,
                   count(*) FILTER (WHERE agent_type <> 'unknown') AS n_ru,
                   count(*) FILTER (WHERE agent_type IN ('pedestrian', 'cyclist')) AS n_vru
            FROM t GROUP BY scenario_id, tick
        ) GROUP BY scenario_id
    ),
    per_sc AS (
        SELECT scenario_id,
               any_value(source) AS source,
               any_value(location) AS location,
               any_value(split) AS split,
               any_value(filename) AS file,
               count(*) AS n_rows,
               count(DISTINCT track_id) AS n_tracks,
               count(DISTINCT track_id) FILTER (WHERE agent_type = 'vehicle') AS n_vehicle,
               count(DISTINCT track_id) FILTER (WHERE agent_type = 'pedestrian') AS n_pedestrian,
               count(DISTINCT track_id) FILTER (WHERE agent_type = 'cyclist') AS n_cyclist,
               count(DISTINCT track_id) FILTER (WHERE agent_type = 'motorcycle') AS n_motorcycle,
               count(DISTINCT track_id) FILTER (WHERE agent_type = 'bus') AS n_bus,
               count(DISTINCT track_id) FILTER (WHERE agent_type = 'truck') AS n_truck,
               count(DISTINCT track_id) FILTER (WHERE agent_type = 'unknown') AS n_unknown,
               max(timestamp_s) - min(timestamp_s) AS duration_s,
               avg(speed) FILTER (WHERE agent_type <> 'unknown') AS mean_speed_mps,
               max(speed) FILTER (WHERE agent_type <> 'unknown') AS max_speed_mps,
               min(x_m) AS x_min, max(x_m) AS x_max, min(y_m) AS y_min, max(y_m) AS y_max
        FROM t GROUP BY scenario_id
    )
    SELECT s.scenario_id, s.source, s.location, s.split, s.file,
           s.n_rows, s.n_tracks, s.n_vehicle, s.n_pedestrian, s.n_cyclist, s.n_motorcycle,
           s.n_bus, s.n_truck, s.n_unknown, s.duration_s, p.n_timesteps,
           s.n_pedestrian > 0 AS has_pedestrians,
           s.n_cyclist > 0 AS has_cyclists,
           s.n_motorcycle > 0 AS has_motorcycles,
           p.max_density, p.max_density_road_users, p.max_vru_density,
           s.mean_speed_mps, s.max_speed_mps, s.x_min, s.x_max, s.y_min, s.y_max
    FROM per_sc s JOIN per_tick p USING (scenario_id)
    ORDER BY s.source, s.scenario_id
    """)
    con.execute("""
    CREATE TABLE sources AS
    SELECT source, location, split, count(*) AS n_scenarios, sum(n_rows) AS n_rows,
           sum(n_tracks) AS n_tracks, sum(n_pedestrian) AS n_pedestrian_tracks,
           sum(n_cyclist) AS n_cyclist_tracks,
           avg(duration_s) AS mean_duration_s, max(max_density) AS max_density
    FROM scenarios GROUP BY ALL ORDER BY source, location, split
    """)
    con.execute(f"CREATE VIEW trajectories AS SELECT * FROM read_parquet('{glob}')")
    con.execute(
        "CREATE TABLE meta AS SELECT now() AS built_at, ? AS trajectories_glob, ? AS n_files",
        [glob, len(files)])
    con.close()
    tmp.replace(DB)
    con = duckdb.connect(str(DB), read_only=True)
    print(con.execute("SELECT * FROM sources").df().to_string(), flush=True)
    tot = con.execute("SELECT count(*), sum(n_rows) FROM scenarios").fetchone()
    print(f"index: {tot[0]} scenarios, {tot[1]} rows, {len(files)} files, "
          f"{time.time() - t0:.0f}s -> {DB}", flush=True)


if __name__ == "__main__":
    main()
