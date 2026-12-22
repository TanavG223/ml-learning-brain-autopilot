"""NHTSA FARS / CRSS / CISS zips -> per-table Parquet (for crash-scenario mining).

Reads every *.csv member straight out of datasets/nhtsa/<system>/<year>/*.zip
(no extraction to disk) and writes
    datasets/processed/nhtsa/<system>/<TABLE>/year=<year>/data.parquet
so DuckDB can query a table across years:
    SELECT * FROM read_parquet('datasets/processed/nhtsa/fars/ACCIDENT/*/*.parquet',
                               hive_partitioning=true, union_by_name=true)

All columns are stored as strings (codes change between years; cast in SQL).
CSV files are latin-1 encoded. Run isolated (inputs are untrusted downloads):
    uv run --project data python -I data/convert/nhtsa.py
"""

from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "datasets" / "nhtsa"
DST = REPO / "datasets" / "processed" / "nhtsa"


def main():
    n_tables = n_rows = 0
    for z in sorted(SRC.glob("*/*/*.zip")):
        system, year = z.parent.parent.name, z.parent.name
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                name = Path(info.filename).name
                if info.is_dir() or not name.lower().endswith(".csv"):
                    continue
                table = re.sub(r"[^A-Za-z0-9_]+", "_", Path(name).stem).upper()
                dest = DST / system / table / f"year={year}" / "data.parquet"
                if dest.exists():
                    continue
                with zf.open(info) as fh:
                    df = pd.read_csv(io.TextIOWrapper(fh, encoding="latin-1"), dtype=str,
                                     keep_default_na=False, low_memory=False)
                df.columns = [c.strip().lstrip("﻿").lstrip("ï»¿") for c in df.columns]
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".tmp")
                pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
                tmp.replace(dest)
                n_tables += 1
                n_rows += len(df)
                print(f"{system} {year} {table}: {len(df)} rows", flush=True)
    print(f"done: {n_tables} tables, {n_rows} rows -> {DST}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
