#!/usr/bin/env bash
# Full AV2 val split, then train up to a per-split cap. Resumable: re-run to continue.
# Usage: nohup data/download/run_av2_background.sh [TRAIN_MAX_GB] > datasets/_logs/av2.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
TRAIN_MAX_GB="${1:-40}"
uv run --project data python data/download/av2.py --split val
uv run --project data python data/download/av2.py --split train --max-gb "$TRAIN_MAX_GB"
