#!/usr/bin/env bash
# The whole pipeline in order. Extra arguments go to every step as config overrides, e.g.
#   bash scripts/run_all.sh --set work_dir=/content/drive/MyDrive/yzm5110/results
set -euo pipefail
cd "$(dirname "$0")/.."
ARGS=("$@")

python scripts/prepare_data.py "${ARGS[@]}"
python scripts/run_passes.py "${ARGS[@]}"                 # GPU, the long step
python scripts/run_clip.py "${ARGS[@]}"                   # GPU, a few minutes
python scripts/evaluate.py "${ARGS[@]}"                   # CPU
python scripts/run_passes.py --tag seeds "${ARGS[@]}"     # GPU, extra VCD noise seeds
python scripts/noise_seeds.py "${ARGS[@]}"
python scripts/run_passes.py --tag probes "${ARGS[@]}"    # GPU, perturbation probes
python scripts/probe_baseline.py "${ARGS[@]}"
python scripts/run_robustness.py "${ARGS[@]}"             # GPU
python scripts/run_latency.py "${ARGS[@]}"                # GPU
python scripts/failure_analysis.py "${ARGS[@]}"
python scripts/make_tables.py "${ARGS[@]}"

# side experiment: place names and disaster damage
python scripts/cue_prepare.py "${ARGS[@]}"
python scripts/cue_run.py "${ARGS[@]}"                    # GPU
python scripts/cue_analyze.py "${ARGS[@]}"
python scripts/make_tables.py "${ARGS[@]}"
