#!/usr/bin/env bash
# Small runnable example: 40 photos, one split seed. About 10 minutes on a Colab GPU.
# Writes to data_smoke/ and results_smoke/ and shares the photo folder with the full run.
set -euo pipefail
cd "$(dirname "$0")/.."
S=(--set data_dir=data_smoke images_dir=data/images work_dir=results_smoke questions.max_images=40
   quality.extra_train_images=300 "splits.seeds=[0]" robustness.n_images=8 latency.n_questions=10 latency.warmup=2
   bootstrap.n=200 "$@")

python scripts/prepare_data.py "${S[@]}"
python scripts/run_passes.py "${S[@]}"
python scripts/run_clip.py "${S[@]}"
python scripts/evaluate.py "${S[@]}"
python scripts/run_robustness.py "${S[@]}"
python scripts/run_latency.py "${S[@]}"
python scripts/failure_analysis.py "${S[@]}"
python scripts/make_tables.py "${S[@]}"
