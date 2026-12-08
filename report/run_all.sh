#!/usr/bin/env bash
set -euo pipefail

# ── Settings ─────────────────────────────────────────────────────────────────
# One job at a time: the heavy ones load all predictions
cd "$(dirname "$0")"
[ -f ../.env ] || { echo "copy .env.example to .env at the repository root and set the paths"; exit 1; }
# Read .env as KEY=VALUE lines, not as shell code: tolerates CRLF endings, quotes, spaces and a leading ~;
# relative paths are taken from the repository root, as in paths.py
ROOT=$(cd .. && pwd)
while IFS= read -r line || [ -n "$line" ]; do
  line=${line%$'\r'}
  [[ -z "${line// }" || "$line" =~ ^[[:space:]]*# || "$line" != *=* ]] && continue
  key=$(echo "${line%%=*}" | xargs); val=${line#*=}
  val=$(echo "$val" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e "s/^['\"]//" -e "s/['\"]$//")
  [[ "$val" == "~"* ]] && val="$HOME${val:1}"
  [[ "$key" =~ _DIR$|^PYTHON$ && -n "$val" && "$val" != /* && "$val" == */* ]] && val="$ROOT/$val"
  [ -z "${!key:-}" ] && export "$key=$val"
done < ../.env
# The runs to report: $RUNS_DIR/{main,sham}_fold{0,1,2} (see README, "Which models the report describes")
RUNS_DIR=${RUNS_DIR:-$ROOT/runs}
export RUNS_DIR
for m in main sham; do for k in 0 1 2; do
  [ -f "$RUNS_DIR/${m}_fold$k/eval/predictions.pkl" ] || { echo "missing $RUNS_DIR/${m}_fold$k/eval/predictions.pkl: set RUNS_DIR in .env"; exit 1; }
done; done
echo "runs: $(readlink -f "$RUNS_DIR/main_fold0") (main), $(readlink -f "$RUNS_DIR/sham_fold0") (sham)"
PY=${PYTHON:-python}
export KMP_AFFINITY=disabled
run() { echo "=== $* ($(date +%H:%M))"; nice -n 10 "$PY" "$@"; }

# ── Steps (README: what each one writes, and where it appears) ───────────────
run crop_sampling.py  # needs the GPU predictions of variance_crop*.py (see README)
run aoh_check.py
run compute_regression_bootstrap.py
run pairwise_check.py
run pairwise_overlap.py
run mixed_birds.py
run habitat_gradient.py
run copresence_check.py
run ancestry_check.py
run order_probe.py  # needs eval.npz of scripts/extract_features.py
run compute_regression_benchmark.py
run group_ovr_ablation.py main
run group_ovr_ablation.py presence
run hist_from_boxes.py  # needs eval.npz of scripts/extract_features.py
run hist_from_boxes.py --condition A2  # needs cond_A2.npz of scripts/extract_features.py
run hist_baseline.py crops
run hist_baseline.py crops L
run hist_baseline.py crops ab
run hist_baseline.py crops_A2
run hist_baseline.py crops_A2 L
run hist_compare.py
run attention_position.py
run crop_attention.py
run sex_groups.py
run viewsex_groups.py
run dimorph_robust.py
run ablation_subsets_groups.py
run spatial_subsets.py
run figures.py  # the six figures of the report, from data/ and metrics.csv of the runs
cp results_README.md results/README.md
echo "done: results/"
