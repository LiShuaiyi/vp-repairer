#!/bin/bash
# Filter only, current code, on the level-3 ablation candidates (results/layers/l3_ablation/<cohort>_candidates.csv),
# serially on one E-core; compared with results/layers/l3_ablation/run1/<cohort>_full.csv (code before the speed-up).
# Usage: run_filter_speed.sh <python> <out_dir>
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=$(cd "$(dirname "$0")/.." && pwd)
C=$D/results/layers/l3_ablation
PYB=$1; O=$2
mkdir -p $O
cd /tmp
for c in original prescan prescan_rg1 in in_tail paper_main paper_hand_draft; do
  V=full; [ $c = paper_hand_draft ] && V=hand_draft
  CRREPAIR_BATCH_IN3_RULE_VARIANT=$V taskset -c 20 $PYB $D/run_rejoin_filter.py --candidates $C/${c}_candidates.csv --unified-anchors --workers 1 --output $O/${c}.csv > $O/${c}.log 2>&1
  echo "$(date +%T) $c done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
