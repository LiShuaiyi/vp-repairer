#!/bin/bash
# Level 3 with and without the polytope (doc 9.14), filter only, serially on one
# E-core, order full nopoly | nopoly full.
# Usage: run_l3_ablation.sh <python>; candidates results/layers/l3_ablation/<cohort>_candidates.csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=$(cd "$(dirname "$0")/.." && pwd)
L=$D/results/layers/l3_ablation
PYB=$1
cd /tmp
one() { # <run> <config>
  for c in original prescan prescan_rg1 in in_tail paper_main paper_hand_draft; do
    V=full; [ $c = paper_hand_draft ] && V=hand_draft
    F=""; [ $2 = nopoly ] && F="--no-l3-polytope"
    CRREPAIR_BATCH_IN3_RULE_VARIANT=$V taskset -c 20 $PYB $D/run_rejoin_filter.py --candidates $L/${c}_candidates.csv --unified-anchors --workers 1 $F --output $L/run$1/${c}_$2.csv > $L/run$1/${c}_$2.log 2>&1
  done
  echo "$(date +%T) run$1 $2 done" >> $L/run.log
}
mkdir -p $L/run1 $L/run2
one 1 full; one 1 nopoly; one 2 nopoly; one 2 full
echo "$(date +%T) DONE" >> $L/run.log
