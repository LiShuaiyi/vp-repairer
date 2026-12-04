#!/bin/bash
# One-sided vs rejoin-at-T repair with the runtime breakdown, same cases
# (results/layers/<cohort>_sample_candidates.csv), no filter, serially on one E-core.
# Usage: run_onesided_compare.sh <python> <out_dir> [core=28]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=$(cd "$(dirname "$0")/.." && pwd)
L=$D/results/layers
PYB=$1; O=$2; CORE=${3:-28}
RG="--append-highd-steps 40 --backfill-prefix --target-final-step 59"
A="--limits=-8,3,-10,10 --exact-junction --only-at-end --unified-anchors --with-onesided --workers 1"
mkdir -p $O
cd /tmp
for c in original prescan prescan_rg1 in in_tail paper_main paper_hand_draft; do
  V=full; [ $c = paper_hand_draft ] && V=hand_draft
  X=""; case $c in original|prescan|prescan_rg1) X="$RG";; esac
  CRREPAIR_BATCH_IN3_RULE_VARIANT=$V taskset -c $CORE $PYB $D/run_rejoin_scan.py --candidates $L/${c}_sample_candidates.csv $X $A --output-prefix $O/${c} > $O/${c}.log 2>&1
  echo "$(date +%T) $c done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
