#!/bin/bash
# Rejoin-at-T repair (no filter) with extra options on the layered sample
# (results/layers/<cohort>_{sample,extra}_candidates.csv), serially on one E-core.
# Usage: [COHORTS="original prescan"] run_repair_variant.sh <python> <out_dir> <core> [extra scan options...]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=$(cd "$(dirname "$0")/.." && pwd)
L=$D/results/layers
PYB=$1; O=$2; CORE=$3; shift 3
RG="--append-highd-steps 40 --backfill-prefix --target-final-step 59"
A="--limits=-8,3,-10,10 --exact-junction --only-at-end --unified-anchors --workers 1"
mkdir -p $O
cd /tmp
for set in sample extra; do
  for c in ${COHORTS:-original prescan prescan_rg1 in in_tail paper_main paper_hand_draft}; do
    [ -f $L/${c}_${set}_candidates.csv ] || continue
    V=full; [ $c = paper_hand_draft ] && V=hand_draft
    X=""; case $c in original|prescan|prescan_rg1) X="$RG";; esac
    CRREPAIR_BATCH_IN3_RULE_VARIANT=$V taskset -c $CORE $PYB $D/run_rejoin_scan.py --candidates $L/${c}_${set}_candidates.csv $X $A "$@" --output-prefix $O/${c}_${set} > $O/${c}_${set}.log 2>&1
    echo "$(date +%T) $c $set done" >> $O/run.log
  done
done
echo "$(date +%T) DONE" >> $O/run.log
