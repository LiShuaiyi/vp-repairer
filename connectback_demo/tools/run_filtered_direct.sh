#!/bin/bash
# Direct rejoin-at-T repair (no filter) of filtered RG cases: how often does the
# repair reach the LP and the monitor although the filter says "no rejoin"?
# Candidates: results/filtered_direct/<cohort>_candidates.csv (all RG1+RG3 and
# RG3 filtered cases, a random subset of the RG1 ones).  One E-core.
# Usage: run_filtered_direct.sh <python> <core>
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=$(cd "$(dirname "$0")/.." && pwd)
O=$D/results/filtered_direct
PYB=$1; CORE=$2
RG="--append-highd-steps 40 --backfill-prefix --target-final-step 59"
A="--limits=-8,3,-10,10 --exact-junction --only-at-end --unified-anchors --workers 1 --no-lp-smoothing --counterexample-leads"
cd /tmp
for c in original prescan prescan_rg1; do
  taskset -c $CORE $PYB $D/run_rejoin_scan.py --candidates $O/${c}_candidates.csv $RG $A --output-prefix $O/$c > $O/$c.log 2>&1
  echo "$(date +%T) $c done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
