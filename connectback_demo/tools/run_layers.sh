#!/bin/bash
# Per-level ablation of the embedded filter (doc 9.14): run R, E1, E2, E3 twice
# (order R E1 E2 E3 | E3 E2 E1 R), serially on one E-core.
# Usage: run_layers.sh <python> [sample|extra]
#   sample: candidates results/layers/<cohort>_sample_candidates.csv -> run{1,2}/<cohort>_<cfg>_attempts.csv
#   extra:  candidates results/layers/<cohort>_extra_candidates.csv  -> run{1,2}/<cohort>_<cfg>_extra_attempts.csv
# Launch under a systemd --user unit with the thermal guard, e.g.
#   systemd-run --user --unit=emb-layers -p CPUQuota=100% -p MemoryMax=8G tools/run_layers.sh $PY sample
#   tools/thermal_guard.sh emb-layers results/layers/thermal.log 82 68 &
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=$(cd "$(dirname "$0")/.." && pwd)
L=$D/results/layers
PYB=$1; SET=${2:-sample}
SUF=""; [ "$SET" = extra ] && SUF="_extra"
RG="--append-highd-steps 40 --backfill-prefix --target-final-step 59"
A="--limits=-8,3,-10,10 --exact-junction --only-at-end --unified-anchors --workers 1"
cd /tmp
one() { # <run> <config>
  for c in original prescan prescan_rg1 in in_tail paper_main paper_hand_draft; do
    [ -f $L/${c}_${SET}_candidates.csv ] || continue
    V=full; [ $c = paper_hand_draft ] && V=hand_draft
    X=""; case $c in original|prescan|prescan_rg1) X="$RG";; esac
    case $2 in R) F="";; E1) F="--embedded-filter --filter-max-level 1";; E2) F="--embedded-filter --filter-max-level 2";; E3) F="--embedded-filter --filter-max-level 3";; esac
    CRREPAIR_BATCH_IN3_RULE_VARIANT=$V taskset -c 20 $PYB $D/run_rejoin_scan.py --candidates $L/${c}_${SET}_candidates.csv $X $A $F --output-prefix $L/run$1/${c}_$2$SUF > $L/run$1/${c}_$2$SUF.log 2>&1
  done
  echo "$(date +%T) $SET run$1 $2 done" >> $L/run.log
}
mkdir -p $L/run1 $L/run2
for k in R E1 E2 E3; do one 1 $k; done
for k in E3 E2 E1 R; do one 2 $k; done
echo "$(date +%T) $SET DONE" >> $L/run.log
