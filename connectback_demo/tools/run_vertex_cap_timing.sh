#!/bin/bash
# Timing of the per-rule polytope vertex cap (9.20): direct repair (R), the
# embedded filter without the cap (E3nocap) and with it (E3cap, the method).
# Current method (--no-lp-smoothing --counterexample-leads), layered sample,
# two passes with the cores rotated; the three configurations of a pass run at
# the same time.  Analysis: TIMING_CFGS=R,E3nocap,E3cap python analyze_reuse_timing.py <out_dir>
# Usage: [COHORTS="original prescan prescan_rg1"] [PASSES="1 2"] run_vertex_cap_timing.sh <python> <out_dir>
D=$(cd "$(dirname "$0")/.." && pwd)
PYB=$1; O=$2
M="--no-lp-smoothing --counterexample-leads"
mkdir -p $O
for pass in ${PASSES:-1 2}; do
  if [ $pass = 1 ]; then cR=16; cO=20; cN=24; else cR=24; cO=16; cN=20; fi
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/R $cR $M &
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/E3nocap $cO $M --embedded-filter --no-polytope-vertex-cap &
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/E3cap $cN $M --embedded-filter &
  wait
  echo "$(date +%T) pass $pass done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
