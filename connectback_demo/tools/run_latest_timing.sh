#!/bin/bash
# Timing with the latest filter (9.20.8: no interval propagation in the input
# check, no level-2 completion; per-rule polytope vertex caps): direct repair
# (R) and the embedded filter (E3), current method, RG and IN layered samples,
# two passes with the cores swapped; the two configurations of a pass run at
# the same time.  Previous runs: results/vertex_cap_timing300 (RG),
# results/in_timing_aligned (IN).
# Usage: [PASSES="1 2"] run_latest_timing.sh <python> <out_dir>
D=$(cd "$(dirname "$0")/.." && pwd)
PYB=$1; O=$2
M="--no-lp-smoothing --counterexample-leads"
mkdir -p $O
for pass in ${PASSES:-1 2}; do
  if [ $pass = 1 ]; then cR=16; cE=20; else cR=20; cE=16; fi
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/R $cR $M &
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/E3 $cE $M --embedded-filter &
  wait
  echo "$(date +%T) pass $pass done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
