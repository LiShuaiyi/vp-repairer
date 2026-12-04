#!/bin/bash
# IN timing after the 9.20 fixes (turning / conflict regions sampled with the
# monitor's semantics, aligned pastified tv): direct repair (R) and the
# embedded filter (E3), current method, IN layered sample, two passes with the
# cores rotated; the two configurations of a pass run at the same time.
# The same sample with the code before the fixes: results/reuse_timing (R, E3new).
# Usage: [PASSES="1 2"] run_in_timing.sh <python> <out_dir>
D=$(cd "$(dirname "$0")/.." && pwd)
PYB=$1; O=$2
M="--no-lp-smoothing --counterexample-leads"
export COHORTS="in in_tail paper_main paper_hand_draft"
mkdir -p $O
for pass in ${PASSES:-1 2}; do
  if [ $pass = 1 ]; then cR=16; cE=20; else cR=20; cE=16; fi
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/R $cR $M &
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/E3 $cE $M --embedded-filter &
  wait
  echo "$(date +%T) pass $pass done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
