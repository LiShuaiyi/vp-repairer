#!/bin/bash
# Final timing: direct repair (R) vs embedded filter (E3), current method
# (--no-lp-smoothing --counterexample-leads), layered sample, two passes with
# the cores swapped.  R and E3 of one pass run at the same time on two E-cores.
# Usage: run_final_timing.sh <python> <out_dir>
D=$(cd "$(dirname "$0")/.." && pwd)
PYB=$1; O=$2
M="--no-lp-smoothing --counterexample-leads"
for pass in 1 2; do
  if [ $pass = 1 ]; then cR=20; cE=28; else cR=28; cE=20; fi
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/R $cR $M &
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/E3 $cE $M --embedded-filter &
  wait
  echo "$(date +%T) pass $pass done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
