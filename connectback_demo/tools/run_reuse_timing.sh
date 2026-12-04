#!/bin/bash
# Timing after the filter speed-ups: direct repair (R), embedded filter as in
# 9.17 (E3old: no constraint reuse, original polytope cpp/archive/polytope_reach_before_9_19.cpp)
# and with constraint reuse + faster polytope (E3new).  Current method
# (--no-lp-smoothing --counterexample-leads), layered sample, two passes with
# the cores rotated; the three configurations of a pass run at the same time.
# Usage: [COHORTS="original prescan prescan_rg1"] [PASSES="2"] run_reuse_timing.sh <python> <out_dir>
D=$(cd "$(dirname "$0")/.." && pwd)
PYB=$1; O=$2
P=$($PYB -c 'import sys; print(sys.prefix)')
V1=$D/cpp/build/libpolytope_reach_before_9_19.so
g++ -O2 -std=c++17 -shared -fPIC -I$P/include -o $V1 $D/cpp/archive/polytope_reach_before_9_19.cpp -L$P/lib -lqhull_r -Wl,-rpath,$P/lib
M="--no-lp-smoothing --counterexample-leads"
mkdir -p $O
for pass in ${PASSES:-1 2}; do
  if [ $pass = 1 ]; then cR=16; cO=20; cN=24; else cR=24; cO=16; cN=20; fi
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/R $cR $M &
  CONNECTBACK_POLYTOPE_LIB=$V1 $D/tools/run_repair_variant.sh $PYB $O/pass$pass/E3old $cO $M --embedded-filter --no-constraint-reuse &
  $D/tools/run_repair_variant.sh $PYB $O/pass$pass/E3new $cN $M --embedded-filter &
  wait
  echo "$(date +%T) pass $pass done" >> $O/run.log
done
echo "$(date +%T) DONE" >> $O/run.log
