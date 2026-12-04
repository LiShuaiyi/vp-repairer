#!/bin/bash
# Full rerun of the 7 data sets with the current method: rejoin at T with the
# embedded filter, no smoothing LP, counterexample-guided safe-distance leads,
# plus the one-sided repair for comparison.  3 processes on E-cores 16, 20, 24.
# Usage: [COHORTS="original in ..."] [WORKERS=3] [CORES=16,20,24] run_full_final.sh <python> <out_dir>
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd $D/.. && pwd)
PYB=$1; O=$2
mkdir -p $O
RG="--append-highd-steps 40 --backfill-prefix --target-final-step 59"
A="--limits=-8,3,-10,10 --exact-junction --only-at-end --with-onesided --save-profiles --unified-anchors --embedded-filter --no-lp-smoothing --counterexample-leads --workers ${WORKERS:-3}"
cd /tmp
run() { # <cohort> <candidates> <variant> <rg?>
  case " ${COHORTS:-$1} " in *" $1 "*) ;; *) return ;; esac  # COHORTS="in in_tail ...": only these
  X=""; [ "$4" = rg ] && X="$RG"
  CRREPAIR_BATCH_IN3_RULE_VARIANT=$3 taskset -c ${CORES:-16,20,24} $PYB $D/run_rejoin_scan.py --candidates $2 $X $A --output-prefix $O/$1_atT > $O/$1_atT.log 2>&1
  echo "$(date +%T) $1 done" >> $O/run.log
}
run original $R/output/bridge_candidates_rg_all_exact60_backfilled_with_partial.csv full rg
run in $D/results/in_candidates.csv full
run in_tail $D/results/in_tail_violation_candidates.csv full
run paper_main $D/results/paper_in/candidates_main.csv full
run paper_hand_draft $D/results/paper_in/candidates_in3_hand_draft.csv hand_draft
run prescan $D/results/highd_prescan_screen.csv full rg
run prescan_rg1 $D/results/highd_prescan_rg1_screen.csv full rg
echo "$(date +%T) DONE" >> $O/run.log
