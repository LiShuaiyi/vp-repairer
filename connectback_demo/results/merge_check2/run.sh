#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /tmp
for c in original prescan; do
  [ -f /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/merge_check2/cands_$c.csv ] || continue
  CRREPAIR_BATCH_IN3_RULE_VARIANT=full taskset -c 16 /data_linux/conda-envs/repairverse310_gpu/bin/python /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/run_rejoin_scan.py --candidates /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/merge_check2/cands_$c.csv --append-highd-steps 40 --backfill-prefix --target-final-step 59 --limits=-8,3,-10,10 --exact-junction --only-at-end --unified-anchors --workers 1 --no-lp-smoothing --counterexample-leads --embedded-filter --output-prefix /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/merge_check2/$c > /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/merge_check2/$c.log 2>&1
  echo "$(date +%T) $c done" >> /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/merge_check2/run.log
done
