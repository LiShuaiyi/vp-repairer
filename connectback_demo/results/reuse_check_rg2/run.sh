#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CB_REUSE_DEBUG=/data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/reuse_check_rg2/diff.txt
D=/data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo; L=$D/results/layers
cd /tmp
for set in sample extra; do for c in original prescan prescan_rg1; do
  taskset -c $1 /data_linux/conda-envs/repairverse310_gpu/bin/python $D/run_rejoin_scan.py --candidates $L/${c}_${set}_candidates.csv --append-highd-steps 40 --backfill-prefix --target-final-step 59 --limits=-8,3,-10,10 --exact-junction --only-at-end --unified-anchors --workers 1 --no-lp-smoothing --counterexample-leads --embedded-filter --validate-constraint-reuse --output-prefix /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/reuse_check_rg2/${c}_${set} > /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/reuse_check_rg2/${c}_${set}.log 2>&1
  echo "$(date +%T) $c $set done" >> /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/reuse_check_rg2/run.log
done; done
echo "$(date +%T) DONE" >> /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/reuse_check_rg2/run.log
