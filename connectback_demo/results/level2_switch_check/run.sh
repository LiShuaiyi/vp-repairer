#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /tmp
for set in sample extra; do
  for c in original prescan prescan_rg1 in in_tail paper_main paper_hand_draft; do
    f=/data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/layers/${c}_${set}_candidates.csv; [ -f $f ] || continue
    V=full; [ $c = paper_hand_draft ] && V=hand_draft
    for mode in off on; do
      X=""; [ $mode = on ] && X="--complete-level2"
      CRREPAIR_BATCH_IN3_RULE_VARIANT=$V taskset -c 16,20,24 /data_linux/conda-envs/repairverse310_gpu/bin/python /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/run_rejoin_filter.py --candidates $f --unified-anchors --workers 3 $X --output /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/level2_switch_check/${c}_${set}_${mode}.csv > /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/level2_switch_check/${c}_${set}_${mode}.log 2>&1
    done
    echo "$(date +%T) $c $set done" >> /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/level2_switch_check/run.log
  done
done
echo DONE >> /data_linux/Lab/commonroad-repairer-vp-demo-connectback/connectback_demo/results/level2_switch_check/run.log
