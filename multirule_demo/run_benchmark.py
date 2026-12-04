"""Batch benchmark: every case x method in an isolated subprocess.

  /data_linux/conda-envs/repairverse310_gpu/bin/python multirule_demo/run_benchmark.py \
      --workers 24 --out multirule_demo/results/highd_g1g2.jsonl
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PY = "/data_linux/conda-envs/repairverse310_gpu/bin/python"
METHODS = ["target", "conj", "gentest", "cegar", "residual_eager", "residual"]


def load_cases():
    cases = []
    with open(HERE / "data" / "highd_stress_cases.csv") as f:
        for r in csv.DictReader(f):
            cases.append((r["scenario_id"], int(r["ego_id"]), r["target"], "stress"))
    with open(HERE / "data" / "highd_control_cases.csv") as f:
        for r in csv.DictReader(f):
            cases.append((r["scenario_id"], int(r["ego_id"]), r["target"], "control"))
    return cases


def run_one(case, method, timeout):
    scen, ego, target, cohort = case
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(REPO),
               MPLCONFIGDIR=os.environ.get("MPLCONFIGDIR", "/tmp/mpl"))
    try:
        p = subprocess.run([PY, "-m", "multirule_demo.run_case", scen, str(ego), target, method],
                           cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)
        line = next((l for l in p.stdout.splitlines() if l.startswith("__CASE__=")), None)
        res = json.loads(line[len("__CASE__="):]) if line else {
            "scenario": scen, "ego_id": ego, "target": target, "method": method,
            "status": "no_output", "stderr": p.stderr[-1500:]}
    except subprocess.TimeoutExpired:
        res = {"scenario": scen, "ego_id": ego, "target": target, "method": method, "status": "timeout"}
    res["cohort"] = cohort
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results" / "highd_g1g2.jsonl"))
    args = ap.parse_args()
    cases = load_cases()
    if args.limit:
        cases = cases[: args.limit]
    jobs = [(c, m) for c in cases for m in args.methods.split(",")]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_one, c, m, args.timeout): (c, m) for c, m in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {res['scenario']}/{res['ego_id']} {res['method']}: {res.get('status')}",
                  flush=True)


if __name__ == "__main__":
    main()
