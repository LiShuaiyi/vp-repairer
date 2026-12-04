#!/usr/bin/env python3
"""Repair outcomes with and without ``tv_patch`` on the cases whose tv changes.

Per case (same process, fixed DPLL, comfort limits): one-sided repair and
rejoin at T, each without and with the patch.  Every success is validated by
the monitor on the complete trajectory, so the patch cannot create false
successes; this run checks that it does not lose any.

Input: ``results/tv_patch/tv_compare.jsonl`` (``verify_tv_patch.py``).
"""

import argparse
import contextlib
import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__TVR_RESULT__="


def run_case(payload):
    from connectback_demo import tv_patch
    from connectback_demo.bench_theory import build, run_once

    case = payload["case"]
    row = {"cohort": payload["cohort"], "group": payload["group"], "scenario_id": case["scenario_id"],
           "ego_id": case["ego_id"], "error": ""}
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        for tag in ("old", "new"):
            if tag == "new":
                tv_patch.install()
            try:
                for mode in ("onesided", "rejoin_at_T"):
                    repairer = build(payload["group"], case, payload["limits"], False)
                    if mode == "onesided":
                        repairer.config.repair.bridge_mode = False
                        repairer.clear_rejoin()
                    row[f"{tag}_tv"] = repairer.rule_monitor.tv_time_step
                    row[f"{tag}_other"] = repairer.rule_monitor.other_id
                    r = run_once(repairer)
                    row[f"{tag}_{mode}_ok"] = r["ok"]
                    row[f"{tag}_{mode}_iterations"] = r["iterations"]
                    row[f"{tag}_{mode}_nonmonitor_s"] = r["nonmonitor_s"]
            finally:
                tv_patch.uninstall()
    return row


def run_isolated(payload, timeout, work_root):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    base = {"cohort": payload["cohort"], "group": payload["group"],
            "scenario_id": payload["case"]["scenario_id"], "ego_id": payload["case"]["ego_id"]}
    with tempfile.TemporaryDirectory(prefix="tvr_", dir=work_root) as work:
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {**base, "error": "timeout"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return {**base, "error": f"no result: {done.stderr.strip().splitlines()[-2:]}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--cohort", action="append", default=[], help="name=candidates.csv")
    parser.add_argument("--compare", type=Path, default=DEMO_DIR / "results" / "tv_patch" / "tv_compare.jsonl")
    parser.add_argument("--output", type=Path, default=DEMO_DIR / "results" / "tv_patch" / "repair_compare.csv")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "tvr_work")
    args = parser.parse_args()
    if args.case:
        print(RESULT_PREFIX + json.dumps(run_case(json.loads(args.case)), default=str), flush=True)
        return
    import batch_test_vp_repairer_all_rules_updated as batch

    os.environ[batch.VP_BRIDGE_MODE_ENV] = "1"
    os.environ[batch.VP_SAT_SOLVER_MODE_ENV] = "domain_dpll"
    os.environ[batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV] = "0"
    os.environ[batch.VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV] = "0"
    os.environ[batch.VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV] = "0"
    os.environ[batch.VP_HIGHD_APPEND_STEPS_ENV] = "40"
    os.environ[batch.VP_HIGHD_ALLOW_PARTIAL_ENV] = "1"
    os.environ[batch.VP_HIGHD_BACKFILL_PREFIX_ENV] = "1"
    os.environ[batch.VP_HIGHD_TARGET_FINAL_STEP_ENV] = "59"
    changed = set()
    for line in args.compare.open():
        r = json.loads(line)
        if r.get("error"):
            continue
        if any(v["old_tv"] != v["new_tv"] or v["old_other"] != v["new_other"] for v in r["rules"].values()):
            changed.add((r["cohort"], r["group"], r["scenario_id"], int(r["ego_id"])))
    payloads = []
    for item in args.cohort:
        name, path = item.split("=", 1)
        for r in csv.DictReader(open(path, newline="")):
            key = (name, r["group"], r["scenario_id"], int(r["ego_id"]))
            if r["candidate"].strip().lower() == "true" and key in changed:
                changed.discard(key)
                payloads.append({"cohort": name, "group": r["group"], "limits": [-8.0, 3.0, -10.0, 10.0],
                                 "case": {"scenario_id": r["scenario_id"], "scenario_path": r.get("scenario_path", ""),
                                          "ego_id": int(r["ego_id"]), "rule": r["rule"]}})
    print(f"{len(payloads)} changed cases", flush=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_isolated, p, 2400, args.work_root) for p in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            if i % 25 == 0 or rows[-1].get("error"):
                print(f"[{i}/{len(payloads)}] {rows[-1].get('scenario_id')} err={rows[-1].get('error', '')}", flush=True)
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
