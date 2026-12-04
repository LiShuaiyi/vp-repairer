#!/usr/bin/env python3
"""Paired benchmark: rejoin at T with and without theory propagation.

Both repairers (fixed DPLL) are built in the same process and run alternately
(order alternates per case), ``--reps`` times each; the fastest run per variant
is kept.  ``nonmonitor_s`` is the repair time without monitor validation.  Under a fluctuating machine load both variants see nearly the same
load, so the paired difference is meaningful even when absolute times are not.
Success, iterations and the theory statistics are recorded for the soundness
check (a success lost with theory propagation means an invalid lemma).
"""

import argparse
import contextlib
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__BENCH_RESULT__="


def build(group, case, limits, theory):
    import batch_test_vp_repairer_all_rules_updated as batch
    import crrepairer.smt.monitor_wrapper as monitor_wrapper
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor
    from crrepairer.utils.repair import retrieve_ego_vehicle

    from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer
    from connectback_demo.theory_propagation import theory_repairer

    spec = batch.RULE_SPECS[group]
    config = batch.build_config(group, case, "vp", spec["vp_planner"], spec["vp_constraint_mode"])
    q = config.vehicle.qp_veh_config
    q.a_lon_min, q.a_lon_max, q.j_lon_min, q.j_lon_max = limits
    ego = retrieve_ego_vehicle(config)
    if spec.get("populate_acceleration"):
        batch.populate_acceleration(ego, config.scenario.dt)
    original = batch.patch_rtamt_bound_alignment_for_batch(config)
    try:
        monitor = STLRuleMonitor(config)
    finally:
        if original is not None:
            monitor_wrapper.get_traffic_rule_config = original
    cls = theory_repairer(RejoinVPTrajectoryRepairer) if theory else RejoinVPTrajectoryRepairer
    repairer = cls(monitor, ego, config)
    batch.disable_visualization(repairer)
    repairer.exact_junction_bounds = True
    repairer.nominal_branch_guidance = False
    config.repair.bridge_mode = True
    repairer.set_rejoin(len(ego.prediction.trajectory.state_list), 0)
    return repairer


def run_once(repairer):
    start = time.perf_counter()
    trajectory = repairer.repair(check_flag=True)
    repair_s = time.perf_counter() - start
    ok, monitor_s = False, 0.0
    if trajectory is not None:
        start = time.perf_counter()
        tv, _ = repairer.calc_tv_updated(list(trajectory.state_list), repairer.tc)
        monitor_s = time.perf_counter() - start
        ok = bool(math.isinf(tv) and tv > 0)
    breakdown = dict(getattr(repairer, "runtime_breakdown", {}) or {})
    # Repair time without monitor validation: wall time of ``repair`` minus its
    # compliance checks, so theory propagation (outside the breakdown) counts.
    return {"ok": ok, "repair_s": repair_s, "monitor_s": monitor_s,
            "nonmonitor_s": repair_s - float(breakdown.get("compliance_check", 0.0)),
            "core_s": float(getattr(repairer, "core_runtime", 0.0) or 0.0),
            "iterations": int(getattr(repairer, "nr_iter", 0) or 0),
            "stats": dict(getattr(repairer, "theory_stats", None) or {})}


def run_case(payload):
    group, case, reps = payload["group"], payload["case"], payload["reps"]
    row = {"cohort": payload["cohort"], "group": group, "scenario_id": case["scenario_id"],
           "ego_id": case["ego_id"], "error": ""}
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        repairers = {"base": build(group, case, payload["limits"], False),
                     "theory": build(group, case, payload["limits"], True)}
        order = ["base", "theory"] if zlib.crc32(case["scenario_id"].encode()) % 2 else ["theory", "base"]
        runs = {name: [] for name in repairers}
        for _ in range(reps):
            for name in order:
                runs[name].append(run_once(repairers[name]))
            order.reverse()
    for name, results in runs.items():
        row.update({f"{name}_ok": results[0]["ok"], f"{name}_ok_all": all(r["ok"] == results[0]["ok"] for r in results),
                    f"{name}_repair_s": min(r["repair_s"] for r in results),
                    f"{name}_nonmonitor_s": min(r["nonmonitor_s"] for r in results),
                    f"{name}_core_s": min(r["core_s"] for r in results),
                    f"{name}_monitor_s": min(r["monitor_s"] for r in results),
                    f"{name}_iterations": results[0]["iterations"]})
    row.update(runs["theory"][0]["stats"])
    return row


def run_isolated(payload, timeout, work_root):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    base = {"cohort": payload["cohort"], "group": payload["group"],
            "scenario_id": payload["case"]["scenario_id"], "ego_id": payload["case"]["ego_id"]}
    with tempfile.TemporaryDirectory(prefix="bench_", dir=work_root) as work:
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"))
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
    parser.add_argument("--cohort", action="append", default=[],
                        help="name=candidates.csv, repeatable")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "bench_work")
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
    # The highD extension only applies to RG groups (see build_config).
    os.environ[batch.VP_HIGHD_APPEND_STEPS_ENV] = "40"
    os.environ[batch.VP_HIGHD_ALLOW_PARTIAL_ENV] = "1"
    os.environ[batch.VP_HIGHD_BACKFILL_PREFIX_ENV] = "1"
    os.environ[batch.VP_HIGHD_TARGET_FINAL_STEP_ENV] = "59"
    payloads, seen = [], set()
    for item in args.cohort:
        name, path = item.split("=", 1)
        with open(path, newline="") as handle:
            for r in csv.DictReader(handle):
                key = (r["group"], r["scenario_id"], r["ego_id"])
                if r["candidate"].strip().lower() != "true" or key in seen:
                    continue
                seen.add(key)
                payloads.append({"cohort": name, "group": r["group"], "reps": args.reps,
                                 "limits": [-8.0, 3.0, -10.0, 10.0],
                                 "case": {"scenario_id": r["scenario_id"], "scenario_path": r.get("scenario_path", ""),
                                          "ego_id": int(r["ego_id"]), "rule": r["rule"]}})
    if args.limit:
        payloads = payloads[: args.limit]
    args.work_root.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_isolated, p, args.timeout, args.work_root) for p in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            rows.append(r)
            print(f"[{i}/{len(payloads)}] {r.get('cohort')} {r.get('scenario_id')} base={r.get('base_ok')} "
                  f"theory={r.get('theory_ok')} err={str(r.get('error', ''))[:100]}", flush=True)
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
