#!/usr/bin/env python3
"""Monitor-screen a case list for bridge/rejoin candidates in parallel.

Uses ``examples/screen_bridge_repair_candidates.screen_case`` (middle
violation, compliant first/last sample, compliant suffix >= 3 steps) on the
60-step extended highD traces.  For groups whose batch spec populates signed
accelerations (R_G2), the same population is applied before the monitor is
built, so screening and repair see identical ego accelerations.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__SCREEN__="
HIGHD = {
    "CRREPAIR_VP_BRIDGE_MODE": "1",
    "CRREPAIR_VP_HIGHD_APPEND_STEPS": "40",
    "CRREPAIR_VP_HIGHD_RAW_ROOT": "/data_linux/Lab/highD-cr-scenarios/highd",
    "CRREPAIR_VP_HIGHD_ALLOW_PARTIAL": "1",
    "CRREPAIR_VP_HIGHD_BACKFILL_PREFIX": "1",
    "CRREPAIR_VP_HIGHD_TARGET_FINAL_STEP": "59",
    "CRREPAIR_VP_HIGHD_WINDOW_START_STEP": "0",
}


def screen_one(payload):
    import batch_test_vp_repairer_all_rules_updated as batch
    import screen_bridge_repair_candidates as screen
    from crrepairer.utils.repair import retrieve_ego_vehicle

    group = payload["group"]
    if batch.RULE_SPECS[group].get("populate_acceleration"):
        original_monitor = screen.STLRuleMonitor

        def monitor_with_signed_acceleration(config):
            batch.populate_acceleration(retrieve_ego_vehicle(config), config.scenario.dt)
            return original_monitor(config)

        screen.STLRuleMonitor = monitor_with_signed_acceleration
    args = SimpleNamespace(
        tolerance=0.0, min_suffix_steps=3, min_suffix_seconds=0.0,
        append_highd_steps=40, backfill_prefix=True, target_final_step=59,
        window_start_step=0, tracebacks=False,
    )
    return screen.screen_case(group, payload["case"], args)


def run_isolated(payload, timeout, work_root):
    env = dict(os.environ, **HIGHD, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    with tempfile.TemporaryDirectory(prefix="screen_", dir=work_root) as work:
        env["CRREPAIR_BATCH_CASE_OUTPUT_ROOT"] = str(Path(work) / "out")
        env["MPLCONFIGDIR"] = str(Path(work) / "mpl")
        try:
            done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"group": payload["group"], **payload["case"], "candidate": False,
                    "rejection_reason": "timeout"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return {"group": payload["group"], **payload["case"], "candidate": False,
            "rejection_reason": "no_result", "error": done.stderr.strip()[-300:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "screen_work")
    args = parser.parse_args()
    if args.case:
        print(RESULT_PREFIX + json.dumps(screen_one(json.loads(args.case)), default=str), flush=True)
        return
    with args.cases.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    args.work_root.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for row in rows:
            case = {"scenario_id": row["scenario_id"], "scenario_path": row.get("scenario_path", ""),
                    "ego_id": int(row["ego_id"]), "rule": row["rule"]}
            futures[pool.submit(run_isolated, {"group": row["group"], "case": case},
                                args.timeout, args.work_root)] = row
        for i, future in enumerate(as_completed(futures), 1):
            row, result = futures[future], future.result()
            result.update({f"prescan_{k}": v for k, v in row.items()
                           if k in ("recording", "track_id", "vehicle_class", "episode_frames", "expected_steps", "window")})
            results.append(result)
            print(f"[{i}/{len(rows)}] {row['group']} {row['scenario_id']} ego={row['ego_id']} "
                  f"candidate={result.get('candidate')} {result.get('rejection_reason', '')} "
                  f"viol={result.get('violation_intervals', '')} expected={row.get('expected_steps')}", flush=True)
    fields = []
    for r in results:
        fields += [k for k in r if k not in fields]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    n = sum(str(r.get("candidate")).lower() == "true" for r in results)
    print(f"{n} candidates of {len(results)} -> {args.output}")


if __name__ == "__main__":
    main()
