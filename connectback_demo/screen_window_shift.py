#!/usr/bin/env python3
"""Recover rejected highD candidates by shifting the raw window forward.

Cases rejected by the bridge screen because the violation lasts until the
horizon end (or the compliant suffix is too short) are re-screened with the
complete 60-step raw window shifted forward by ``k`` steps (``k * 5`` raw
frames).  The start must stay before the violation (``1 <= k < f``, with ``f``
the original first violation index), so the violation can end inside the new
horizon.  The first shift accepted by the unchanged monitor screen is kept; the
originally rejected window was never a candidate, so nothing is counted twice.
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

RESULT_PREFIX = "__SHIFT_SCREEN__="
HIGHD = {
    "CRREPAIR_VP_BRIDGE_MODE": "1",
    "CRREPAIR_VP_HIGHD_APPEND_STEPS": "40",
    "CRREPAIR_VP_HIGHD_RAW_ROOT": "/data_linux/Lab/highD-cr-scenarios/highd",
    "CRREPAIR_VP_HIGHD_ALLOW_PARTIAL": "1",
    "CRREPAIR_VP_HIGHD_BACKFILL_PREFIX": "1",
    "CRREPAIR_VP_HIGHD_TARGET_FINAL_STEP": "59",
}


def screen_one(payload):
    """Screen one (case, shift) in this process; env is already set."""
    import screen_bridge_repair_candidates as screen

    args = SimpleNamespace(
        tolerance=0.0, min_suffix_steps=3, min_suffix_seconds=0.0,
        append_highd_steps=40, backfill_prefix=True, target_final_step=59,
        window_start_step=int(payload["shift"]), tracebacks=False,
    )
    return screen.screen_case(payload["group"], payload["case"], args)


def run_isolated(payload, timeout, work_root):
    env = dict(os.environ, **HIGHD,
               CRREPAIR_VP_HIGHD_WINDOW_START_STEP=str(payload["shift"]),
               PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    with tempfile.TemporaryDirectory(prefix="shift_", dir=work_root) as work:
        env["CRREPAIR_BATCH_CASE_OUTPUT_ROOT"] = str(Path(work) / "out")
        env["MPLCONFIGDIR"] = str(Path(work) / "mpl")
        try:
            done = subprocess.run(cmd, cwd=work, env=env, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return None


def shifts_for(row, offsets):
    first = int(row["first_violation_index"])
    shifts = []
    for offset in offsets:
        k = first - offset
        if 1 <= k < first and k not in shifts:
            shifts.append(k)
    return shifts


def scan_case(row, offsets, timeout, work_root):
    """Try shifts in order; return (accepted row or None, tried rows)."""
    case = {"scenario_id": row["scenario_id"], "scenario_path": row["scenario_path"],
            "ego_id": int(row["ego_id"]), "rule": row["rule"]}
    tried = []
    for k in shifts_for(row, offsets):
        result = run_isolated({"group": row["group"], "case": case, "shift": k}, timeout, work_root)
        if result is None:
            tried.append({"shift": k, "rejection_reason": "no_result"})
            continue
        tried.append({"shift": k, "rejection_reason": result.get("rejection_reason", ""),
                      "candidate": result.get("candidate")})
        if str(result.get("candidate")).lower() == "true":
            return result, tried
    return None, tried


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--screen", type=Path,
                        default=REPO_ROOT / "output/bridge_candidates_rg_all_exact60_backfilled_with_partial.csv")
    parser.add_argument("--groups", default="rg2,rg3,rg1_rg3")
    parser.add_argument("--reasons", default="terminal_state_violates,suffix_too_short")
    parser.add_argument("--offsets", default="5,10,2,15",
                        help="new first-violation index targets: k = f - offset")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--output", type=Path,
                        default=DEMO_DIR / "results" / "rg_shift_candidates.csv")
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "shift_work")
    args = parser.parse_args()
    if args.case:
        print(RESULT_PREFIX + json.dumps(screen_one(json.loads(args.case)), default=str), flush=True)
        return
    groups = set(args.groups.split(","))
    reasons = set(args.reasons.split(","))
    with args.screen.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["group"] in groups and r["candidate"].strip().lower() != "true"
                and r["rejection_reason"].split(":")[0] in reasons and r["first_violation_index"]]
    if args.limit:
        rows = rows[: args.limit]
    offsets = [int(x) for x in args.offsets.split(",")]
    args.work_root.mkdir(parents=True, exist_ok=True)
    accepted, log = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(scan_case, r, offsets, args.timeout, args.work_root): r for r in rows}
        for i, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            result, tried = future.result()
            log.append({"group": row["group"], "scenario_id": row["scenario_id"], "ego_id": row["ego_id"],
                        "original_first_violation": row["first_violation_index"],
                        "accepted_shift": result.get("highd_window_start_step") if result else "",
                        "tried": json.dumps(tried)})
            if result:
                accepted.append(result)
            print(f"[{i}/{len(rows)}] {row['group']} {row['scenario_id']} ego={row['ego_id']} "
                  f"f={row['first_violation_index']} -> "
                  f"{'shift ' + str(result.get('highd_window_start_step')) if result else 'none'} "
                  f"tried={[(t['shift'], t['rejection_reason'][:24]) for t in tried]}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((args.output, accepted), (args.output.with_name(args.output.stem + "_log.csv"), log)):
        if not data:
            continue
        fields = []
        for r in data:
            fields += [k for k in r if k not in fields]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    print(f"accepted {len(accepted)} of {len(rows)} -> {args.output}")


if __name__ == "__main__":
    main()
