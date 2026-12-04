#!/usr/bin/env python3
"""Check whether a rejoin-at-T repair can return to the recording before T.

For each successful repair and tolerance, ``c`` is the first step from which
position and velocity stay within the tolerance.  Two trajectories are checked:

* ``snap``: the repair up to ``c``, the recorded states from ``c`` on, unchanged
  otherwise.  It can jump at ``c``, so the junction dynamics are reported.
* ``pinned``: a new rejoin repair with the state at ``c`` pinned to the recording
  (``set_rejoin(c, 0)``), which is dynamically consistent by construction.

Both go through the same strict monitor check as the rejoin-at-T repair.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__SNAP_RESULT__="
TOLERANCES = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
PINNED_TOLERANCES = (0.2, 0.5, 1.0, 2.0)


def settle_step(states, nominal):
    """First step index per tolerance from which deviations stay within it."""
    position = np.array([np.linalg.norm(np.asarray(s.position) - np.asarray(n.position))
                         for s, n in zip(states, nominal)])
    velocity = np.array([abs(float(s.velocity) - float(n.velocity)) for s, n in zip(states, nominal)])
    steps = {}
    for tol in TOLERANCES:
        above = np.flatnonzero((position > tol) | (velocity > tol))
        steps[tol] = int(above[-1]) + 1 if len(above) else 0
    return steps, position, velocity


def is_compliant(repairer, states):
    updated_tv, _ = repairer.calc_tv_updated(states, repairer.tc)
    return bool(math.isinf(updated_tv) and updated_tv > 0), float(updated_tv)


def snap_states(repairer, states, nominal, c, dt):
    snapped = [repairer._copy_state(state) for state in states[:c]]
    snapped += [repairer._copy_state(state) for state in nominal[c:]]
    for k in range(c, len(snapped)):
        snapped[k].time_step = int(states[k].time_step)
    # The last repaired state's acceleration attribute is a forward difference.
    if hasattr(snapped[c - 1], "acceleration"):
        snapped[c - 1].acceleration = (float(snapped[c].velocity) - float(snapped[c - 1].velocity)) / dt
    return snapped


def junction_dynamics(snapped, c, dt, limits):
    amin, amax, jmin, jmax = limits
    velocities = np.array([float(state.velocity) for state in snapped])
    accelerations = np.diff(velocities) / dt
    window = range(max(0, c - 1), min(len(accelerations), c + 1))
    acceleration = [float(accelerations[k]) for k in window]
    jerks = [float((accelerations[k + 1] - accelerations[k]) / dt)
             for k in range(max(0, c - 2), min(len(accelerations) - 1, c + 1))]
    ok = all(amin - 1e-6 <= a <= amax + 1e-6 for a in acceleration) and all(
        jmin - 1e-6 <= j <= jmax + 1e-6 for j in jerks)
    peak_a = max((abs(a) for a in acceleration), default=0.0)
    peak_j = max((abs(j) for j in jerks), default=0.0)
    return ok, peak_a, peak_j


def run_case(payload):
    import batch_test_vp_repairer_all_rules_updated as batch
    import crrepairer.smt.monitor_wrapper as monitor_wrapper
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor
    from crrepairer.utils.repair import retrieve_ego_vehicle

    from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer

    group, case = payload["group"], payload["case"]
    if not payload.get("original_tv"):
        from connectback_demo.tv_patch import install as install_tv_patch

        install_tv_patch()  # element-wise tv for RG rules (tv_patch.py), as in run_rejoin_scan.py
    base = {"group": group, "scenario_id": case["scenario_id"], "ego_id": case["ego_id"]}
    limits = payload["limits"]
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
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
        repairer = RejoinVPTrajectoryRepairer(monitor, ego, config)
        batch.disable_visualization(repairer)
        repairer.exact_junction_bounds = True
        repairer.nominal_branch_guidance = False
        config.repair.bridge_mode = True
        dt = float(config.scenario.dt)
        nominal = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
        horizon = len(nominal) - 1
        repairer.set_rejoin(horizon, 0)
        trajectory = repairer.repair(check_flag=True)
        if trajectory is None:
            return [{**base, "error": "at-T repair failed"}]
        states = list(trajectory.state_list)
        at_t_ok, _ = is_compliant(repairer, states)
        steps, position, velocity = settle_step(states, nominal)
        at_t_sum = float(position.sum())

        snap_cache, pinned_cache = {}, {}
        rows = []
        for tol in TOLERANCES:
            c = steps[tol]
            row = {**base, "error": "", "horizon": horizon, "tolerance": tol, "c": c, "at_t_ok": at_t_ok,
                   "at_t_sum_dev": at_t_sum}
            if c < 2:
                # The repair stays within tolerance everywhere: replacing all of
                # it gives the original, violating trajectory.
                row.update(snap_ok=False, snap_tv="nominal", dyn_ok=False, pinned_ok="")
                rows.append(row)
                continue
            if c not in snap_cache:
                snapped = snap_states(repairer, states, nominal, c, dt)
                ok, tv = is_compliant(repairer, snapped)
                dyn_ok, peak_a, peak_j = junction_dynamics(snapped, c, dt, limits)
                snap_cache[c] = {"snap_ok": ok, "snap_tv": tv, "dyn_ok": dyn_ok, "junction_a": peak_a,
                                 "junction_j": peak_j, "jump_position": float(position[c - 1]),
                                 "jump_velocity": float(velocity[c - 1])}
            row.update(snap_cache[c])
            if tol in PINNED_TOLERANCES and c < horizon:
                if c not in pinned_cache:
                    repairer.set_rejoin(c, 0)
                    pinned = repairer.repair(check_flag=True)
                    result = {"pinned_ok": False}
                    if pinned is not None:
                        ok, _ = is_compliant(repairer, list(pinned.state_list))
                        _, pos, _ = settle_step(list(pinned.state_list), nominal)
                        velocities = np.array([float(s.velocity) for s in pinned.state_list])
                        result = {"pinned_ok": ok, "pinned_sum_dev": float(pos.sum()),
                                  "pinned_peak_a": float(np.max(np.abs(np.diff(velocities) / dt)))}
                    pinned_cache[c] = result
                row.update(pinned_cache[c])
            rows.append(row)
    return rows


def run_isolated(payload, timeout, work_root):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    base = {"group": payload["group"], "scenario_id": payload["case"]["scenario_id"],
            "ego_id": payload["case"]["ego_id"]}
    with tempfile.TemporaryDirectory(prefix="snap_", dir=work_root) as work:
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"))
        try:
            done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return [{**base, "error": "timeout"}]
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return [{**base, "error": f"no result: {done.stderr.strip().splitlines()[-2:]}"}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--candidates", type=Path, nargs="*")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--original-tv", action="store_true",
                        help="use the monitor's original tv computation (default: tv_patch.py for RG rules)")
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "snap_work")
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
    args.work_root.mkdir(parents=True, exist_ok=True)
    payloads = []
    for path in args.candidates:
        with path.open(newline="") as handle:
            for r in csv.DictReader(handle):
                payloads.append({"group": r["group"], "limits": [-8.0, 3.0, -10.0, 10.0],
                                 "original_tv": bool(args.original_tv),
                                 "case": {"scenario_id": r["scenario_id"], "scenario_path": r.get("scenario_path", ""),
                                          "ego_id": int(r["ego_id"]), "rule": r["rule"]}})
    if args.limit:
        payloads = payloads[: args.limit]
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_isolated, p, args.timeout, args.work_root) for p in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            rows += result
            print(f"[{i}/{len(payloads)}] {result[0].get('group')} {result[0].get('scenario_id')} "
                  f"err={str(result[0].get('error', ''))[:100]}", flush=True)
    fields = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
