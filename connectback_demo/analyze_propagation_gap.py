#!/usr/bin/env python3
"""Why is a literal's LP infeasible while interval propagation finds no empty set?

For each case and literal (default: the RG1 safe-distance literal ``a``):

1. ``prop_default``: the filter's propagation (50 sweeps, tol 1e-6);
2. ``prop_converged``: the same propagation run to a fixed point;
3. ``own_lp``: an exact LP over (s, v, a) with *the filter's* constraints and
   the same equations as the propagation (dynamics, limits, extracted bounds,
   coupled rows, acceleration lower bounds, pinned terminal);
4. ``repair_lp``: the LP the repair actually solves for the model ``[literal]``
   (captured from ``optimization.linprog``) re-solved, with its status.

own_lp infeasible + propagation feasible -> pure relaxation gap of the box.
own_lp feasible + repair_lp infeasible   -> the two problems differ.
"""

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__GAP_RESULT__="


def own_lp(initial, n, dt, amin, amax, jmin, jmax, vmax, s_b, v_b, a_low, coupled, terminal,
           skip_jerk_steps=(2,), maximize_terminal_s=False, a_high=None):
    """Exact LP with the propagation's equations.  Variables s_k, v_k, a_k, k=1..n.

    With ``maximize_terminal_s`` the objective is max s_n (returned as ``value``).
    """
    from scipy.optimize import linprog

    def si(k): return 3 * (k - 1)
    def vi(k): return 3 * (k - 1) + 1
    def ai(k): return 3 * (k - 1) + 2
    nx = 3 * n
    s0, v0, a0 = initial
    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    for k in range(1, n + 1):
        # v_k = v_{k-1} + a_k dt
        row = np.zeros(nx); row[vi(k)] = 1; row[ai(k)] = -dt
        rhs = 0.0
        if k > 1: row[vi(k - 1)] = -1
        else: rhs = v0
        A_eq.append(row); b_eq.append(rhs)
        # s_k = s_{k-1} + dt/2 (v_{k-1} + v_k)
        row = np.zeros(nx); row[si(k)] = 1; row[vi(k)] = -0.5 * dt
        rhs = 0.0
        if k > 1: row[si(k - 1)] = -1; row[vi(k - 1)] = -0.5 * dt
        else: rhs = s0 + 0.5 * dt * v0
        A_eq.append(row); b_eq.append(rhs)
        if k not in skip_jerk_steps:
            # jmin dt <= a_k - a_{k-1} <= jmax dt
            row = np.zeros(nx); row[ai(k)] = 1
            rhs_hi, rhs_lo = jmax * dt, jmin * dt
            if k > 1: row[ai(k - 1)] = -1
            else: rhs_hi += a0; rhs_lo += a0
            A_ub.append(row); b_ub.append(rhs_hi)
            A_ub.append(-row); b_ub.append(-rhs_lo)
        for c, ub in coupled.get(k, ()):
            if c <= 0:
                continue
            row = np.zeros(nx); row[si(k)] = 1; row[vi(k)] = c
            A_ub.append(row); b_ub.append(ub)
    bounds = []
    for k in range(1, n + 1):
        s_lo, s_hi = s_b[k]
        v_lo, v_hi = max(0.0, v_b[k][0]), min(vmax, v_b[k][1])
        a_lo, a_hi = max(amin, a_low.get(k, -math.inf)), min(amax, (a_high or {}).get(k, math.inf))
        if k == n and terminal is not None:
            s_lo = max(s_lo, terminal[0][0]); s_hi = min(s_hi, terminal[0][1])
            v_lo = max(v_lo, terminal[1][0]); v_hi = min(v_hi, terminal[1][1])
        fin = lambda x: None if not math.isfinite(x) else float(x)
        bounds += [(fin(s_lo), fin(s_hi)), (fin(v_lo), fin(v_hi)), (fin(a_lo), fin(a_hi))]
    if any(lo is not None and hi is not None and lo > hi + 1e-9 for lo, hi in bounds):
        return {"status": "bounds_empty"}
    c = np.zeros(nx)
    if maximize_terminal_s:
        c[si(n)] = -1.0
    res = linprog(c, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    out = {"status": int(res.status), "message": str(res.message)[:120]}
    if maximize_terminal_s and res.status == 0:
        out["value"] = float(res.x[si(n)])
    return out


def run_case(payload):
    import crrepairer.repairer.vp.optimization as optimization
    import crrepairer.smt.monitor_wrapper as monitor_wrapper
    import batch_test_vp_repairer_all_rules_updated as batch
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor
    from crrepairer.utils.repair import retrieve_ego_vehicle
    from connectback_demo.rejoin_filter import RejoinFilterMixin, propagate_intervals
    from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer

    class FilterRepairer(RejoinFilterMixin, RejoinVPTrajectoryRepairer):
        pass

    group, case = payload["group"], payload["case"]
    row = {"group": group, "scenario_id": case["scenario_id"], "ego_id": case["ego_id"]}
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        spec = batch.RULE_SPECS[group]
        config = batch.build_config(group, case, "vp", spec["vp_planner"], spec["vp_constraint_mode"])
        q = config.vehicle.qp_veh_config
        q.a_lon_min, q.a_lon_max, q.j_lon_min, q.j_lon_max = payload["limits"]
        ego = retrieve_ego_vehicle(config)
        original = batch.patch_rtamt_bound_alignment_for_batch(config)
        try:
            monitor = STLRuleMonitor(config)
        finally:
            if original is not None:
                monitor_wrapper.get_traffic_rule_config = original
        rep = FilterRepairer(monitor, ego, config)
        batch.disable_visualization(rep)
        rep.exact_junction_bounds = True
        rep.nominal_branch_guidance = False
        config.repair.bridge_mode = True
        rep.set_rejoin(len(ego.prediction.trajectory.state_list), 0)
        row["filter"] = {k: v for k, v in rep.rejoin_filter().items() if k in ("filtered", "level", "pruned")}

        all_states = rep._get_states_with_initial()
        lanelet_clcs, dt = rep._get_lanelet_clcs_and_dt()
        trajectory_clcs, ref_path = rep._get_shared_trajectory_clcs(all_states)
        cl_before = rep._convert_states_to_clcs(all_states, lanelet_clcs)
        context = (all_states, lanelet_clcs, trajectory_clcs, ref_path, cl_before)
        n = len(all_states) - 1
        amin, amax, jmin, jmax = rep._get_longitudinal_planning_limits()
        vmax = float(rep.config.vehicle.qp_veh_config.v_lon_max)
        s0, v0, a0 = rep._get_velocity_planning_current_conditions(all_states, trajectory_clcs)
        s_hat = rep._build_reference_longitudinal_positions(all_states, trajectory_clcs)
        v_T = max(0.0, float(all_states[-1].velocity))
        terminal = ((s_hat[-1], s_hat[-1]), (v_T, v_T), None)
        nodes = {p.alphabet[-1]: p for p in rep.rule_monitor.proposition_nodes if p is not None}
        literal = payload["literal"]
        status, constraints = rep._literal_constraints(nodes[literal.lstrip("~")], literal, context)
        row["literal"], row["extract_status"] = literal, status
        if status != "constrained":
            return row
        est, coupled_rows, step_lower = constraints
        s_b = {t + 1: (est[0][t], est[1][t]) for t in range(n)}
        v_b = {t + 1: (est[2][t], est[3][t]) for t in range(n)}
        a_low = {int(t) + 1: float(b) for t, b in step_lower.items()}
        coupled = {}
        for t, c, ub in coupled_rows:
            coupled.setdefault(int(t) + 1, []).append((float(c), float(ub)))
        row["n"], row["coupled_rows"] = n, len(coupled_rows)
        args = ((s0, v0, a0), terminal, n, dt, amin, amax, jmin, jmax, vmax, s_b, v_b, a_low, coupled)
        ok, L, U, k = propagate_intervals(*args, skip_jerk_steps=(2,))
        row["prop_default"] = bool(ok)
        ok2, L2, U2, k2 = propagate_intervals(*args, skip_jerk_steps=(2,), max_sweeps=20000, tol=0.0)
        row["prop_converged"] = bool(ok2)
        row["prop_converged_empty_step"] = k2
        row["box_terminal_width"] = None if not ok2 else [float(U2[n][0] - L2[n][0]), float(U2[n][1] - L2[n][1])]
        row["own_lp"] = own_lp((s0, v0, a0), n, dt, amin, amax, jmin, jmax, vmax, s_b, v_b, a_low, coupled, terminal)
        # Same exact LP without jerk rows, but with the box's a-bounds (which
        # carry the jerk limits per step): what the 2-D polygon can see at best.
        a_box = {k: max(float(L2[k][2]), a_low.get(k, -math.inf)) for k in range(1, n + 1)} if ok2 else a_low
        row["own_lp_no_jerk_box_a"] = own_lp(
            (s0, v0, a0), n, dt, amin, amax, jmin, jmax, vmax, s_b, v_b, a_box, coupled, terminal,
            skip_jerk_steps=tuple(range(1, n + 1)),
            a_high={k: float(U2[k][2]) for k in range(1, n + 1)} if ok2 else None)["status"] if ok2 else None
        if ok2:
            import time
            from connectback_demo.polygon_propagation import polygon_feasible

            start = time.perf_counter()
            feasible, empty_step, widest = polygon_feasible(
                (s0, v0), terminal, n, dt,
                {k: (float(L2[k][2]), float(U2[k][2])) for k in range(1, n + 1)},
                {k: (float(L2[k][0]), float(U2[k][0])) for k in range(1, n + 1)},
                {k: (float(L2[k][1]), float(U2[k][1])) for k in range(1, n + 1)},
                coupled)
            row["polygon"] = {"feasible": feasible, "empty_step": empty_step, "max_vertices": widest,
                              "ms": 1000 * (time.perf_counter() - start)}
            from connectback_demo.polygon_propagation import polytope_feasible

            start = time.perf_counter()
            feasible, empty_step, widest = polytope_feasible(
                (s0, v0, a0), terminal, n, dt, jmin, jmax,
                {k: (float(L2[k][2]), float(U2[k][2])) for k in range(1, n + 1)},
                {k: (float(L2[k][0]), float(U2[k][0])) for k in range(1, n + 1)},
                {k: (float(L2[k][1]), float(U2[k][1])) for k in range(1, n + 1)},
                coupled)
            row["polytope"] = {"feasible": feasible, "empty_step": empty_step, "max_vertices": widest,
                               "ms": 1000 * (time.perf_counter() - start)}
            start = time.perf_counter()
            feasible, empty_step, widest = polytope_feasible(
                (s0, v0, a0), terminal, n, dt, jmin, jmax,
                {k: (float(L2[k][2]), float(U2[k][2])) for k in range(1, n + 1)},
                {k: (float(L2[k][0]), float(U2[k][0])) for k in range(1, n + 1)},
                {k: (float(L2[k][1]), float(U2[k][1])) for k in range(1, n + 1)},
                coupled, max_vertices=150, template=True)
            row["polytope_template"] = {"feasible": feasible, "empty_step": empty_step,
                                        "ms": 1000 * (time.perf_counter() - start)}
            # Catch-up deadline: rule constraints up to k vs. "can still reach the
            # pinned terminal under the model limits".
            from connectback_demo.polygon_propagation import catch_up_deadline

            start = time.perf_counter()
            dl = catch_up_deadline((s0, v0, a0), (float(s_hat[-1]), v_T), n, dt, amin, amax, jmin, jmax,
                                   vmax, s_b, v_b, a_low, coupled, max_vertices=600)
            row["deadline"] = {**dl, "ms": 1000 * (time.perf_counter() - start)}
            # Reference: the same deadline by LP (rules only on steps 1..k).
            free_s = {k: (-math.inf, math.inf) for k in range(1, n + 1)}
            lp_deadline = None
            for kk in range(1, n + 1):
                sb = {k: (s_b[k] if k <= kk else free_s[k]) for k in range(1, n + 1)}
                vb = {k: (v_b[k] if k <= kk else free_s[k]) for k in range(1, n + 1)}
                al = {k: b for k, b in a_low.items() if k <= kk}
                cp = {k: r for k, r in coupled.items() if k <= kk}
                if own_lp((s0, v0, a0), n, dt, amin, amax, jmin, jmax, vmax, sb, vb, al, cp,
                          terminal)["status"] == 2:
                    lp_deadline = kk
                    break
            row["lp_deadline"] = lp_deadline
        # Size of the gap: how far can s_T get (v_T pinned / free) exactly vs. in the box?
        row["s_T_nominal"] = float(s_hat[-1])
        for tag, term in (("v_pinned", ((-math.inf, math.inf), (v_T, v_T), None)),
                          ("v_free", ((-math.inf, math.inf), (0.0, math.inf), None))):
            lp = own_lp((s0, v0, a0), n, dt, amin, amax, jmin, jmax, vmax, s_b, v_b, a_low, coupled, term,
                        maximize_terminal_s=True)
            row[f"lp_max_s_T_{tag}"] = lp.get("value", lp["status"])
            okb, Lb, Ub, _ = propagate_intervals((s0, v0, a0), term, n, dt, amin, amax, jmin, jmax, vmax,
                                                 s_b, v_b, a_low, coupled, skip_jerk_steps=(2,),
                                                 max_sweeps=20000, tol=0.0)
            row[f"box_max_s_T_{tag}"] = float(Ub[n][0]) if okb else "empty"
        # Steps whose coupled rows bind in the box at the pinned terminal problem.
        row["coupled_steps"] = [min(coupled), max(coupled)] if coupled else None

        # The repair's own LP for the model [literal].
        captured = []
        real = optimization.linprog

        def intercept(*a, **kw):
            res = real(*a, **kw)
            captured.append({"status": int(res.status), "message": str(res.message)[:120],
                             "n_ub": 0 if kw.get("A_ub") is None else int(np.asarray(kw["A_ub"]).shape[0])})
            return res

        optimization.linprog = intercept
        rep._model = [literal]
        rep._once_time_plans, rep._once_time_choice, rep._active_sat_once_intervals = {}, {}, {}
        rep._assign_proposition([p for p in rep.rule_monitor.proposition_nodes if p is not None], [literal])
        try:
            rep._repair_with_velocity_planning()
            row["repair_lp"] = "feasible"
        except Exception as exc:  # noqa: BLE001
            row["repair_lp"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        finally:
            optimization.linprog = real
        row["repair_lp_calls"] = captured
        row["repair_coupled_rows"] = len(getattr(rep, "_vp_coupled_sv_upper_constraints", ()) or ())
    return row


def run_isolated(payload, timeout):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    with tempfile.TemporaryDirectory(prefix="gap_") as work:
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"), OMP_NUM_THREADS="1")
        done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return {"scenario_id": payload["case"]["scenario_id"], "error": done.stderr.strip().splitlines()[-3:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--literal", default="a")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEMO_DIR / "results" / "undetermined" / "propagation_gap.jsonl")
    args = parser.parse_args()
    if args.case:
        from connectback_demo.polygon_propagation import limit_memory

        limit_memory(24.0)
        print(RESULT_PREFIX + json.dumps(run_case(json.loads(args.case)), default=str), flush=True)
        return
    import csv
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
    # The 15 RG1 cases whose candidates never reached the monitor.
    rows = [json.loads(line) for line in (DEMO_DIR / "results" / "undetermined" / "diagnosis.jsonl").open()]
    wanted = {(r["cohort"], r["scenario_id"], int(r["ego_id"])) for r in rows
              if r["group"] == "rg1" and not r["candidates"]}
    cohorts = {"original": REPO_ROOT / "output" / "bridge_candidates_rg_all_exact60_backfilled_with_partial.csv",
               "prescan": DEMO_DIR / "results" / "highd_prescan_screen.csv",
               "prescan_rg1": DEMO_DIR / "results" / "highd_prescan_rg1_screen.csv"}
    payloads = []
    for name, path in cohorts.items():
        for r in csv.DictReader(open(path)):
            key = (name, r["scenario_id"], int(r["ego_id"]))
            if r["group"] == "rg1" and key in wanted:
                wanted.discard(key)
                payloads.append({"group": "rg1", "literal": args.literal, "limits": [-8.0, 3.0, -10.0, 10.0],
                                 "case": {"scenario_id": r["scenario_id"], "scenario_path": r.get("scenario_path", ""),
                                          "ego_id": int(r["ego_id"]), "rule": r["rule"]}})
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda p: run_isolated(p, 1200), payloads))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for r in results:
            out.write(json.dumps(r, default=str) + "\n")
    print(f"wrote {len(results)} rows to {args.output}")


if __name__ == "__main__":
    main()
