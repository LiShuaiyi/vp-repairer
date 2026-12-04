"""Exact convex (SOCP) fallback for preservation constraints.

The reduced safe-distance constraint  s_k - s_hat_k + d_safe(v_k) <= dist_nom  is convex
(d_safe is a convex quadratic in v_k), so 'target candidate + linear preservation
rows + exact safe-distance pairs' is a convex program (SOCP).  The LP uses a
sound chord linearisation of the same constraint; when that LP is infeasible we
solve the exact program instead, which removes the linearisation conservatism.
The VP LP rows (trapezoidal dynamics, acceleration, jerk, time-varying s/v
bounds, one-sided direction bounds) are replicated here.
"""
import cvxpy as cp
import numpy as np


def solve_exact(kw, linear_rows=(), pairs=(), margin_s=0.05):
    """Return {"s", "v"} or None if infeasible.

    ``linear_rows``: ({col: coef}, rhs) on x = [s_0..s_{T-1}, v_0..v_{T-1}] with <=.
    ``pairs``: (k, dist_nom, v_lead, a_min_lead, a_min_ego, t_react).
    """
    T = len(kw["s_hat"])
    dt = float(kw["dt"])
    mode = kw.get("repair_mode", "deceleration")
    s_hat = np.asarray(kw["s_hat"], float)
    v_hat = np.asarray(kw["v_hat"], float)
    smin, smax = np.asarray(kw["smin"], float), np.asarray(kw["smax"], float)
    vmin, vmax = np.asarray(kw["vmin"], float), np.asarray(kw["vmax"], float)
    amin, amax = float(kw["amin"]), float(kw["amax"])
    jmin, jmax = float(kw["jmin"]), float(kw["jmax"])
    s0, v0 = float(kw["initial_s"]), float(kw["initial_v"])
    a0 = kw.get("initial_a")

    s, v = cp.Variable(T), cp.Variable(T)
    x = cp.hstack([s, v])
    cons = [s[0] == s0 + 0.5 * (v0 + v[0]) * dt, s[1:] == s[:-1] + 0.5 * (v[:-1] + v[1:]) * dt]
    acc = cp.hstack([(v[0] - v0) / dt, (v[1:] - v[:-1]) / dt])
    cons += [acc >= amin, acc <= amax]
    if a0 is not None:
        jerk = cp.hstack([(acc[0] - float(a0)) / dt, (acc[1:] - acc[:-1]) / dt])
    else:
        jerk = (acc[1:] - acc[:-1]) / dt
    cons += [jerk >= jmin, jerk <= jmax]
    for k in range(T):
        lo_s, hi_s = smin[k], smax[k]
        lo_v, hi_v = max(vmin[k], 0.0), vmax[k]
        if mode == "deceleration":
            hi_s, hi_v = min(hi_s, s_hat[k]), min(hi_v, v_hat[k])
        else:
            lo_s, lo_v = max(lo_s, s_hat[k]), max(lo_v, v_hat[k])
        if np.isfinite(lo_s):
            cons.append(s[k] >= lo_s)
        if np.isfinite(hi_s):
            cons.append(s[k] <= hi_s)
        cons.append(v[k] >= lo_v)
        if np.isfinite(hi_v):
            cons.append(v[k] <= hi_v)
    for coefs, rhs in linear_rows:
        cons.append(sum(val * x[col] for col, val in coefs.items()) <= rhs)
    for k, dist_nom, v_lead, a_min_lead, a_min_ego, t_react in pairs:
        d = cp.square(v[k]) / (2 * abs(a_min_ego)) + t_react * v[k] - v_lead ** 2 / (2 * abs(a_min_lead))
        cons.append(s[k] - s_hat[k] + d <= dist_nom - margin_s)
    prob = cp.Problem(cp.Minimize(cp.sum(cp.abs(s - s_hat))), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or s.value is None:
        return None
    return {"s": np.asarray(s.value), "v": np.maximum(np.asarray(v.value), 0.0),
            "objective_min_sum_s_hat_minus_s": float(np.sum(s_hat - s.value)), "raw_result": prob.status}
