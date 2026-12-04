#!/usr/bin/env python3
"""Cheaper ways to reach the level-3 polytope verdicts (offline experiment, 9.20).

Input: ``results/polytope_calls.pkl`` (``capture_polytope_calls.py``): per
polytope call the interval boxes ``s_b, v_b, a_b`` (already containing the
limits and the pinned terminal), the coupled rows ``s_k + c v_k <= ub``, the
jerk limits and the polytope verdict.

1. Witness: build one trajectory cheaply and check it against every
   constraint.  If it passes, the constraints are feasible (exact), so the
   polytope could be skipped.  Construction: per step pick the jerk (at the
   skipped jerk step: the acceleration) that tracks the box midpoints, then
   correct the jerks of the last ``m`` steps with the least-norm change that
   hits the terminal position and velocity exactly.
2. Exact LP with the same constraints (scipy HiGHS, matrices built with
   numpy): time and verdict next to the polytope.

Run: cd connectback_demo && python test_polytope_alternatives.py [calls.pkl]
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
SKIP = (2,)
TOL = 1e-6


def arrays(c):
    n = c["n"]
    lo = np.array([[c["s_b"][k][0], c["v_b"][k][0], c["a_b"][k][0]] for k in range(1, n + 1)])
    hi = np.array([[c["s_b"][k][1], c["v_b"][k][1], c["a_b"][k][1]] for k in range(1, n + 1)])
    return lo, hi


def simulate(c, ctrl):
    """States k=1..n from controls (jerk, or acceleration at a skipped step)."""
    n, dt = c["n"], c["dt"]
    s, v, a = c["initial"]
    out = np.empty((n, 3))
    for k in range(1, n + 1):
        a_new = ctrl[k - 1] if k in SKIP else a + ctrl[k - 1] * dt
        v_new = v + a_new * dt
        s = s + 0.5 * dt * (v + v_new)
        v, a = v_new, a_new
        out[k - 1] = (s, v, a)
    return out


def verify(c, x, lo, hi):
    n, dt = c["n"], c["dt"]
    if np.any(x < lo - TOL) or np.any(x > hi + TOL):
        return False
    a = np.concatenate([[c["initial"][2]], x[:, 2]])
    for k in range(1, n + 1):
        if k in SKIP:
            continue
        j = (a[k] - a[k - 1]) / dt
        if j < c["jmin"] - TOL or j > c["jmax"] + TOL:
            return False
    for k, rows in c["coupled"].items():
        for coef, ub in rows:
            if coef > 0 and x[k - 1, 0] + coef * x[k - 1, 1] > ub + TOL:
                return False
    return True


def greedy_controls(c, lo, hi):
    n, dt, jmin, jmax = c["n"], c["dt"], c["jmin"], c["jmax"]
    mid = np.where(np.isfinite(lo) & np.isfinite(hi), 0.5 * (lo + hi), np.where(np.isfinite(lo), lo, hi))
    width = np.maximum(hi - lo, 1e-3)
    s, v, a = c["initial"]
    ctrl = np.zeros(n)
    for k in range(1, n + 1):
        if k in SKIP:
            u_lo, u_hi = lo[k - 1, 2], hi[k - 1, 2]
            # s, v linear in a_new: v_new = v + a dt, s_new = s + dt v + 0.5 dt^2 a
            ds, dv, s_b, v_b = 0.5 * dt * dt, dt, s + dt * v, v
        else:
            u_lo = max(jmin, (lo[k - 1, 2] - a) / dt)
            u_hi = min(jmax, (hi[k - 1, 2] - a) / dt)
            # a_new = a + j dt, v_new = v + a dt + j dt^2, s_new = s + v dt + 0.5 a dt^2 + 0.5 j dt^3
            ds, dv = 0.5 * dt ** 3, dt * dt
            s_b, v_b = s + v * dt + 0.5 * a * dt * dt, v + a * dt
        if u_lo > u_hi:
            u_lo = u_hi = 0.5 * (u_lo + u_hi)
        ws, wv = 1 / width[k - 1, 0] ** 2, 1 / width[k - 1, 1] ** 2
        num = ws * ds * (mid[k - 1, 0] - s_b) + wv * dv * (mid[k - 1, 1] - v_b)
        den = ws * ds * ds + wv * dv * dv
        u = min(max(num / den if den > 0 else 0.0, u_lo), u_hi)
        ctrl[k - 1] = u
        if k in SKIP:
            a_new = u
        else:
            a_new = a + u * dt
        v_new = v + a_new * dt
        s = s + 0.5 * dt * (v + v_new)
        v, a = v_new, a_new
    return ctrl


def witness(c):
    lo, hi = arrays(c)
    n = c["n"]
    base = greedy_controls(c, lo, hi)
    x0 = simulate(c, base)
    target = np.array([lo[-1, 0] + hi[-1, 0], lo[-1, 1] + hi[-1, 1]]) / 2
    # Terminal (s_n, v_n) is affine in the controls: columns by finite differences.
    cols = np.empty((2, n))
    for i in range(n):
        e = base.copy()
        e[i] += 1.0
        cols[:, i] = simulate(c, e)[-1, :2] - x0[-1, :2]
    for m in (3, 5, 8, 12, n):
        idx = [i for i in range(max(0, n - m), n) if (i + 1) not in SKIP]
        if len(idx) < 2:
            continue
        M = cols[:, idx]
        d = np.linalg.lstsq(M, target - x0[-1, :2], rcond=None)[0]
        ctrl = base.copy()
        ctrl[idx] += d
        x = simulate(c, ctrl)
        if verify(c, x, lo, hi):
            return True, m
    return False, None


def lp_feasible(c):
    """Exact LP: variables (s, v, a)_k, k=1..n; bounds are the boxes."""
    n, dt = c["n"], c["dt"]
    s0, v0, a0 = c["initial"]
    lo, hi = arrays(c)
    nx = 3 * n
    si, vi, ai = np.arange(n) * 3, np.arange(n) * 3 + 1, np.arange(n) * 3 + 2
    r, col, val, beq = [], [], [], np.zeros(2 * n)
    k = np.arange(n)
    # v_k - v_{k-1} - dt a_k = 0
    r += [2 * k, 2 * k]; col += [vi, ai]; val += [np.ones(n), -dt * np.ones(n)]
    r.append(2 * k[1:]); col.append(vi[:-1]); val.append(-np.ones(n - 1))
    beq[0] = v0
    # s_k - s_{k-1} - dt/2 (v_{k-1} + v_k) = 0
    r += [2 * k + 1, 2 * k + 1]; col += [si, vi]; val += [np.ones(n), -0.5 * dt * np.ones(n)]
    r += [2 * k[1:] + 1, 2 * k[1:] + 1]; col += [si[:-1], vi[:-1]]; val += [-np.ones(n - 1), -0.5 * dt * np.ones(n - 1)]
    beq[1] = s0 + 0.5 * dt * v0
    A_eq = coo_matrix((np.concatenate(val), (np.concatenate(r), np.concatenate(col))), shape=(2 * n, nx))
    rows, cols, vals, b = [], [], [], []
    m = 0
    for kk in range(1, n + 1):
        if kk in SKIP:
            continue
        for sign, rhs in ((1.0, c["jmax"] * dt), (-1.0, -c["jmin"] * dt)):
            rows.append(m); cols.append(ai[kk - 1]); vals.append(sign)
            if kk > 1:
                rows.append(m); cols.append(ai[kk - 2]); vals.append(-sign)
            else:
                rhs += sign * a0
            b.append(rhs); m += 1
    for kk, rs in c["coupled"].items():
        for coef, ub in rs:
            if coef > 0:
                rows += [m, m]; cols += [si[kk - 1], vi[kk - 1]]; vals += [1.0, coef]; b.append(ub); m += 1
    A_ub = coo_matrix((vals, (rows, cols)), shape=(m, nx)) if m else None
    bounds = np.column_stack([lo.ravel(), hi.ravel()])
    bounds = [(None if not np.isfinite(l) else l, None if not np.isfinite(h) else h) for l, h in bounds]
    res = linprog(np.zeros(nx), A_ub=A_ub, b_ub=np.array(b) if m else None, A_eq=A_eq, b_eq=beq,
                  bounds=bounds, method="highs")
    return res.status == 0, res.status


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "polytope_calls.pkl"
    data = pickle.load(src.open("rb"))
    rows = []
    for c in data["calls"]:
        t = time.perf_counter()
        w, m = witness(c)
        tw = 1000 * (time.perf_counter() - t)
        t = time.perf_counter()
        lp_ok, status = lp_feasible(c)
        tl = 1000 * (time.perf_counter() - t)
        g, sid, ego, cls = c["case"]
        rows.append({"group": g, "scenario_id": sid, "ego_id": ego, "cls": cls, "n": c["n"], "poly_ok": c["ok"],
                     "poly_ms": c["ms"], "witness": w, "witness_m": m, "witness_ms": tw,
                     "lp_ok": lp_ok, "lp_status": status, "lp_ms": tl})
    d = pd.DataFrame(rows)
    out = src.with_name(src.stem + "_alternatives.csv")
    d.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(f"{len(d)} polytope calls in {d[['scenario_id', 'ego_id']].drop_duplicates().shape[0]} cases")
    print("witness on an infeasible call (must be 0):", int((d.witness & ~d.poly_ok).sum()))
    print("LP vs polytope disagreements:", int((d.lp_ok != d.poly_ok).sum()))
    g = d.groupby(["cls", "group"]).agg(calls=("poly_ok", "size"), feasible=("poly_ok", "sum"),
                                        witness=("witness", "sum"), poly_ms=("poly_ms", "mean"),
                                        witness_ms=("witness_ms", "mean"), lp_ms=("lp_ms", "mean"))
    print(g.round(2).to_string())
    print("witness m:", d.witness_m.value_counts(dropna=False).to_dict())
    print(f"out: {out}")



def simulate_batch(c, U):
    """States (m, n, 3) for m control vectors U (m, n)."""
    n, dt = c["n"], c["dt"]
    m = U.shape[0]
    s = np.full(m, c["initial"][0]); v = np.full(m, c["initial"][1]); a = np.full(m, c["initial"][2])
    out = np.empty((m, n, 3))
    for k in range(1, n + 1):
        a_new = U[:, k - 1] if k in SKIP else a + U[:, k - 1] * dt
        v_new = v + a_new * dt
        s = s + 0.5 * dt * (v + v_new)
        v, a = v_new, a_new
        out[:, k - 1, 0], out[:, k - 1, 1], out[:, k - 1, 2] = s, v, a
    return out


def affine_map(c):
    """x = x0 + G u for every state component (computed once per case in practice)."""
    n = c["n"]
    X = simulate_batch(c, np.vstack([np.zeros(n), np.eye(n)]))
    x0 = X[0]
    G = (X[1:] - x0).transpose(1, 2, 0)  # (n steps, 3, n controls)
    return x0, G


def witness_ls(c, maps=None, mu=(1e-4, 1e-2, 1.0)):
    """Least squares over the whole horizon: track the box midpoints, small controls, exact terminal."""
    lo, hi = arrays(c)
    n = c["n"]
    x0, G = maps if maps is not None else affine_map(c)
    fin = np.isfinite(lo) & np.isfinite(hi)
    mid = np.where(fin, 0.5 * (lo + hi), x0)
    w = np.where(fin, 1.0 / np.maximum(hi - lo, 1e-2) ** 2, 0.0)
    rows, rhs = [], []
    for comp in (0, 1):
        rows.append(np.sqrt(w[:-1, comp])[:, None] * G[:-1, comp, :])
        rhs.append(np.sqrt(w[:-1, comp]) * (mid[:-1, comp] - x0[:-1, comp]))
    A = np.vstack(rows); b = np.concatenate(rhs)
    E = G[-1, :2, :]; e = np.array([mid[-1, 0] - x0[-1, 0], mid[-1, 1] - x0[-1, 1]])
    for m_ in mu:
        K = np.block([[A.T @ A + m_ * np.eye(n), E.T], [E, np.zeros((2, 2))]])
        sol = np.linalg.solve(K, np.concatenate([A.T @ b, e]))
        u = sol[:n]
        x = x0 + G @ u
        if verify(c, x, lo, hi):
            return True, m_
    return False, None


def main_ls():
    src = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results" / "polytope_calls.pkl"
    data = pickle.load(src.open("rb"))
    rows = []
    for c in data["calls"]:
        t = time.perf_counter(); maps = affine_map(c); tm = 1000 * (time.perf_counter() - t)
        t = time.perf_counter(); w, m_ = witness_ls(c, maps); tw = 1000 * (time.perf_counter() - t)
        g, sid, ego, cls = c["case"]
        rows.append({"group": g, "cls": cls, "poly_ok": c["ok"], "poly_ms": c["ms"], "witness": w, "mu": m_,
                     "map_ms": tm, "witness_ms": tw})
    d = pd.DataFrame(rows)
    print("witness on an infeasible call (must be 0):", int((d.witness & ~d.poly_ok).sum()))
    print(d.groupby(["cls", "group"]).agg(calls=("poly_ok", "size"), feasible=("poly_ok", "sum"),
                                          witness=("witness", "sum"), poly_ms=("poly_ms", "mean"),
                                          map_ms=("map_ms", "mean"), witness_ms=("witness_ms", "mean")).round(2))
    print("mu:", d.mu.value_counts(dropna=False).to_dict())



def violations(c, x, lo, hi):
    n, dt = c["n"], c["dt"]
    out = {}
    for comp, name in enumerate("sva"):
        bad = (x[:, comp] < lo[:, comp] - TOL) | (x[:, comp] > hi[:, comp] + TOL)
        if bad.any():
            out[name] = int(bad.sum())
    a = np.concatenate([[c["initial"][2]], x[:, 2]])
    j = np.diff(a) / dt
    jb = np.array([k not in SKIP for k in range(1, n + 1)]) & ((j < c["jmin"] - TOL) | (j > c["jmax"] + TOL))
    if jb.any():
        out["j"] = int(jb.sum())
    cb = 0
    for k, rows in c["coupled"].items():
        for coef, ub in rows:
            if coef > 0 and x[k - 1, 0] + coef * x[k - 1, 1] > ub + TOL:
                cb += 1
    if cb:
        out["coupled"] = cb
    return out


def witness_ls_iter(c, maps, iters=8, mu=1e-2, big=1e4, use_coupled=True):
    """Least squares, then re-solve with the violated states pulled to their bound (heavy weight)."""
    lo, hi = arrays(c)
    n = c["n"]
    x0, G = maps
    fin = np.isfinite(lo) & np.isfinite(hi)
    mid = np.where(fin, 0.5 * (lo + hi), x0)
    w = np.where(fin, 1.0 / np.maximum(hi - lo, 1e-2) ** 2, 0.0)
    tgt = mid.copy()
    Gj = np.diff(np.vstack([np.zeros((1, n)), G[:, 2, :]]), axis=0) / c["dt"]  # jerk rows (affine part below)
    j0 = np.diff(np.concatenate([[c["initial"][2]], x0[:, 2]])) / c["dt"]
    jw = np.zeros(n); jt = np.zeros(n)
    pulled, margin_c = [], 0.5
    for it in range(iters):
        rows = [np.sqrt(w[:-1, comp])[:, None] * G[:-1, comp, :] for comp in (0, 1, 2)]
        rhs = [np.sqrt(w[:-1, comp]) * (tgt[:-1, comp] - x0[:-1, comp]) for comp in (0, 1, 2)]
        rows.append(np.sqrt(jw)[:, None] * Gj); rhs.append(np.sqrt(jw) * (jt - j0))
        for (k, coef, ub) in pulled:
            r = G[k - 1, 0, :] + coef * G[k - 1, 1, :]
            r0 = x0[k - 1, 0] + coef * x0[k - 1, 1]
            rows.append(np.sqrt(big) * r[None, :]); rhs.append(np.sqrt(big) * np.array([ub - margin_c - r0]))
        A = np.vstack(rows); b = np.concatenate(rhs)
        E = G[-1, :2, :]; e = mid[-1, :2] - x0[-1, :2]
        K = np.block([[A.T @ A + mu * np.eye(n), E.T], [E, np.zeros((2, 2))]])
        u = np.linalg.solve(K, np.concatenate([A.T @ b, e]))[:n]
        x = x0 + G @ u
        if verify(c, x, lo, hi):
            return True, it, {}
        # pull violated states (with a small margin) to the box, heavily weighted
        for comp in (0, 1, 2):
            low = x[:, comp] < lo[:, comp]; high = x[:, comp] > hi[:, comp]
            span = np.where(fin[:, comp], hi[:, comp] - lo[:, comp], 0.0)
            tgt[low, comp] = lo[low, comp] + 0.1 * span[low]
            tgt[high, comp] = hi[high, comp] - 0.1 * span[high]
            w[low | high, comp] = big
        j = j0 + Gj @ u
        jbad = np.array([k not in SKIP for k in range(1, n + 1)]) & ((j < c["jmin"]) | (j > c["jmax"]))
        jt[jbad] = np.clip(j[jbad], c["jmin"] * 0.9, c["jmax"] * 0.9); jw[jbad] = big
        if use_coupled:
            seen = {(k, cf) for k, cf, _ in pulled}
            for k, rs in c["coupled"].items():
                worst = None
                for coef, ub in rs:
                    if coef > 0 and x[k - 1, 0] + coef * x[k - 1, 1] > ub and (k, coef) not in seen:
                        viol = x[k - 1, 0] + coef * x[k - 1, 1] - ub
                        if worst is None or viol > worst[0]:
                            worst = (viol, k, coef, ub)
                if worst:
                    pulled.append(worst[1:])
    return False, None, violations(c, x, lo, hi)


def main_iter():
    src = HERE / "results" / "polytope_calls.pkl"
    data = pickle.load(src.open("rb"))
    rows = []
    for c in data["calls"]:
        maps = affine_map(c)
        t = time.perf_counter(); w, it, viol = witness_ls_iter(c, maps); tw = 1000 * (time.perf_counter() - t)
        g, sid, ego, cls = c["case"]
        rows.append({"group": g, "cls": cls, "poly_ok": c["ok"], "poly_ms": c["ms"], "witness": w, "iters": it,
                     "witness_ms": tw, "viol": str(viol) if viol else ""})
    d = pd.DataFrame(rows)
    print("witness on an infeasible call (must be 0):", int((d.witness & ~d.poly_ok).sum()))
    print(d.groupby(["cls", "group"]).agg(calls=("poly_ok", "size"), feasible=("poly_ok", "sum"),
                                          witness=("witness", "sum"), poly_ms=("poly_ms", "mean"),
                                          witness_ms=("witness_ms", "mean")).round(2))
    print("iterations:", d.iters.value_counts(dropna=False).to_dict())
    print("remaining violations on feasible misses:")
    print(d[d.poly_ok & ~d.witness].viol.value_counts().head(10))



def main_combo(iters=4):
    data = pickle.load((HERE / "results" / "polytope_calls.pkl").open("rb"))
    rows = []
    for c in data["calls"]:
        t = time.perf_counter()
        maps = affine_map(c)
        w, how = witness_ls(c, maps)
        if not w:
            w, it, _ = witness_ls_iter(c, maps, iters=iters)
        tw = 1000 * (time.perf_counter() - t)
        g, sid, ego, cls = c["case"]
        rows.append({"group": g, "cls": cls, "poly_ok": c["ok"], "poly_ms": c["ms"], "witness": w, "witness_ms": tw})
    d = pd.DataFrame(rows)
    d["new_ms"] = d.witness_ms + np.where(d.witness, 0.0, d.poly_ms)
    print("witness on an infeasible call (must be 0):", int((d.witness & ~d.poly_ok).sum()))
    print(d.groupby(["cls", "group"]).agg(calls=("poly_ok", "size"), feasible=("poly_ok", "sum"),
                                          witness=("witness", "sum"), poly_ms=("poly_ms", "mean"),
                                          witness_ms=("witness_ms", "mean"), new_ms=("new_ms", "mean")).round(2))
    print(d.groupby("cls")[["poly_ms", "new_ms"]].mean().round(2))


if __name__ == "__main__":
    {"ls": main_ls, "iter": main_iter, "combo": main_combo}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
