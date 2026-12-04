"""Bit-identity of the C++ interval propagation (``interval_cpp.py``) with the
Python version (``rejoin_filter.propagate_intervals_py``) on random instances.

Run: cd <repo> && python -m connectback_demo.test_interval_cpp --trials 2000
"""

import argparse
import math

import numpy as np

from connectback_demo.interval_cpp import propagate_intervals_cpp
from connectback_demo.rejoin_filter import propagate_intervals_py


def random_instance(rng):
    n = int(rng.integers(3, 70))
    dt = float(rng.choice([0.04, 0.1, 0.2]))
    amin, amax = -float(rng.uniform(2, 10)), float(rng.uniform(1, 5))
    jmin, jmax = -float(rng.uniform(2, 20)), float(rng.uniform(2, 20))
    vmax = float(rng.uniform(15, 50))
    v0 = float(rng.uniform(0, vmax))
    a0 = float(rng.uniform(amin, amax))
    s0 = float(rng.uniform(-10, 10))
    inf = math.inf
    s_b, v_b = {}, {}
    for k in range(1, n + 1):
        lo = -inf if rng.random() < 0.6 else s0 + float(rng.uniform(-5, 3)) * k * dt * v0 / 3
        hi = inf if rng.random() < 0.6 else s0 + float(rng.uniform(0.5, 2)) * k * dt * max(v0, 1)
        s_b[k] = (lo, hi)
        vlo = -inf if rng.random() < 0.7 else float(rng.uniform(-2, v0))
        vhi = inf if rng.random() < 0.7 else float(rng.uniform(v0 * 0.5, vmax * 1.2))
        v_b[k] = (vlo, vhi)
    a_low = {k: float(rng.uniform(amin - 1, 0)) for k in range(1, n + 1) if rng.random() < 0.2}
    coupled = {}
    for k in range(1, n + 1):
        if rng.random() < 0.3:
            coupled[k] = [(float(rng.uniform(-0.5, 3)), float(s0 + rng.uniform(0, 3) * k * dt * max(v0, 1) + 20))
                          for _ in range(int(rng.integers(1, 3)))]
    terminal = None
    if rng.random() < 0.8:
        sT = s0 + v0 * n * dt * float(rng.uniform(0.6, 1.3))
        vT = float(rng.uniform(0, vmax))
        terminal = ((sT, sT), (vT, vT), None if rng.random() < 0.8 else (amin, amax))
    skip = (2,) if rng.random() < 0.8 else ()
    return ((s0, v0, a0), terminal, n, dt, amin, amax, jmin, jmax, vmax, s_b, v_b, a_low, coupled), skip


def trajectory_instance(rng):
    """Bounds around a random dynamically feasible trajectory (mostly feasible)."""
    n = int(rng.integers(5, 70))
    dt = 0.2
    amin, amax, jmin, jmax, vmax = -8.0, 3.0, -10.0, 10.0, 45.0
    s, v, a = 0.0, float(rng.uniform(5, 30)), float(rng.uniform(-1, 1))
    traj = [(s, v, a)]
    for k in range(1, n + 1):
        j = float(rng.uniform(jmin, jmax)) * (0.0 if k == 2 else 1.0)
        a_new = min(amax, max(amin, a + j * dt)) if k != 2 else float(rng.uniform(amin, amax))
        v_new = max(0.0, v + a_new * dt)
        a_new = (v_new - v) / dt
        s = s + 0.5 * dt * (v + v_new)
        v, a = v_new, a_new
        traj.append((s, v, a))
    tight = float(rng.choice([0.0, 0.5, 2.0, 10.0]))
    s_b = {k: (traj[k][0] - tight * float(rng.random()) - 1e-9, traj[k][0] + tight * float(rng.random()) + 1e-9)
           if rng.random() < 0.5 else (-math.inf, math.inf) for k in range(1, n + 1)}
    v_b = {k: (traj[k][1] - tight * float(rng.random()) - 1e-9, traj[k][1] + tight * float(rng.random()) + 1e-9)
           if rng.random() < 0.5 else (-math.inf, math.inf) for k in range(1, n + 1)}
    coupled = {k: [(c, traj[k][0] + c * traj[k][1] + float(rng.uniform(-0.5, 3)))]
               for k in range(1, n + 1) if rng.random() < 0.3 for c in [float(rng.uniform(0.2, 2))]}
    terminal = ((traj[n][0], traj[n][0]), (traj[n][1], traj[n][1]), None)
    return ((traj[0][0], traj[0][1], traj[0][2]), terminal, n, dt, amin, amax, jmin, jmax, vmax,
            s_b, v_b, {}, coupled), (2,)


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    mismatch = feasible = 0
    for _ in range(args.trials):
        inst, skip = random_instance(rng) if rng.random() < 0.3 else trajectory_instance(rng)
        sweeps = int(rng.choice([50, 50, 5, 20000]))
        tol = 0.0 if sweeps == 20000 else 1.0e-6
        p = propagate_intervals_py(*inst, skip_jerk_steps=skip, max_sweeps=sweeps, tol=tol)
        c = propagate_intervals_cpp(*inst, skip_jerk_steps=skip, max_sweeps=sweeps, tol=tol)
        ok = p[0] == c[0] and p[3] == c[3] and same(p[1], c[1]) and same(p[2], c[2])
        mismatch += not ok
        feasible += bool(p[0])
    print(f"trials {args.trials}: feasible {feasible}, mismatches {mismatch}")
    return 1 if mismatch else 0


if __name__ == "__main__":
    raise SystemExit(main())
