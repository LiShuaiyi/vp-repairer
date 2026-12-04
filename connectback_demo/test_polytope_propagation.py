#!/usr/bin/env python3
"""Randomized checks of ``polygon_propagation`` against an exact LP.

* template_outer contains the original polytope;
* polytope_feasible: empty  =>  LP infeasible (soundness, with and without
  templates); without templates the two verdicts agree (exactness);
* catch_up_deadline: the reported k* is the LP deadline, i.e. the problem with
  rule constraints only on steps 1..k*-1 is feasible and with 1..k* it is not.

Run: python -m connectback_demo.test_polytope_propagation [--trials N]
"""

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from connectback_demo.analyze_propagation_gap import own_lp  # noqa: E402
from connectback_demo.polygon_propagation import (  # noqa: E402
    catch_up_deadline, polytope_feasible, template_outer)
from connectback_demo.rejoin_filter import propagate_intervals  # noqa: E402

DT, AMIN, AMAX, JMIN, JMAX, VMAX = 0.2, -8.0, 3.0, -10.0, 10.0, 60.0


def random_instance(rng, n):
    """A random trajectory, rule rows around it, and a (maybe shifted) terminal."""
    a = [rng.uniform(-1, 1)]
    for _ in range(n):
        a.append(min(AMAX, max(AMIN, a[-1] + rng.uniform(JMIN, JMAX) * DT * 0.6)))
    s, v = [0.0], [rng.uniform(15, 30)]
    for k in range(1, n + 1):
        v.append(max(0.0, v[-1] + a[k] * DT))
        s.append(s[-1] + 0.5 * DT * (v[-1] + v[-2]))
    initial = (s[0], v[0], a[0])
    s_b = {k: (-math.inf, math.inf) for k in range(1, n + 1)}
    v_b = {k: (0.0, VMAX) for k in range(1, n + 1)}
    coupled = {}
    for k in range(1, n + 1):
        if rng.random() < 0.6:
            c = rng.uniform(0.5, 2.0)
            # Tight safe-distance-like rows: sometimes cut below the nominal.
            coupled[k] = [(c, s[k] + c * v[k] + rng.uniform(-0.6, 4.0))]
    terminal = ((s[n], s[n]), (v[n], v[n]), None)
    return initial, s_b, v_b, coupled, terminal


def lp_status(initial, n, s_b, v_b, coupled, terminal, rule_steps=None):
    rows = coupled if rule_steps is None else {k: r for k, r in coupled.items() if k <= rule_steps}
    return own_lp(initial, n, DT, AMIN, AMAX, JMIN, JMAX, VMAX, s_b, v_b, {}, rows, terminal)["status"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from connectback_demo.polygon_propagation import limit_memory

    limit_memory(24.0)
    rng = random.Random(args.seed)
    stats = {"lp_infeasible": 0, "unsound": 0, "inexact": 0, "unsound_template": 0,
             "deadline_unsound": 0, "deadline_inexact": 0, "deadline_templated": 0, "deadline_template_lag": 0, "template_contains_fail": 0, "templated_runs": 0}
    for trial in range(args.trials):
        n = rng.choice([8, 12, 20, 30])
        initial, s_b, v_b, coupled, terminal = random_instance(rng, n)
        lp = lp_status(initial, n, s_b, v_b, coupled, terminal)
        stats["lp_infeasible"] += lp == 2
        ok, L, U, _ = propagate_intervals(initial, terminal, n, DT, AMIN, AMAX, JMIN, JMAX, VMAX,
                                          s_b, v_b, {}, coupled, skip_jerk_steps=(2,),
                                          max_sweeps=2000, tol=0.0)
        if ok:
            bounds = [{k: (float(L[k][i]), float(U[k][i])) for k in range(1, n + 1)} for i in (2, 0, 1)]
            exact, _, _ = polytope_feasible(initial, terminal, n, DT, JMIN, JMAX, *bounds, coupled)
            templ, _, _ = polytope_feasible(initial, terminal, n, DT, JMIN, JMAX, *bounds, coupled,
                                            max_vertices=12, template=True)
        else:
            exact = templ = False
        stats["unsound"] += (not exact) and lp == 0
        stats["unsound_template"] += (not templ) and lp == 0
        stats["inexact"] += exact and lp == 2
        lp_k = None
        if lp == 2:
            for kk in range(0, n + 1):
                if lp_status(initial, n, s_b, v_b, coupled, terminal, rule_steps=kk) == 2:
                    lp_k = kk
                    break
        for cap, key in ((10 ** 6, "deadline_inexact"), (40, "deadline_unsound_template")):
            dl = catch_up_deadline(initial, (terminal[0][0], terminal[1][0]), n, DT, AMIN, AMAX, JMIN, JMAX,
                                   VMAX, s_b, v_b, {}, coupled, max_vertices=cap)
            k = dl["deadline"]
            if k is not None and lp_status(initial, n, s_b, v_b, coupled, terminal, rule_steps=k) != 2:
                stats["deadline_unsound"] += 1  # reported deadline but rules up to k are still feasible
            if cap == 10 ** 6 and k != lp_k:
                stats["deadline_inexact"] += 1
            if cap == 40 and dl["templated"]:
                stats["deadline_templated"] += 1
                if k is not None and lp_k is not None:
                    stats["deadline_template_lag"] += k - lp_k
        # template containment on a random cloud
        pts = np.random.default_rng(trial).normal(size=(40, 3)) * [10.0, 2.0, 1.0]
        out = template_outer(pts)
        from scipy.spatial import ConvexHull

        eq = ConvexHull(out).equations
        stats["template_contains_fail"] += int(np.any(pts @ eq[:, :3].T + eq[:, 3] > 1e-6))
        stats["templated_runs"] += 1
    print(stats)
    bad = stats["unsound"] + stats["unsound_template"] + stats["deadline_unsound"] + stats["template_contains_fail"]
    sys.exit(1 if bad or stats["inexact"] or stats["deadline_inexact"] else 0)


if __name__ == "__main__":
    main()
