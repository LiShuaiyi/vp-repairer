#!/usr/bin/env python3
"""C++ polytope vs. Python polytope vs. exact LP on random instances.

Counts: unsound (C++ empty while the LP is feasible), inexact (C++ feasible
while the LP is infeasible, excluding "unknown"), unknown (C++ topology
fallback), disagreement with the Python version, and timings.

Run: python -m connectback_demo.test_polytope_cpp [--trials N]
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from connectback_demo.polygon_propagation import limit_memory, polytope_feasible  # noqa: E402
from connectback_demo.polytope_cpp import polytope_feasible_cpp  # noqa: E402
from connectback_demo.rejoin_filter import propagate_intervals  # noqa: E402
from connectback_demo.test_polytope_propagation import (  # noqa: E402
    AMAX, AMIN, DT, JMAX, JMIN, VMAX, lp_status, random_instance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    limit_memory(24.0)
    rng = random.Random(args.seed)
    stats = dict(cases=0, lp_infeasible=0, unsound=0, inexact=0, unknown=0, python_disagree=0)
    t_py = t_cpp = 0.0
    for _ in range(args.trials):
        n = rng.choice([8, 12, 20, 30, 59])
        initial, s_b, v_b, coupled, terminal = random_instance(rng, n)
        ok, L, U, _ = propagate_intervals(initial, terminal, n, DT, AMIN, AMAX, JMIN, JMAX, VMAX,
                                          s_b, v_b, {}, coupled, skip_jerk_steps=(2,),
                                          max_sweeps=2000, tol=0.0)
        if not ok:
            continue
        stats["cases"] += 1
        lp = lp_status(initial, n, s_b, v_b, coupled, terminal)
        stats["lp_infeasible"] += lp == 2
        bounds = [{k: (float(L[k][i]), float(U[k][i])) for k in range(1, n + 1)} for i in (2, 0, 1)]
        t = time.perf_counter()
        py, _, _ = polytope_feasible(initial, terminal, n, DT, JMIN, JMAX, *bounds, coupled)
        t_py += time.perf_counter() - t
        t = time.perf_counter()
        cpp, _, verts = polytope_feasible_cpp(initial, terminal, n, DT, JMIN, JMAX, *bounds, coupled)
        t_cpp += time.perf_counter() - t
        unknown = verts < 0
        stats["unknown"] += unknown
        stats["unsound"] += (not cpp) and lp == 0
        stats["inexact"] += cpp and lp == 2 and not unknown
        stats["python_disagree"] += (py != cpp) and not unknown
    print(stats)
    if stats["cases"]:
        print(f"mean time per call: python {1000 * t_py / stats['cases']:.1f} ms, "
              f"c++ {1000 * t_cpp / stats['cases']:.2f} ms")
    sys.exit(1 if stats["unsound"] else 0)


if __name__ == "__main__":
    main()
