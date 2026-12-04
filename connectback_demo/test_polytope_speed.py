#!/usr/bin/env python3
"""Speed-up candidates for the level-3 polytope on RG (offline experiment, 9.20).

Input: ``results/polytope_calls.pkl`` (``capture_polytope_calls.py``).

1. Drop coupled rows ``s + c v <= u`` that hold on the whole box of their
   step (the polytope is clipped by that box anyway, so the feasible set and
   the verdict do not change).  C++ time before / after.
2. Window: start ``w`` steps before T from the box corners (an outer bound
   of the reachable states, so still sound) and propagate exactly only the
   last ``w`` steps (Python implementation, verdicts only).

Run: cd connectback_demo && python test_polytope_speed.py
"""

import pickle
import time
from pathlib import Path

import pandas as pd

from polygon_propagation import polytope_feasible
from polytope_cpp import polytope_feasible_cpp

HERE = Path(__file__).resolve().parent


def reduce_coupled(c):
    out, dropped, total = {}, 0, 0
    for k, rows in c["coupled"].items():
        sL, sU = c["s_b"][k]
        vL, vU = c["v_b"][k]
        keep = []
        for coef, ub in rows:
            total += 1
            if coef > 0 and sU + coef * vU <= ub:  # max of s + c v over the box (c > 0)
                dropped += 1
                continue
            keep.append((coef, ub))
        if keep:
            out[k] = keep
    return out, dropped, total


def cpp_time(c, coupled, reps=5):
    best, res = 1e9, None
    for _ in range(reps):
        t = time.perf_counter()
        res = polytope_feasible_cpp(c["initial"], c["terminal"], c["n"], c["dt"], c["jmin"], c["jmax"],
                                    c["a_b"], c["s_b"], c["v_b"], coupled)
        best = min(best, time.perf_counter() - t)
    return res[0], 1000 * best


def main():
    data = pickle.load((HERE / "results" / "polytope_calls.pkl").open("rb"))
    rows = []
    for c in data["calls"]:
        g, sid, ego, cls = c["case"]
        red, dropped, total = reduce_coupled(c)
        ok0, t0 = cpp_time(c, c["coupled"])
        ok1, t1 = cpp_time(c, red)
        r = {"group": g, "cls": cls, "n": c["n"], "ok": c["ok"], "rows": total, "dropped": dropped,
             "cpp_ms": t0, "cpp_reduced_ms": t1, "same_reduced": ok1 == ok0 == c["ok"]}
        for w in (10, 20, 30):
            ok_w, _, _ = polytope_feasible((*c["initial"],), c["terminal"], c["n"], c["dt"], c["jmin"], c["jmax"],
                                           c["a_b"], c["s_b"], c["v_b"], c["coupled"], window=w)
            r[f"win{w}_ok"] = bool(ok_w)
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "results" / "polytope_speed.csv", index=False)
    pd.set_option("display.width", 200)
    print("verdict unchanged after dropping redundant rows:", int(d.same_reduced.sum()), "of", len(d))
    print(d.groupby(["cls", "group"]).agg(calls=("ok", "size"), infeasible=("ok", lambda x: int((~x).sum())),
                                          rows=("rows", "mean"), dropped=("dropped", "mean"),
                                          cpp_ms=("cpp_ms", "mean"), reduced_ms=("cpp_reduced_ms", "mean")).round(2))
    for w in (10, 20, 30):
        lost = int((~d.ok & d[f"win{w}_ok"]).sum())
        print(f"window {w}: infeasible verdicts kept {int((~d.ok).sum()) - lost} of {int((~d.ok).sum())}")


if __name__ == "__main__":
    main()
