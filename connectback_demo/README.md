# Connect-back VP repair demo

This folder holds a self-contained demo for repairing a velocity profile and then
**rejoining the nominal trajectory**. The repair window is `[1, c]`; after the junction
the repaired trajectory is again the original trajectory, either at the same time
(time-indexed) or a few steps later (delayed / phase-plane). Nothing outside this folder
was modified. The demo subclasses the existing bridge prototype
(`crrepairer/repairer/vp/bridge_reachability.py`, `bridge_mode` in `vp_repairer.py`).

## Formulation

Indices are relative to `all_states`; index 0 is the fixed state at `tc`. For a junction
`c` and a delay `d >= 0` (with `m = c - d`):

- **prefix `[1, c]`**: the LP, SAT and PVE are the same as in bridge mode, with no
  directional (acc/dec) restriction. The target is the nominal state `x_nom(m)`.
- **junction**: `s_c = s_nom(m)`, `v_c = v_nom(m)`, and the incoming acceleration lies in
  `[a_next - jmax*dt, a_next - jmin*dt]`, where `a_next` is the first suffix
  acceleration. This interval is exactly the jerk constraint across the junction.
  Requiring equal acceleration is sufficient but not necessary.
- **suffix `(c, T]`**: `x(k) = x_nom(k - d)`, copied from the recorded states.
  - `d = 0` is time-indexed rejoin.
  - `d > 0` keeps the nominal speed-over-position profile but arrives `d*dt` seconds
    later.
- **bridge tube for PVE**: forward boxes from `x(0)`, intersected with backward boxes to
  `x_nom(m)`, on `[0, c]`; singleton nominal points on the suffix. Predicate values on
  the suffix are therefore exact.
- **suffix bounds**: rule-extracted bounds are only *sufficient* conditions, so on the
  fixed suffix they are replaced by exact monitor validation. Without this, the original
  bridge rejects correct junctions, e.g. RG3 at T (see the results).

Every reported success is validated by the unchanged monitor on the complete spliced
trajectory (`calc_tv_updated`, strict mode).

## Files

| file | purpose |
|---|---|
| `rejoin_repairer.py` | `RejoinVPTrajectoryRepairer` (subclass), junction acceleration interval, rule-free rejoin LP pre-check |
| `run_rejoin_scan.py` | per case: one-sided, fixed-end bridge, rejoin at T, earliest time-indexed rejoin, min-delay rejoin (isolated subprocesses) |
| `analyze_rejoin_results.py` | Markdown tables from `*_summary.csv` |
| `plot_rejoin_cases.py` | re-runs selected cases and plots `s - s_nom`, `v`, `a` |
| `test_rejoin_lemmas.py` | synthetic checks: junction interval vs brute-force jerk check, upward closure, delay absorbs an unrecoverable deficit (`python -m pytest connectback_demo/test_rejoin_lemmas.py`) |
| `results/` | CSVs, tables and figures |

## Reproduce

```bash
PY=/data_linux/conda-envs/repairverse310_gpu/bin/python
R=/data_linux/Lab/commonroad-repairer-vp-demo-connectback
cd /tmp && PYTHONDONTWRITEBYTECODE=1 $PY $R/connectback_demo/run_rejoin_scan.py \
  --candidates $R/output/bridge_candidates_rg_all_exact60_backfilled_with_partial.csv \
  --append-highd-steps 40 --backfill-prefix --target-final-step 59 \
  --limits=-8,3,-10,10 --workers 12 \
  --output-prefix $R/connectback_demo/results/rg_exact60_comfort
$PY $R/connectback_demo/analyze_rejoin_results.py $R/connectback_demo/results/rg_exact60_comfort_summary.csv
```

- `--limits=amin,amax,jmin,jmax` replaces the model's very broad default bounds
  (`[-15, 15]` m/s², `[-1000, 1000]` m/s³) for **every** mode. Without it, catch-up
  rejoins can use about 15 m/s². Use `--limits=-8,3,-10,10` for meaningful comparisons.
- For intersection candidates, first screen them with
  `examples/screen_bridge_repair_candidates.py --groups in3,in5,in1,in4`. Then run the
  scan on that CSV without the highD options.

## Results (2026-11-02)

Full tables are in `results/summary_tables_rg.md` and `results/summary_tables_in.md`. The
discussion is in `doc/connect_back_research_ideas.md` (Chinese).

**RG cohort (148 highD cases, 60 steps), comfort limits `a in [-8, 3]`, `|j| <= 10`:**

| method | successes |
|---|---:|
| one-sided (paper) | 145 |
| rejoin at T | 42 |
| earliest time-indexed rejoin | 90 |
| + delayed rejoin (delay 1–6 steps, mostly 1–2) | **145** |

With the default broad limits, time-indexed rejoin reaches 109. The extra RG1 rejoins
need a median peak acceleration of 10.9 m/s².

**The rejoin-at-T failures come from conservatism, not infeasibility.** A splice that
rejoins at `c` is also valid at every `c' > c` (witness transfer). RG2 nevertheless
succeeds at some `c < T` in 44/44 cases, but at `T` in only 12/44. The difference comes
from the sufficient-only rule bounds that `T`-rejoin still applies on the suffix.

**IN cohort (79 inD cases, mostly 4 s), comfort limits.**

| rule | one-sided | earliest time-indexed rejoin | + delayed rejoin |
|---|---:|---:|---:|
| all | 65 | 3 | 27 |
| IN5 | 20/21 | | 13/21 |
| IN4 | 8/9 | | 7/9 |

Four delayed successes push the nominal violation past T: the delay moves the
stop-line crossing beyond the horizon. All three IN1 successes are of this kind.
Excluding these artefacts leaves **23/79**, with IN1 at 0/40, which is structurally
impossible within 4 s. The same flag marks 3/55 RG delayed successes, so the
conservative RG total is 142/148. Validation should cover `[0, T + delay]`, using
predictions extended by the delay.

## Known limitations of the demo

- `c` and `d` are scanned upward and the scan stops at the first validated success.
  Each attempt is a complete SAT + PVE + LP + monitor loop.
- The scan reports the earliest junction **found by the method**, which is incomplete:
  it uses a sufficient decomposition and G-strengthening of F/O. That is not
  necessarily the true earliest feasible junction.
- The suffix copies recorded states. The LP position at the first suffix step comes
  from trapezoidal integration and may differ from the recorded position by
  projection noise. Only the recorded states enter validation.
- Delays are integers in steps (`dt = 0.2 s`); fractional delays would need nominal
  interpolation.
