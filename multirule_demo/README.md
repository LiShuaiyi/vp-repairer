# multirule_demo — repair one rule, preserve the others

Prototype of research idea A from `doc/multirule_preservation_research_proposals.md` (§4 A):
use monotonicity and the current SAT candidate to reduce the previously satisfied rules to
LP constraints. It is built on top of the unmodified VP repairer. The demo case family is
**repair R_G1 (safe distance) while preserving R_G2 (no unnecessary abrupt braking)** on
highD. In this family, single-rule VP repair breaks R_G2 in 26% of the repairs.

## Terms

The same terms as in §4 A of the proposal document:

| term | meaning |
|---|---|
| proposition instance | an atomic proposition or its negation at one time step, after unrolling the rule (§4 A 命题实例) |
| repair set | per-step interval X_k that contains every repaired trajectory; the method uses only X_k, the repair direction only decides how X_k is computed (修复区间) |
| exempt rule | a satisfied rule that no trajectory in the repair set can break, so it gets no constraints (免检规则) |
| candidate interval | per-step range of s and v allowed by the current SAT candidate, the maximum braking / acceleration simulation and the direction bound (候选区间) |
| reduced constraint | what is left of a non-exempt rule after substituting the proposition instances decided on the candidate interval (化简约束) |
| undecided step | a step where a needed proposition instance cannot be decided on the candidate interval (不确定时刻) |

Function and method names keep their historical form: `residual` / `*_residual` produce
reduced constraints, and `polarity_classification` is the exemption check.

## Files

| file | content |
|---|---|
| `common.py` | config builder, R_G2 acceleration population, full-trace rule audit (robustness, Boolean fallback) |
| `preservation.py` | exemption check for both repair directions, candidate intervals, reduced constraints of R_G1, R_G2 and R_G3, LP row mapping |
| `preserving_repairer.py` | `PreservingVPRepairer(VPTrajectoryRepairer)`: methods `gentest`, `cegar`, `residual_eager`, `residual`; wraps `linprog` of both the deceleration and the acceleration LP to append rows |
| `convex_tsolver.py` | former exact convex (SOCP, cvxpy) fallback; no longer used. The fallback is now `PreservingVPRepairer._solve_tangent_lp`, which uses tangent cuts of the safe-distance constraint and only LPs |
| `filter_stats.py` | statistics for the pre-PVE filter of step 2 (dependency, monotone signature, target candidate, lazy evaluation): labels every R_G2 / R_G3 proposition instance by the layer that decides it, counts PVE calls against PVE on every instance, times both against the repairer's `core_runtime` (without monitor validation and without the script's own time) and the repairer's own `estimate_frame`, with the values and geometry on ξ0 cached once per scenario for both, and checks every decided value against the monitor on the repaired trajectory (§6.3 of the proposal). Not used by `residual` |
| `feasibility_check.py` | stand-alone exact check of a failed candidate, with and without the direction bound (idea D probe) |
| `run_case.py` | one case × one method → `__CASE__={json}`; also the all-rules task (`run_all_rules`, see below) |
| `summarize_all.py` | Markdown tables and Lin violation sequences for the all-rules task |
| `run_benchmark.py` | all cases × methods, one subprocess each |
| `summarize.py` | Markdown tables from a results JSONL |
| `data/highd_stress_cases.csv` | 31 cases where single-rule repair causes a secondary violation (27 G1→G2, 3 G2→G1, 1 G3→G2) |
| `data/highd_control_cases.csv` | 73 R_G1 cases where single-rule repair happens to keep R_G2 |
| `data/prestudy/`, `prestudy_tools/` | secondary-violation scan over highD and inD cohorts (pre-study) |

## Methods

- `target`: the paper's repairer, target rule only.
- `conj`: the existing pipeline with `rules = [target] + Sat(ξ0)` (naive conjunction).
- `gentest`: target-only candidates, accepted only if the monitor confirms Sat(ξ0); otherwise the SAT model is blocked.
- `cegar`: `gentest` plus constraints added at violated steps. When R_G2 fails at a step, `a_t >= a_ab + 0.02` is added there; when R_G1 fails, a safe-distance chord row is added; when R_G3 fails, `v_t <= limit - 0.02` is added. The same candidate is re-solved.
- `residual_eager`: reduced constraints added before solving. At undecided steps only one disjunct is kept (a stronger, still sound constraint). Kept as an ablation.
- `residual` (proposed), following steps 1–4 of §4 A:
  1. Exemption check. R_G3 is exempt under deceleration. R_G2 is not, because it contains `¬brakes_abruptly`, `¬keeps_safe_distance_prec` and `¬rel_brakes_abruptly`.
  2. Per candidate, the proposition instances of R_G2 are decided over the candidate interval. The target candidate's own safe-distance rows are also used to decide `¬safe`.
  3. At decided steps, the reduced constraint is merged into one LP row `a_t >= a_ab + min(0, a_lead,t)`.
  4. Undecided steps (lane membership not stable on the candidate interval, or `¬safe` undecided) are left to the monitor and get a constraint only where a violation appears. The full monitor check stays as a safety net.

  R_G1 gets the same treatment in both directions (safe-distance chord rows; if that LP is infeasible, tangent cuts of the exact constraint, solved by LPs only). R_G3 is not exempt under acceleration; its reduced constraint is `v_t <= limit - 0.02` per step, where the lane limit is the minimum over the lanelets of the nominal samples covering the candidate s range (undecided if the range leaves the nominal samples).

### All-rules task (comparison with Lin et al.'s logic, §6.4 of the proposal)

Task: repair every rule violated on ξ0 (here R_G1 and R_G3) and keep every rule satisfied on ξ0. Success means that all three rules hold at the end. All methods use the VP repairer as the repair engine. Monitoring is the full-trace audit of all rules; its count and time are reported separately from `core_runtime`.

- `target_all`: one repair of the conjunction of the violated rules (= round 1 of `lin_iter`).
- `lin_iter`: Lin et al. (T-RO 2025). Monitor all rules, repair the conjunction of the currently violated rules only, then monitor all rules again. Repeat for at most 5 repairs.
- `conj_all_raw`: Lin & Althoff (2022), all rules in one conjunction, with the repository's monitor unchanged. Satisfied rules get TV = ∞ and the value −1 for all their propositions.
- `conj_all`: the same, but the propositions of satisfied rules are valued at the conjunction's TV (`SatisfiedRuleTVMonitor`), the propositions of R_G1/R_G3 get the same predicate-domain estimation as in the single-rule repair, and literals of satisfied rules that must stay true (here `~brakes_abruptly`) are turned into constraints as well (`ConjDomainVPRepairer`). The repairer otherwise constrains only literals whose current value must flip, so the conjunction would degenerate to repair-then-check. With R_G2 among the rules, `domain.py` otherwise switches to a cheap direct estimation that fixes all non-R_G2 propositions.
- `residual_all`: the proposed method. The target candidate comes from the conjunction of the violated rules, and Sat(ξ0) is preserved by reduced constraints.
- `residual_leader_all` (recommended): `residual_cached_all`, plus a leader-set treatment of steps where the preceding vehicle is not fixed on the candidate interval (the ego may fall behind another vehicle, or the lane changes within the reachable s range). Instead of leaving such a step to the monitor, one acceleration lower bound is added that makes R_G2 hold for every possible preceding vehicle and for no preceding vehicle (`_leader_set_bound`). As a result, one LP solve suffices.
- `residual_cached_all`: `residual_all` with the ξ0 geometry that the R_G2 reduced constraint reads (same-lane candidates with distances, ego lanes per step; `Xi0Geometry`) precomputed once per case, as the monitor does for ξ0. It is reported as `precompute`, not in `core_runtime`. All reduced constraints still go into one LP.
- `residual_lazy_all`: generates the R_G2 rows only at steps where the LP solution brakes abruptly and then re-solves. It is not used, because it needs more LP solves on conflicting cases.

Implementation details:

- Between rounds, the repaired trajectory is handed over without its initial time step, matching `retrieve_ego_vehicle`.
- For every method of this task, `patch_domain_dpll` makes the repository's `DomainDPLL` restore the enclosing assignment when a branch fails. The original code clears the whole assignment, so a model found after a backtrack can miss unit-propagated literals. Set `MULTIRULE_DPLL_PATCH=0` to disable the patch. The crrepairer source is not modified.
- `patch_failed_lp_timing` adds the time of failed LP solves (including a failed tangent-cut fallback) to `runtime_breakdown["lp"]`. The repairer starts the LP timer before the solve and adds the time only after it returns, so an infeasible LP was not counted. Set `MULTIRULE_LP_TIMING_PATCH=0` to disable it.
- `patch_precedes_assertion` widens crmonitor's `PredPreceding` assertion tolerance (used only in `assert same_lane >= -eps`, followed by crmonitor's own clamp to 0) from 1e-5 to 0.05. On repaired trajectories the Boolean lane test and the lateral same-lane robustness disagree by 0.0008–0.041, which crashed the repairer's monitor on 3 `lin_iter` cases. Set `MULTIRULE_PRECEDES_PATCH=0` to disable it. The crmonitor source is not modified.

## Run

```bash
cd /data_linux/Lab/commonroad-repairer-vp-demo-multirule
/data_linux/conda-envs/repairverse310_gpu/bin/python -m multirule_demo.run_case DEU_LocationALower-11_4_T-1 18 R_G1 residual
/data_linux/conda-envs/repairverse310_gpu/bin/python multirule_demo/run_benchmark.py --workers 24 --out multirule_demo/results/highd_final.jsonl
python3 multirule_demo/summarize.py multirule_demo/results/highd_final.jsonl
/data_linux/conda-envs/repairverse310_gpu/bin/python multirule_demo/run_benchmark.py --workers 24 --methods target_all,lin_iter,conj_all_raw,conj_all,residual_all --out multirule_demo/results/highd_all_rules.jsonl
python3 multirule_demo/summarize_all.py multirule_demo/results/highd_all_rules.jsonl
/data_linux/conda-envs/repairverse310_gpu/bin/python multirule_demo/run_benchmark.py --workers 4 --methods target_all,lin_iter,conj_all,residual_all,residual_lazy_all,residual_cached_all,residual_leader_all --out multirule_demo/results/highd_all_rules_timing.jsonl  # timing of all variants (appendix C)
/data_linux/conda-envs/repairverse310_gpu/bin/python multirule_demo/run_benchmark.py --workers 4 --methods target_all,lin_iter,conj_all,residual_leader_all --out multirule_demo/results/highd_all_rules_timing_main.jsonl  # timing in §6.3
/data_linux/conda-envs/repairverse310_gpu/bin/python multirule_demo/filter_stats.py --batch --workers 24 --out multirule_demo/results/filter_stats.jsonl
/data_linux/conda-envs/repairverse310_gpu/bin/python multirule_demo/filter_stats.py --batch --workers 1 --out multirule_demo/results/filter_stats_serial.jsonl  # timing: run serially
```

## Known limitations

- The exemption check uses a hand-written table (the scenario-independent corollary of theorem A1), not the PVE.
- Reduced constraints exist for R_G2 (deceleration candidates), R_G1 (both directions) and R_G3 (acceleration candidates; exempt under deceleration). R_G2 under acceleration is protected only by the final monitor check.
- `certified_no_preserving_repair` means every SAT candidate was refuted, and at least one by the tangent outer approximation of its reduced constraints (an LP relaxation of the exact safe-distance constraint, so its infeasibility proves the exact one infeasible). It holds for the one-directional repair class, the current target realisation and a 5 cm margin.
- `precedes` is evaluated on the geometry of ξ0. Stability is checked through the ego lane sets along the reachable s range and through vehicles the ego could fall behind; unstable steps are treated as undecided, never assumed.
