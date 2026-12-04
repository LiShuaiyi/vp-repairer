# Fixed-endpoint VP bridge repair

This experimental mode keeps the complete horizon endpoints fixed
(`k_L = 0`, `k_R = T`) and changes only intermediate states.

## Dynamics and reachable-set approximation

The longitudinal state is augmented to retain the previous acceleration:

`z_k = [s_k, v_k, a_{k-1}]`, with control `u_k = a_k`.

Forward boxes start from the recorded first state. Backward boxes use the
recorded terminal position, velocity, and incoming acceleration and repeatedly
apply a one-step predecessor. The predicate-value estimator and LP both use
the per-frame intersection of these boxes. This is a sound interval outer
approximation; correlations between `s`, `v`, and `a` are intentionally not
represented in the first prototype.

Bridge LP bounds are not one-sided relative to the recorded trajectory, so a
solution may decelerate and later accelerate. Position, velocity, acceleration,
and jerk limits remain active. The terminal longitudinal position, velocity,
and incoming acceleration are equalities, and trajectory reconstruction copies
the complete recorded first and last CommonRoad states.

For the endpoint ablation, `--free-terminal-acceleration` changes the backward
target to `{(s_T, v_T, a) | a_min <= a <= a_max}` and removes the terminal
incoming-acceleration equality from the LP. Trajectory reconstruction still
copies the recorded terminal Cartesian position, velocity, and orientation,
but stores the optimized incoming acceleration rather than the recorded one.

The prototype is longitudinal-only. Curvature-dependent velocity limits are
disabled in bridge mode so reachability estimation and LP feasibility use the
same system.

## Formula-aware temporal constraint selection

VP does not constrain only the samples whose nominal rule robustness is
negative, and it does not blindly constrain every sample in the temporal
support either.  After SAT selects a Boolean assignment, the temporal
operators first determine the complete set of source anchors at which a
selected literal could be needed.  DomainDPLL then evaluates the complete rule
at every such anchor using the reachable predicate-value estimates of the
other predicates.

For a selected target proposition, the implementation proves both cofactors
of the complete Boolean rule (target fixed to false and to true).  If both are
certified true, the rule is already satisfied independently of that target and
no constraint is emitted at that anchor.  If either proof is false or unknown,
the anchor is retained conservatively.  Temporal leaf offsets subsequently
map the retained source anchors to trajectory frames.

The first bridge prototype accidentally intersected this formula-aware active
anchor set with the samples whose *nominal* rule robustness was negative.  That
extra filter was unsound: a state change can invalidate an originally
compliant anchor.  It has been removed.  Bridge mode retains the original
predicate-estimate/cofactor pruning, but does not apply the one-sided causal
closure used by pure acceleration or pure deceleration repair, because a
bridge trajectory may decelerate and later accelerate.

## Scenario screening

The screen accepts a trace only if it:

- contains at least one violation;
- is compliant at the first and last sample; and
- has a continuously compliant suffix of the requested length.

Example:

```bash
python3 examples/screen_bridge_repair_candidates.py \
  --groups in3,in5,rg2 \
  --min-suffix-steps 3 \
  --output output/bridge_repair_candidates.csv
```

Run the screened candidates with isolated per-case timeouts:

```bash
python3 examples/run_vp_bridge_candidates.py \
  --candidates output/bridge_repair_candidates.csv \
  --output output/vp_bridge_results.csv
```

Use only fixed terminal position and velocity with:

```bash
python3 examples/run_vp_bridge_candidates.py \
  --free-terminal-acceleration \
  --candidates output/bridge_repair_candidates.csv \
  --output output/vp_bridge_results_free_terminal_a.csv
```

The environment switch `CRREPAIR_VP_BRIDGE_MODE=1` also enables bridge mode in
the unified paper batch runner.

## Initial cross-rule smoke result

The first smoke cohort takes up to five screened candidates per group (four
were available for RG3 and two for the joint RG1+RG3 screen):

| rule group | screened candidates tested | successful bridge repairs |
|---|---:|---:|
| IN1 | 5 | 0 |
| IN3 | 5 | 1 |
| IN4 | 5 | 0 |
| IN5 | 5 | 0 |
| RG1 | 5 | 0 |
| RG2 | 5 | 2 |
| RG3 | 4 | 4 |
| RG1+RG3 | 2 | 0 |

These are implementation smoke results, not rule-level success-rate
estimates. In particular, each row is only the first small screened subset of
its cohort.

These corrected fixed-terminal-acceleration results total 7/31.  The earlier
10/31 figure was produced with the unsound nominal-violation-anchor
intersection and must not be used.  With formula-aware coverage restored, the
RG part of the free-terminal-acceleration ablation gives the same per-rule
counts (RG1 0/5, RG2 2/5, RG3 4/4, RG1+RG3 0/2).  The IN part still needs to be
rerun in the scenario-data environment before a corrected full-cohort
free-terminal total is reported.

RG2 originally failed all five cases because two one-sided-repair assumptions
were still active: `not brakes_abruptly` tightened the acceleration lower
bound over the complete horizon, and bridge frames retained an implicit
`v_repaired <= v_recorded` cap. The bridge implementation now applies the RG2
acceleration predicate only at its temporally active frames and removes that
directional velocity cap. The focused bridge test suite includes a regression
which requires mild braking at the active frame and stronger braking later to
reconnect to the fixed endpoint.

## Current temporal limitation

A middle rule violation can depend on an immutable earlier state through a
past-time operator. For example, an IN3 evaluation at sample 5 involving
`once[1,1]` reads an atomic predicate at sample 0. With `k_L = 0` fixed, the
specific SAT branch which tries to flip that historical atom is unavailable.
This does **not** prove that the complete scenario is infeasible: another
controllable antecedent or consequent can still repair the same implication.

The remaining Boolean limitation is not that VP constrains only the earliest
violation.  The current SAT layer chooses one global Boolean assignment, while
an outer-global rule is a conjunction of per-anchor Boolean formulae.  The
predicate-value estimator safely removes anchors where the selected literal is
provably irrelevant, but different retained anchors may still be repaired more
economically by different Boolean branches.  A time-indexed branch assignment
for the affected `G(A -> B)` anchors is therefore a possible next extension;
it must preserve the same conservative cofactor proof before an anchor is
discarded.
