"""Synthetic checks of the junction lemma and witness transfer (no scenarios)."""

import numpy as np

from connectback_demo.rejoin_repairer import (
    junction_acceleration_bounds,
    rejoin_dynamics_feasible,
)

DT = 0.2
LIMITS = dict(amin=-8.0, amax=3.0, jmin=-10.0, jmax=10.0)


def _nominal(n=30, v0=10.0, accelerations=None):
    accelerations = np.zeros(n) if accelerations is None else np.asarray(accelerations)
    v = np.empty(n + 1)
    s = np.empty(n + 1)
    v[0], s[0] = v0, 0.0
    for k in range(n):
        v[k + 1] = v[k] + accelerations[k] * DT
        s[k + 1] = s[k] + 0.5 * (v[k] + v[k + 1]) * DT
    return s, v


def test_junction_interval_matches_bruteforce_jerk_check():
    _, v_nom = _nominal(accelerations=np.linspace(-1.0, 1.0, 30))
    for m in range(1, 29):
        bounds = junction_acceleration_bounds(v_nom, m, DT, **LIMITS)
        a_next = (v_nom[m + 1] - v_nom[m]) / DT
        for a_c in np.linspace(LIMITS["amin"], LIMITS["amax"], 221):
            jerk_ok = LIMITS["jmin"] <= (a_next - a_c) / DT <= LIMITS["jmax"]
            inside = bounds is not None and bounds[0] - 1e-9 <= a_c <= bounds[1] + 1e-9
            assert jerk_ok == inside


def test_no_suffix_leaves_incoming_acceleration_free():
    _, v_nom = _nominal()
    assert junction_acceleration_bounds(v_nom, len(v_nom) - 1, DT, **LIMITS) == (
        LIMITS["amin"], LIMITS["amax"],
    )


def test_witness_transfer_time_indexed_rejoin():
    s_nom, v_nom = _nominal(accelerations=np.full(30, 0.5))
    feasible = [
        rejoin_dynamics_feasible(s_nom, v_nom, 0.0, c, 0, DT, vmax=50.0, **LIMITS)
        for c in range(1, 31)
    ]
    first = feasible.index(True)
    # Upward closure: once a junction is feasible, every later one is.
    assert all(feasible[first:])


def test_delayed_rejoin_absorbs_deficit_that_blocks_time_indexed_rejoin():
    # Cap the speed at the nominal speed: catching up is impossible, so a
    # time-indexed rejoin after any deficit fails while a delayed one works.
    s_nom, v_nom = _nominal(v0=20.0)
    s_lagged = s_nom.copy()
    s_lagged[0] -= 5.0  # start 5 m (about one step at 20 m/s) behind
    assert not any(
        rejoin_dynamics_feasible(s_lagged, v_nom, 0.0, c, 0, DT, vmax=20.0, **LIMITS)
        for c in range(1, 31)
    )
    assert any(
        rejoin_dynamics_feasible(s_lagged, v_nom, 0.0, c, d, DT, vmax=20.0,
                                 position_tolerance=1e-6, **LIMITS)
        for d in (1, 2) for c in range(d + 1, 30)
    )
