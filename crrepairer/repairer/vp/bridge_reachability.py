"""Lightweight bidirectional interval reachability for bridge VP repair.

The augmented state ``z_k = [s_k, v_k, a_{k-1}]`` retains the acceleration
memory required by jerk constraints.  The boxes computed here are sound outer
approximations: correlations between position, velocity, and acceleration are
intentionally discarded so the first bridge-repair prototype remains cheap.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class BridgeReachabilityBoxes:
    forward_lower: np.ndarray
    forward_upper: np.ndarray
    backward_lower: np.ndarray
    backward_upper: np.ndarray
    intersection_lower: np.ndarray
    intersection_upper: np.ndarray

    @property
    def empty_steps(self):
        return np.flatnonzero(
            np.any(self.intersection_lower > self.intersection_upper, axis=1)
        )


def _clip_velocity(lower, upper, v_min, v_max):
    lower[1] = max(float(lower[1]), float(v_min))
    upper[1] = min(float(upper[1]), float(v_max))


def compute_bridge_reachability_boxes(
    initial_state,
    terminal_state,
    horizon_steps,
    dt,
    acceleration_min,
    acceleration_max,
    jerk_min,
    jerk_max,
    velocity_min=0.0,
    velocity_max=np.inf,
    position_min=-np.inf,
    position_max=np.inf,
    terminal_acceleration_bounds=None,
    terminal_position_bounds=None,
    terminal_velocity_bounds=None,
):
    """Compute forward/backward boxes and their per-step intersection.

    ``initial_state`` and ``terminal_state`` contain ``[s, v, a_previous]``.
    Passing ``terminal_position_bounds=(s_lower, s_upper)`` replaces the fixed
    terminal position by that interval.  Passing
    ``terminal_velocity_bounds=(v_lower, v_upper)`` does the same for speed.
    By default the terminal acceleration is the acceleration of the final
    transition, i.e. ``(v_T-v_{T-1}) / dt``.  Passing
    ``terminal_acceleration_bounds=(a_lower, a_upper)`` instead makes the
    backward target a set with fixed terminal position/velocity and free
    incoming acceleration in that interval.
    """
    horizon_steps = int(horizon_steps)
    dt = float(dt)
    if horizon_steps < 1:
        raise ValueError("bridge horizon must contain at least one transition")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    initial_state = np.asarray(initial_state, dtype=float).reshape(3)
    terminal_state = np.asarray(terminal_state, dtype=float).reshape(3)
    a_min = float(acceleration_min)
    a_max = float(acceleration_max)
    j_min = float(jerk_min)
    j_max = float(jerk_max)
    if a_min > a_max or j_min > j_max:
        raise ValueError("invalid acceleration or jerk limits")

    lower_f = np.empty((horizon_steps + 1, 3), dtype=float)
    upper_f = np.empty_like(lower_f)
    lower_b = np.empty_like(lower_f)
    upper_b = np.empty_like(lower_f)
    lower_f[0] = upper_f[0] = initial_state
    lower_b[-1] = upper_b[-1] = terminal_state
    if terminal_position_bounds is not None:
        terminal_s_lower, terminal_s_upper = map(
            float, terminal_position_bounds
        )
        terminal_s_lower = max(float(position_min), terminal_s_lower)
        terminal_s_upper = min(float(position_max), terminal_s_upper)
        if terminal_s_lower > terminal_s_upper:
            raise ValueError("invalid terminal position bounds")
        lower_b[-1, 0] = terminal_s_lower
        upper_b[-1, 0] = terminal_s_upper
    if terminal_velocity_bounds is not None:
        terminal_v_lower, terminal_v_upper = map(
            float, terminal_velocity_bounds
        )
        terminal_v_lower = max(float(velocity_min), terminal_v_lower)
        terminal_v_upper = min(float(velocity_max), terminal_v_upper)
        if terminal_v_lower > terminal_v_upper:
            raise ValueError("invalid terminal velocity bounds")
        lower_b[-1, 1] = terminal_v_lower
        upper_b[-1, 1] = terminal_v_upper
    if terminal_acceleration_bounds is not None:
        terminal_a_lower, terminal_a_upper = map(
            float, terminal_acceleration_bounds
        )
        terminal_a_lower = max(a_min, terminal_a_lower)
        terminal_a_upper = min(a_max, terminal_a_upper)
        if terminal_a_lower > terminal_a_upper:
            raise ValueError("invalid terminal acceleration bounds")
        lower_b[-1, 2] = terminal_a_lower
        upper_b[-1, 2] = terminal_a_upper

    half_dt_sq = 0.5 * dt * dt
    for step in range(horizon_steps):
        lo = lower_f[step]
        hi = upper_f[step]
        # Union of all controls satisfying acceleration and jerk bounds for at
        # least one a_{k-1} in the current box.  Discarding their correlation
        # yields a conservative outer interval.
        u_lower = max(a_min, float(lo[2]) + j_min * dt)
        u_upper = min(a_max, float(hi[2]) + j_max * dt)
        next_lower = np.array(
            [
                lo[0] + lo[1] * dt + u_lower * half_dt_sq,
                lo[1] + u_lower * dt,
                u_lower,
            ],
            dtype=float,
        )
        next_upper = np.array(
            [
                hi[0] + hi[1] * dt + u_upper * half_dt_sq,
                hi[1] + u_upper * dt,
                u_upper,
            ],
            dtype=float,
        )
        next_lower[0] = max(next_lower[0], float(position_min))
        next_upper[0] = min(next_upper[0], float(position_max))
        _clip_velocity(
            next_lower, next_upper, velocity_min, velocity_max
        )
        lower_f[step + 1] = next_lower
        upper_f[step + 1] = next_upper

    for step in range(horizon_steps - 1, -1, -1):
        lo_next = lower_b[step + 1]
        hi_next = upper_b[step + 1]
        # In the augmented dynamics the successor acceleration component is
        # exactly u_k, so it directly bounds the reverse input.
        u_lower = max(a_min, float(lo_next[2]))
        u_upper = min(a_max, float(hi_next[2]))
        previous_lower = np.array(
            [
                lo_next[0] - hi_next[1] * dt + u_lower * half_dt_sq,
                lo_next[1] - u_upper * dt,
                max(a_min, u_lower - j_max * dt),
            ],
            dtype=float,
        )
        previous_upper = np.array(
            [
                hi_next[0] - lo_next[1] * dt + u_upper * half_dt_sq,
                hi_next[1] - u_lower * dt,
                min(a_max, u_upper - j_min * dt),
            ],
            dtype=float,
        )
        previous_lower[0] = max(previous_lower[0], float(position_min))
        previous_upper[0] = min(previous_upper[0], float(position_max))
        _clip_velocity(
            previous_lower, previous_upper, velocity_min, velocity_max
        )
        lower_b[step] = previous_lower
        upper_b[step] = previous_upper

    intersection_lower = np.maximum(lower_f, lower_b)
    intersection_upper = np.minimum(upper_f, upper_b)
    return BridgeReachabilityBoxes(
        forward_lower=lower_f,
        forward_upper=upper_f,
        backward_lower=lower_b,
        backward_upper=upper_b,
        intersection_lower=intersection_lower,
        intersection_upper=intersection_upper,
    )


def refine_bridge_reachability_boxes_with_lp(
    boxes,
    *,
    initial_state,
    terminal_state,
    horizon_steps,
    dt,
    acceleration_min,
    acceleration_max,
    jerk_min,
    jerk_max,
    velocity_min=0.0,
    velocity_max=np.inf,
    position_min=-np.inf,
    position_max=np.inf,
    fix_terminal_acceleration=True,
    terminal_position_bounds=None,
    terminal_velocity_bounds=None,
    numerical_margin=1.0e-7,
):
    """Tighten bridge boxes by exact full-horizon LP projection.

    Forward/backward interval propagation loses correlations between position,
    velocity, and acceleration.  The bridge dynamics are linear, so the exact
    marginal range of each state component can instead be obtained by solving
    two small LPs over the complete horizon.  The returned object retains the
    inexpensive directional boxes for diagnostics and replaces only their
    intersection by the tighter certified projection.

    No braking/acceleration switch is introduced: signed acceleration remains
    free within its physical and jerk bounds.
    """
    horizon_steps = int(horizon_steps)
    dt = float(dt)
    initial_state = np.asarray(initial_state, dtype=float).reshape(3)
    terminal_state = np.asarray(terminal_state, dtype=float).reshape(3)
    state_count = horizon_steps + 1
    variable_count = 2 * state_count
    a_min = float(acceleration_min)
    a_max = float(acceleration_max)
    j_min = float(jerk_min)
    j_max = float(jerk_max)

    def s_idx(step):
        return int(step)

    def v_idx(step):
        return state_count + int(step)

    equalities = []
    equality_rhs = []

    def append_equality(entries, rhs):
        row = np.zeros(variable_count)
        for index, coefficient in entries:
            row[int(index)] = float(coefficient)
        equalities.append(row)
        equality_rhs.append(float(rhs))

    append_equality(((s_idx(0), 1.0),), initial_state[0])
    append_equality(((v_idx(0), 1.0),), initial_state[1])
    if terminal_position_bounds is None:
        append_equality(((s_idx(horizon_steps), 1.0),), terminal_state[0])
    if terminal_velocity_bounds is None:
        append_equality(((v_idx(horizon_steps), 1.0),), terminal_state[1])
    for step in range(horizon_steps):
        append_equality(
            (
                (s_idx(step + 1), 1.0),
                (s_idx(step), -1.0),
                (v_idx(step), -0.5 * dt),
                (v_idx(step + 1), -0.5 * dt),
            ),
            0.0,
        )
    if fix_terminal_acceleration:
        append_equality(
            (
                (v_idx(horizon_steps), 1.0),
                (v_idx(horizon_steps - 1), -1.0),
            ),
            terminal_state[2] * dt,
        )

    inequalities = []
    inequality_rhs = []

    def append_upper(entries, rhs):
        row = np.zeros(variable_count)
        for index, coefficient in entries:
            row[int(index)] = float(coefficient)
        inequalities.append(row)
        inequality_rhs.append(float(rhs))

    for step in range(horizon_steps):
        acceleration_entries = (
            (v_idx(step + 1), 1.0),
            (v_idx(step), -1.0),
        )
        append_upper(acceleration_entries, a_max * dt)
        append_upper(
            tuple((index, -coefficient) for index, coefficient in acceleration_entries),
            -a_min * dt,
        )

    # Jerk between successive transition accelerations.
    for step in range(horizon_steps - 1):
        jerk_entries = (
            (v_idx(step), 1.0),
            (v_idx(step + 1), -2.0),
            (v_idx(step + 2), 1.0),
        )
        append_upper(jerk_entries, j_max * dt * dt)
        append_upper(
            tuple((index, -coefficient) for index, coefficient in jerk_entries),
            -j_min * dt * dt,
        )

    # The first transition must also respect jerk relative to the fixed
    # incoming acceleration at the immutable initial state.
    first_acceleration_entries = (
        (v_idx(1), 1.0),
        (v_idx(0), -1.0),
    )
    append_upper(
        first_acceleration_entries,
        initial_state[2] * dt + j_max * dt * dt,
    )
    append_upper(
        tuple(
            (index, -coefficient)
            for index, coefficient in first_acceleration_entries
        ),
        -initial_state[2] * dt - j_min * dt * dt,
    )

    A_eq = np.asarray(equalities, dtype=float)
    b_eq = np.asarray(equality_rhs, dtype=float)
    A_ub = np.asarray(inequalities, dtype=float)
    b_ub = np.asarray(inequality_rhs, dtype=float)
    variable_bounds = [
        (float(position_min), float(position_max))
        for _ in range(state_count)
    ] + [
        (float(velocity_min), float(velocity_max))
        for _ in range(state_count)
    ]
    if terminal_position_bounds is not None:
        terminal_s_lower, terminal_s_upper = map(
            float, terminal_position_bounds
        )
        variable_bounds[s_idx(horizon_steps)] = (
            max(float(position_min), terminal_s_lower),
            min(float(position_max), terminal_s_upper),
        )
    if terminal_velocity_bounds is not None:
        terminal_v_lower, terminal_v_upper = map(
            float, terminal_velocity_bounds
        )
        variable_bounds[v_idx(horizon_steps)] = (
            max(float(velocity_min), terminal_v_lower),
            min(float(velocity_max), terminal_v_upper),
        )

    def optimize(objective):
        result = linprog(
            c=objective,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=variable_bounds,
            method="highs",
        )
        if not result.success:
            raise RuntimeError(
                "Full-horizon bridge dynamics are infeasible: "
                f"{result.message}"
            )
        return float(result.fun)

    projected_lower = np.array(boxes.intersection_lower, dtype=float, copy=True)
    projected_upper = np.array(boxes.intersection_upper, dtype=float, copy=True)
    margin = max(0.0, float(numerical_margin))
    for step in range(state_count):
        for component, index in (
            (0, s_idx(step)),
            (1, v_idx(step)),
        ):
            objective = np.zeros(variable_count)
            objective[index] = 1.0
            lower = optimize(objective) - margin
            upper = -optimize(-objective) + margin
            projected_lower[step, component] = max(
                projected_lower[step, component], lower
            )
            projected_upper[step, component] = min(
                projected_upper[step, component], upper
            )

        if step == 0:
            acceleration_lower = acceleration_upper = float(initial_state[2])
        else:
            objective = np.zeros(variable_count)
            objective[v_idx(step)] = 1.0 / dt
            objective[v_idx(step - 1)] = -1.0 / dt
            acceleration_lower = optimize(objective) - margin
            acceleration_upper = -optimize(-objective) + margin
        projected_lower[step, 2] = max(
            projected_lower[step, 2], acceleration_lower
        )
        projected_upper[step, 2] = min(
            projected_upper[step, 2], acceleration_upper
        )

    return BridgeReachabilityBoxes(
        forward_lower=boxes.forward_lower,
        forward_upper=boxes.forward_upper,
        backward_lower=boxes.backward_lower,
        backward_upper=boxes.backward_upper,
        intersection_lower=projected_lower,
        intersection_upper=projected_upper,
    )
