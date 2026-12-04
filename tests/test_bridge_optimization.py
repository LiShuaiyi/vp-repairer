from types import SimpleNamespace

import numpy as np

from commonroad.scenario.state import CustomState

from crrepairer.repairer.vp.constraints import (
    safe_distance_piecewise_secant_constraints,
    safe_distance_secant_velocity_coefficient,
)
from crrepairer.repairer.vp.optimization import VPOptimization


class _Optimizer(VPOptimization):
    def __init__(self):
        self._tc = 0
        self._vp_repair_mode = "bridge"
        self._vp_coupled_sv_upper_constraints = ()
        self.config = SimpleNamespace(
            repair=SimpleNamespace(
                acceleration_smoothing_position_absolute_tolerance=0.0,
                acceleration_smoothing_position_relative_tolerance=0.0,
                acceleration_smoothing_jerk_weight=1.0,
            )
        )


class _StraightCLCS:
    @staticmethod
    def convert_to_cartesian_coords(s, d):
        return np.asarray([s, d], dtype=float)


def test_safe_distance_secant_is_conservative_on_bridge_velocity_interval():
    velocity_lower = 4.0
    velocity_upper = 12.0
    deceleration = 8.0
    reaction_time = 1.0
    coefficient = safe_distance_secant_velocity_coefficient(
        velocity_lower,
        velocity_upper,
        deceleration,
        reaction_time,
    )

    def nonlinear_distance(velocity):
        return velocity**2 / (2.0 * deceleration) + reaction_time * velocity

    intercept = nonlinear_distance(velocity_upper) - coefficient * velocity_upper
    velocities = np.linspace(velocity_lower, velocity_upper, 101)
    secant = coefficient * velocities + intercept
    nonlinear = np.asarray([nonlinear_distance(v) for v in velocities])

    np.testing.assert_allclose(secant[[0, -1]], nonlinear[[0, -1]])
    assert np.all(secant >= nonlinear - 1.0e-12)


def test_piecewise_safe_distance_secants_limit_box_overapproximation():
    velocity_lower = 0.0
    velocity_upper = 50.0
    deceleration = 8.0
    reaction_time = 1.0
    exact_cap_constant = 1000.0

    def nonlinear_distance(velocity):
        return velocity**2 / (2.0 * deceleration) + reaction_time * velocity

    lane_cap_at_upper = exact_cap_constant - nonlinear_distance(velocity_upper)
    rows = safe_distance_piecewise_secant_constraints(
        lane_cap_at_upper,
        velocity_lower,
        velocity_upper,
        deceleration,
        reaction_time,
        max_segment_width=1.0,
    )
    velocities = np.linspace(velocity_lower, velocity_upper, 1001)
    approximations = []
    for lane_cap, reference_velocity, coefficient in rows:
        rhs = lane_cap + coefficient * reference_velocity
        approximations.append(
            exact_cap_constant - rhs + coefficient * velocities
        )
    piecewise_upper = np.max(np.asarray(approximations), axis=0)
    nonlinear = np.asarray([nonlinear_distance(v) for v in velocities])

    assert len(rows) == 50
    assert np.all(piecewise_upper >= nonlinear - 1.0e-12)
    assert np.max(piecewise_upper - nonlinear) <= 1.0 / 64.0 + 1.0e-12


def test_bridge_lp_allows_deceleration_then_acceleration_and_fixes_terminal():
    optimizer = _Optimizer()
    solution = optimizer._solve_velocity_planning_lp(
        dt=1.0,
        s_hat=np.asarray([1.0, 2.0, 2.5]),
        v_hat=np.asarray([1.0, 1.0, 1.0]),
        smin=np.asarray([0.75, 1.5, 2.5]),
        smax=np.asarray([0.75, 1.5, 2.5]),
        vmin=np.zeros(3),
        vmax=np.full(3, 3.0),
        amin=-2.0,
        amax=2.0,
        jmin=-2.0,
        jmax=2.0,
        repair_mode="bridge",
        initial_s=0.0,
        initial_v=1.0,
        initial_a=0.0,
        terminal_a=0.0,
    )

    np.testing.assert_allclose(solution["s"], [0.75, 1.5, 2.5])
    np.testing.assert_allclose(solution["v"], [0.5, 1.0, 1.0])
    accelerations = np.diff(np.r_[1.0, solution["v"]])
    assert np.any(accelerations < 0.0)
    assert np.any(accelerations > 0.0)
    assert accelerations[-1] == 0.0


def test_bridge_lp_applies_rg2_acceleration_lower_bound_only_at_active_step():
    optimizer = _Optimizer()
    optimizer._vp_step_acceleration_lower_constraints = {0: -0.5}
    solution = optimizer._solve_velocity_planning_lp(
        dt=1.0,
        s_hat=np.asarray([2.75, 4.75, 5.75]),
        v_hat=np.asarray([2.5, 1.5, 0.5]),
        smin=np.asarray([2.75, 4.75, 5.75]),
        smax=np.asarray([2.75, 4.75, 5.75]),
        vmin=np.asarray([2.5, 1.5, 0.5]),
        vmax=np.asarray([2.5, 1.5, 0.5]),
        amin=-2.0,
        amax=2.0,
        jmin=-2.0,
        jmax=2.0,
        repair_mode="bridge",
        initial_s=0.0,
        initial_v=3.0,
        initial_a=0.0,
        terminal_a=-1.0,
    )

    accelerations = np.diff(np.r_[3.0, solution["v"]])
    np.testing.assert_allclose(accelerations, [-0.5, -1.0, -1.0])
    assert accelerations[0] >= -0.5
    assert np.any(accelerations[1:] < -0.5)


def test_bridge_trajectory_copies_both_recorded_endpoints_exactly():
    optimizer = _Optimizer()
    states = [
        CustomState(
            time_step=index,
            position=np.asarray([float(index), float(index) * 0.1]),
            velocity=1.0 + index,
            orientation=0.2 * index,
            acceleration=0.3 * index,
        )
        for index in range(4)
    ]
    repaired = optimizer._build_repaired_trajectory(
        states,
        _StraightCLCS(),
        s=np.asarray([0.8, 1.7, 2.6]),
        v=np.asarray([1.5, 2.0, 4.0]),
        dt=1.0,
    )

    for repaired_endpoint, recorded_endpoint in (
        (repaired.state_list[0], states[0]),
        (repaired.state_list[-1], states[-1]),
    ):
        np.testing.assert_array_equal(
            repaired_endpoint.position, recorded_endpoint.position
        )
        assert repaired_endpoint.velocity == recorded_endpoint.velocity
        assert repaired_endpoint.orientation == recorded_endpoint.orientation
        assert repaired_endpoint.acceleration == recorded_endpoint.acceleration


def test_bridge_free_terminal_acceleration_keeps_only_terminal_pose_and_speed():
    optimizer = _Optimizer()
    optimizer.config.repair.bridge_fix_terminal_acceleration = False
    states = [
        CustomState(
            time_step=index,
            position=np.asarray([float(index), float(index) * 0.1]),
            velocity=1.0 + index,
            orientation=0.2 * index,
            acceleration=10.0 + index,
        )
        for index in range(4)
    ]
    repaired = optimizer._build_repaired_trajectory(
        states,
        _StraightCLCS(),
        s=np.asarray([0.8, 1.7, 2.6]),
        v=np.asarray([1.5, 2.0, 4.0]),
        dt=1.0,
    )

    terminal = repaired.state_list[-1]
    np.testing.assert_array_equal(terminal.position, states[-1].position)
    assert terminal.velocity == states[-1].velocity
    assert terminal.orientation == states[-1].orientation
    assert terminal.acceleration == 2.0
    assert terminal.acceleration != states[-1].acceleration


def test_bridge_terminal_tolerances_keep_optimized_position_and_speed():
    optimizer = _Optimizer()
    optimizer.config.repair.bridge_fix_terminal_acceleration = False
    optimizer.config.repair.bridge_terminal_position_tolerance = 0.2
    optimizer.config.repair.bridge_terminal_velocity_tolerance = 0.2
    states = [
        CustomState(
            time_step=index,
            position=np.asarray([float(index), float(index) * 0.1]),
            velocity=1.0 + index,
            orientation=0.2 * index,
            acceleration=10.0 + index,
        )
        for index in range(4)
    ]
    repaired = optimizer._build_repaired_trajectory(
        states,
        _StraightCLCS(),
        s=np.asarray([0.8, 1.7, 2.9]),
        v=np.asarray([1.5, 2.0, 3.9]),
        dt=1.0,
    )

    terminal = repaired.state_list[-1]
    np.testing.assert_allclose(terminal.position, [2.9, 0.0])
    assert terminal.velocity == 3.9
    assert terminal.acceleration == 1.9
