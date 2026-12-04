import numpy as np

from crrepairer.repairer.vp.bridge_reachability import (
    compute_bridge_reachability_boxes,
    refine_bridge_reachability_boxes_with_lp,
)


def test_constant_velocity_bridge_survives_bidirectional_intersection():
    boxes = compute_bridge_reachability_boxes(
        initial_state=[0.0, 2.0, 0.0],
        terminal_state=[2.0, 2.0, 0.0],
        horizon_steps=5,
        dt=0.2,
        acceleration_min=-2.0,
        acceleration_max=2.0,
        jerk_min=-10.0,
        jerk_max=10.0,
        velocity_max=10.0,
    )
    nominal = np.column_stack(
        (np.linspace(0.0, 2.0, 6), np.full(6, 2.0), np.zeros(6))
    )

    assert boxes.empty_steps.size == 0
    assert np.all(nominal >= boxes.intersection_lower - 1e-12)
    assert np.all(nominal <= boxes.intersection_upper + 1e-12)
    np.testing.assert_allclose(boxes.intersection_lower[0], nominal[0])
    np.testing.assert_allclose(boxes.intersection_upper[-1], nominal[-1])


def test_terminal_incoming_acceleration_is_retained():
    boxes = compute_bridge_reachability_boxes(
        initial_state=[0.0, 1.0, 0.0],
        terminal_state=[1.0, 1.0, 0.5],
        horizon_steps=5,
        dt=0.2,
        acceleration_min=-2.0,
        acceleration_max=2.0,
        jerk_min=-10.0,
        jerk_max=10.0,
    )

    assert boxes.intersection_lower[-1, 2] == 0.5
    assert boxes.intersection_upper[-1, 2] == 0.5


def test_terminal_acceleration_can_be_left_free():
    boxes = compute_bridge_reachability_boxes(
        initial_state=[0.0, 1.0, 0.0],
        terminal_state=[1.0, 1.0, 0.5],
        horizon_steps=5,
        dt=0.2,
        acceleration_min=-2.0,
        acceleration_max=2.0,
        jerk_min=-10.0,
        jerk_max=10.0,
        terminal_acceleration_bounds=(-2.0, 2.0),
    )

    assert boxes.intersection_lower[-1, 0] == 1.0
    assert boxes.intersection_upper[-1, 0] == 1.0
    assert boxes.intersection_lower[-1, 1] == 1.0
    assert boxes.intersection_upper[-1, 1] == 1.0
    assert boxes.intersection_lower[-1, 2] < 0.5
    assert boxes.intersection_upper[-1, 2] > 0.5


def test_terminal_position_and_velocity_can_use_small_intervals():
    boxes = compute_bridge_reachability_boxes(
        initial_state=[0.0, 1.0, 0.0],
        terminal_state=[1.0, 1.0, 0.0],
        horizon_steps=5,
        dt=0.2,
        acceleration_min=-2.0,
        acceleration_max=2.0,
        jerk_min=-10.0,
        jerk_max=10.0,
        velocity_max=5.0,
        terminal_position_bounds=(0.8, 1.2),
        terminal_velocity_bounds=(0.9, 1.1),
        terminal_acceleration_bounds=(-2.0, 2.0),
    )

    np.testing.assert_allclose(boxes.backward_lower[-1, :2], [0.8, 0.9])
    np.testing.assert_allclose(boxes.backward_upper[-1, :2], [1.2, 1.1])


def test_infeasible_terminal_state_produces_empty_intersection():
    boxes = compute_bridge_reachability_boxes(
        initial_state=[0.0, 0.0, 0.0],
        terminal_state=[100.0, 0.0, 0.0],
        horizon_steps=2,
        dt=0.1,
        acceleration_min=-1.0,
        acceleration_max=1.0,
        jerk_min=-2.0,
        jerk_max=2.0,
        velocity_max=2.0,
    )

    assert boxes.empty_steps.size > 0


def test_full_horizon_lp_projection_recovers_bridge_correlations():
    kwargs = dict(
        initial_state=[0.0, 1.0, 0.0],
        terminal_state=[0.4, 1.0, 0.0],
        horizon_steps=2,
        dt=0.2,
        acceleration_min=-2.0,
        acceleration_max=2.0,
        jerk_min=-10.0,
        jerk_max=10.0,
        velocity_max=5.0,
    )
    boxes = compute_bridge_reachability_boxes(**kwargs)
    refined = refine_bridge_reachability_boxes_with_lp(
        boxes,
        **kwargs,
    )

    assert refined.empty_steps.size == 0
    assert refined.intersection_lower[1, 1] >= 1.0 - 1.0e-6
    assert refined.intersection_upper[1, 1] <= 1.0 + 1.0e-6
    assert np.all(
        refined.intersection_lower >= boxes.intersection_lower - 1.0e-8
    )
    assert np.all(
        refined.intersection_upper <= boxes.intersection_upper + 1.0e-8
    )
