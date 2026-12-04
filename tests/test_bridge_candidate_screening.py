import numpy as np

from examples.screen_bridge_repair_candidates import (
    classify_middle_violation,
    contiguous_intervals,
)


def test_contiguous_violation_intervals():
    assert contiguous_intervals([2, 3, 5, 8, 9]) == [(2, 3), (5, 5), (8, 9)]


def test_middle_violation_with_stable_suffix_is_candidate():
    result = classify_middle_violation(
        [1.0, 0.5, -0.1, -0.2, 0.1, 0.2, 0.3],
        dt=0.2,
        min_suffix_steps=3,
    )

    assert result["candidate"] is True
    assert result["first_violation_index"] == 2
    assert result["last_violation_index"] == 3
    assert result["recovery_index"] == 4
    assert result["violation_intervals"] == "2:3"


def test_multi_rule_trace_uses_conjunction():
    result = classify_middle_violation(
        np.array(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, -0.1, 0.2, 0.3, 0.4],
            ]
        ),
        dt=0.1,
        min_suffix_steps=3,
    )

    assert result["candidate"] is True
    assert result["last_violation_index"] == 1


def test_initial_or_terminal_violation_is_rejected():
    initial = classify_middle_violation([-0.1, 1.0, 1.0], dt=0.1)
    terminal = classify_middle_violation([1.0, -0.1], dt=0.1)

    assert initial["rejection_reason"] == "initial_state_violates"
    assert terminal["rejection_reason"] == "terminal_state_violates"


def test_suffix_duration_is_enforced():
    result = classify_middle_violation(
        [1.0, -0.1, 0.2, 0.3],
        dt=0.2,
        min_suffix_seconds=0.6,
    )

    assert result["candidate"] is False
    assert result["rejection_reason"] == "suffix_too_short:2<3"
