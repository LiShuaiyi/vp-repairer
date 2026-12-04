from types import SimpleNamespace

import pytest

from crrepairer.repairer.vp.constraints import (
    UnsupportedVPCandidateError,
    VPConstraintExtraction,
)


class ActiveInterval:
    count = 1

    @staticmethod
    def contains(_time_step):
        return True


def make_extractor(rule, proposition):
    extractor = object.__new__(VPConstraintExtraction)
    extractor.config = SimpleNamespace(repair=SimpleNamespace(rules=[rule]))
    extractor._sel_prop = [proposition]
    extractor._last_extraction_debug = []
    return extractor


def test_in1_non_stop_line_candidate_is_rejected():
    prop = SimpleNamespace(name="some_fixed_intersection_fact", alphabet="a")
    extractor = make_extractor("R_IN1", prop)

    with pytest.raises(UnsupportedVPCandidateError, match="non-stop-line"):
        extractor._validate_intersection_candidate_support(
            temporal_steps={id(prop): ActiveInterval()},
            conflict_trajectory_interval=None,
        )

    assert extractor._last_extraction_debug == [
        {
            "proposition": prop.name,
            "kind": "unsupported_in1_non_stop_line",
        }
    ]


def test_negative_conflict_candidate_without_geometry_is_rejected():
    prop = SimpleNamespace(
        name="in_intersection_conflict_area__0_1",
        alphabet="~a",
    )
    extractor = make_extractor("R_IN3_hand_draft", prop)

    with pytest.raises(UnsupportedVPCandidateError, match="geometry is unavailable"):
        extractor._validate_intersection_candidate_support(
            temporal_steps={id(prop): ActiveInterval()},
            conflict_trajectory_interval=None,
        )

    assert extractor._last_extraction_debug == [
        {
            "proposition": prop.name,
            "kind": "conflict_geometry_unavailable",
        }
    ]


def test_supported_intersection_candidates_pass_validation():
    in1_prop = SimpleNamespace(name="behind_stop_line", alphabet="~a")
    in1 = make_extractor("R_IN1", in1_prop)
    in1._validate_intersection_candidate_support(
        temporal_steps={id(in1_prop): ActiveInterval()},
        conflict_trajectory_interval=None,
    )

    conflict_prop = SimpleNamespace(
        name="in_intersection_conflict_area__0_1",
        alphabet="~b",
    )
    intersection = make_extractor("R_IN4", conflict_prop)
    intersection._validate_intersection_candidate_support(
        temporal_steps={id(conflict_prop): ActiveInterval()},
        conflict_trajectory_interval=(1.0, 2.0, "monitor"),
    )


def test_monitor_geometry_fallback_enables_required_mode_and_restores_it():
    extractor = object.__new__(VPConstraintExtraction)
    extractor._use_monitor_conflict_geometry = False
    observed_modes = []

    def monitor_geometry(**_kwargs):
        observed_modes.append(extractor._use_monitor_conflict_geometry)
        return 1.0, 2.0

    extractor._monitor_conflict_interval_on_trajectory = monitor_geometry

    interval = extractor._monitor_conflict_interval_fallback()

    assert interval == (1.0, 2.0)
    assert observed_modes == [True]
    assert extractor._use_monitor_conflict_geometry is False


def test_unsupported_rg_predicate_uses_candidate_rejection_error():
    prop = SimpleNamespace(name="cut_in__1_0", alphabet="a")
    extractor = object.__new__(VPConstraintExtraction)
    extractor._tc = 0
    extractor._sel_prop = [prop]
    extractor._extract_speed_limit_values = lambda: {
        "lane": None,
        "type": None,
        "fov": None,
        "brake": None,
    }
    extractor._temporal_constraint_steps = lambda _states: {
        id(prop): ActiveInterval()
    }
    states = [
        SimpleNamespace(time_step=0, position=(0.0, 0.0), velocity=5.0),
        SimpleNamespace(time_step=1, position=(1.0, 0.0), velocity=5.0),
    ]
    clcs = SimpleNamespace(
        convert_to_curvilinear_coords=lambda x, _y: (x, 0.0)
    )

    with pytest.raises(UnsupportedVPCandidateError, match="RG predicate"):
        extractor._extract_interstate_constraints_manually(states, clcs)


def test_rg1_constraint_rows_only_target_selected_other_vehicle():
    front_evaluator = object()
    same_evaluator = object()
    propositions = [
        SimpleNamespace(
            source_rule="R_G1",
            children=[
                SimpleNamespace(
                    base_name="in_front_of__0_1",
                    evaluator=front_evaluator,
                )
            ],
        ),
        SimpleNamespace(
            source_rule="R_G1",
            children=[
                SimpleNamespace(
                    base_name="in_same_lane__0_1",
                    evaluator=same_evaluator,
                )
            ],
        ),
    ]

    class Builder:
        @staticmethod
        def estimate_frame(evaluator, _name, _step, vehicle_ids):
            lead_id = vehicle_ids[1]
            if evaluator is front_evaluator:
                domains = {7: {1}, 8: {0}, 9: {0, 1}}
            else:
                domains = {7: {1}, 8: {1}, 9: {0, 1}}
            return SimpleNamespace(domain=frozenset(domains[lead_id]))

    vehicles = [
        SimpleNamespace(
            id=vehicle_id,
            start_time=0,
            end_time=2,
            lanelet_assignment=None,
        )
        for vehicle_id in (1, 7, 8, 9)
    ]
    extractor = object.__new__(VPConstraintExtraction)
    extractor.config = SimpleNamespace(
        repair=SimpleNamespace(rules=["R_G1"], ego_id=1)
    )
    extractor.ego_vehicle = SimpleNamespace(obstacle_id=1)
    world = SimpleNamespace(
        vehicles=vehicles,
        vehicle_by_id=lambda vehicle_id: next(
            vehicle for vehicle in vehicles if vehicle.id == vehicle_id
        ),
    )
    extractor.rule_monitor = SimpleNamespace(
        proposition_nodes=propositions,
        world=world,
        other_id=9,
    )
    extractor._vp_repair_mode = "bridge"
    extractor._ensure_semantic_in_region_builder = lambda: (Builder(), {})

    # The formula-aware temporal mask owns predicate-value pruning.  Once a
    # frame remains active, its RG1 row addresses only the selected
    # counterexample vehicle and never enumerates other scene vehicles.
    assert extractor._rg1_safe_distance_lead_ids(1) == (9,)


def test_rg1_deceleration_uses_same_selected_target_as_bridge():
    proposition_maps = {
        "in_front_of__0_1": {7: [1.0, -1.0, -1.0]},
        "in_same_lane__0_1": {7: [1.0, 1.0, 1.0]},
        "cut_in__1_0": {7: [-1.0, -1.0, -1.0]},
    }
    target = SimpleNamespace(
        id=7,
        start_time=0,
        end_time=2,
        lanelet_assignment=None,
    )
    monitor = SimpleNamespace(
        _rules=["R_G1"],
        all_props_all_ids_all=[proposition_maps],
        other_id=7,
        start_time_step=0,
        world=SimpleNamespace(vehicle_by_id=lambda _vehicle_id: target),
    )
    extractor = object.__new__(VPConstraintExtraction)
    extractor.config = SimpleNamespace(repair=SimpleNamespace(rules=["R_G1"]))
    extractor.rule_monitor = monitor
    extractor._vp_repair_mode = "deceleration"
    assert extractor._rg1_safe_distance_lead_ids(1) == (7,)
    # Temporal/PVE filtering is shared across repair modes; target selection
    # is intentionally independent of the nominal antecedent trace.
    assert extractor._rg1_safe_distance_lead_ids(2) == (7,)
