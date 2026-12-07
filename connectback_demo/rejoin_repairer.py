"""Connect-back VP repair: rejoin a (possibly delayed) nominal suffix.

This demo subclasses the bridge prototype without modifying it.  Indices are
relative to ``all_states`` (index 0 is the immutable state at ``tc``):

* ``rejoin_index`` ``c``: the repaired state at ``c`` equals the nominal state
  ``m = c - delay``;
* for ``k > c`` the repaired trajectory is the nominal suffix delayed by
  ``delay`` steps, i.e. ``x(k) = x_nom(k - delay)``.

``delay == 0`` is time-indexed rejoin; ``delay > 0`` keeps the nominal
speed-over-position profile after the junction but arrives later.  Only the
prefix ``[1, c]`` and the junction jerk towards the first suffix transition are
optimized.  The complete spliced trajectory is still validated by the original
monitor, so every reported success is checked on the real rule semantics.
"""

import os
import numpy as np
from scipy.optimize import linprog
from commonroad.scenario.trajectory import Trajectory

from crrepairer.repairer.vp.bridge_reachability import (
    BridgeReachabilityBoxes,
    compute_bridge_reachability_boxes,
    refine_bridge_reachability_boxes_with_lp,
)
from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer


def junction_acceleration_bounds(v_nom, m, dt, amin, amax, jmin, jmax):
    """Admissible incoming acceleration at the junction state ``m``.

    The spliced trajectory satisfies the jerk bound across the junction iff
    ``(a_next - a_c) / dt`` lies in ``[jmin, jmax]``, where ``a_next`` is the
    first suffix acceleration.  Matching ``a_c = a_next`` is sufficient but not
    necessary.  Without a suffix the incoming acceleration is free.
    """
    if m + 1 >= len(v_nom):
        return float(amin), float(amax)
    a_next = float(v_nom[m + 1] - v_nom[m]) / float(dt)
    lower = max(float(amin), a_next - float(jmax) * float(dt))
    upper = min(float(amax), a_next - float(jmin) * float(dt))
    if lower > upper:
        return None
    return lower, upper


def rejoin_dynamics_feasible(
    s_nom,
    v_nom,
    a0,
    rejoin_index,
    delay,
    dt,
    amin,
    amax,
    jmin,
    jmax,
    vmax,
    position_tolerance=0.0,
):
    """Rule-free LP check whether the junction is physically reachable.

    Variables are ``v_1..v_c`` (and ``v_{c+1}`` pinned to the suffix).  The
    check is exact for the longitudinal model; ``position_tolerance`` relaxes
    the junction position when ``s_nom`` is only approximately consistent with
    the LP projection.
    """
    c = int(rejoin_index)
    m = c - int(delay)
    n = len(v_nom) - 1
    if c < 1 or m < 1 or c > n:
        return False
    has_suffix = m + 1 <= n and c + 1 <= n
    count = c + (1 if has_suffix else 0)  # v_1..v_c (+ v_{c+1})
    bounds = [(0.0, float(vmax))] * count
    bounds[c - 1] = (float(v_nom[m]), float(v_nom[m]))
    if has_suffix:
        bounds[c] = (float(v_nom[m + 1]), float(v_nom[m + 1]))
    v0 = float(v_nom[0])

    def v_term(i):
        # Linear representation of v_i as (coefficient row, constant).
        row = np.zeros(count)
        if i == 0:
            return row, v0
        row[i - 1] = 1.0
        return row, 0.0

    A_ub, b_ub = [], []
    for i in range(count):
        r1, k1 = v_term(i + 1)
        r0, k0 = v_term(i)
        A_ub.append(r1 - r0)
        b_ub.append(amax * dt - (k1 - k0))
        A_ub.append(r0 - r1)
        b_ub.append(-amin * dt + (k1 - k0))
    # Jerk, including the first transition relative to the fixed a0.
    for i in range(count):
        r_next, k_next = v_term(i + 1)
        r_cur, k_cur = v_term(i)
        if i == 0:
            expr = r_next - r_cur
            const = (k_next - k_cur) - float(a0) * dt
        else:
            r_prev, k_prev = v_term(i - 1)
            expr = r_next - 2.0 * r_cur + r_prev
            const = k_next - 2.0 * k_cur + k_prev
        A_ub.append(expr)
        b_ub.append(jmax * dt * dt - const)
        A_ub.append(-expr)
        b_ub.append(-jmin * dt * dt + const)
    # Junction position: s_c = s_0 + sum (v_{i-1} + v_i) dt / 2.
    pos = np.zeros(count)
    pos_const = float(s_nom[0])
    for i in range(1, c + 1):
        for j in (i - 1, i):
            row, k = v_term(j)
            pos += 0.5 * dt * row
            pos_const += 0.5 * dt * k
    target = float(s_nom[m])
    A_ub.append(pos)
    b_ub.append(target + position_tolerance - pos_const)
    A_ub.append(-pos)
    b_ub.append(-(target - position_tolerance) + pos_const)
    result = linprog(
        np.zeros(count),
        A_ub=np.asarray(A_ub),
        b_ub=np.asarray(b_ub),
        bounds=bounds,
        method="highs",
    )
    return bool(result.success)


class RejoinVPTrajectoryRepairer(VPTrajectoryRepairer):
    """Bridge VP repair whose prefix rejoins a delayed nominal suffix."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rejoin = None
        self._rejoin_nominal_cache = None

    def set_rejoin(self, rejoin_index, delay=0):
        self.rejoin = (int(rejoin_index), int(delay))

    def clear_rejoin(self):
        self.rejoin = None

    def _rejoin_active(self):
        return (
            self.rejoin is not None
            and getattr(self, "_vp_repair_mode", None) == "bridge"
        )

    def _rejoin_nominal(self, all_states, trajectory_clcs, dt):
        key = (id(trajectory_clcs), len(all_states), float(dt))
        cache = self._rejoin_nominal_cache
        if cache is not None and cache[0] == key:
            return cache[1]
        s_nom = np.asarray(
            [
                trajectory_clcs.convert_to_curvilinear_coords(
                    float(state.position[0]), float(state.position[1])
                )[0]
                for state in all_states
            ],
            dtype=float,
        )
        v_nom = np.asarray(
            [max(0.0, float(getattr(state, "velocity", 0.0))) for state in all_states],
            dtype=float,
        )
        a_nom = np.zeros_like(v_nom)
        a_nom[0] = float(getattr(all_states[0], "acceleration", 0.0) or 0.0)
        a_nom[1:] = np.diff(v_nom) / float(dt)
        nominal = (s_nom, v_nom, a_nom)
        self._rejoin_nominal_cache = (key, nominal)
        return nominal

    def _get_bridge_reachability_boxes(self, all_states, trajectory_clcs, dt):
        if self.rejoin is None:
            return super()._get_bridge_reachability_boxes(
                all_states, trajectory_clcs, dt
            )
        c, delay = self.rejoin
        n = len(all_states) - 1
        m = c - delay
        if not (1 <= m and c <= n and (delay == 0 or c < n)):
            raise RuntimeError(f"invalid rejoin (c={c}, delay={delay}, n={n})")
        cache = getattr(self, "_bridge_reachability_cache", None)
        cache_key = ("rejoin", id(trajectory_clcs), n, float(dt), c, delay)
        if cache is not None and cache[0] == cache_key:
            return cache[1]

        s_nom, v_nom, a_nom = self._rejoin_nominal(all_states, trajectory_clcs, dt)
        amin, amax, jmin, jmax = self._get_longitudinal_planning_limits()
        vmax = float(self.config.vehicle.qp_veh_config.v_lon_max)
        a_bounds = junction_acceleration_bounds(
            v_nom, m, dt, amin, amax, jmin, jmax
        )
        if a_bounds is None:
            raise RuntimeError("junction jerk towards the suffix is infeasible")
        initial = (s_nom[0], v_nom[0], a_nom[0])
        terminal = (s_nom[m], v_nom[m], a_bounds[0])
        common = dict(
            horizon_steps=c,
            dt=dt,
            acceleration_min=amin,
            acceleration_max=amax,
            jerk_min=jmin,
            jerk_max=jmax,
            velocity_min=0.0,
            velocity_max=vmax,
            position_min=float(min(s_nom[0], s_nom[m])),
            position_max=float(max(s_nom[0], s_nom[m])),
        )
        prefix = compute_bridge_reachability_boxes(
            initial_state=initial,
            terminal_state=terminal,
            terminal_acceleration_bounds=a_bounds,
            **common,
        )
        if getattr(self, "rejoin_exact_projection", False):
            prefix = refine_bridge_reachability_boxes_with_lp(
                prefix,
                initial_state=initial,
                terminal_state=terminal,
                fix_terminal_acceleration=False,
                **common,
            )
        lower = np.empty((n + 1, 3))
        upper = np.empty((n + 1, 3))
        lower[: c + 1] = prefix.intersection_lower
        upper[: c + 1] = prefix.intersection_upper
        for k in range(c + 1, n + 1):
            point = (s_nom[k - delay], v_nom[k - delay], a_nom[k - delay])
            lower[k] = upper[k] = point
        if delay > 0:
            # The parent checks the recorded terminal against the last box.
            # Hull it with the shifted terminal; the LP below re-pins the
            # junction and truncates the suffix, so only PVE sees the hull.
            recorded = np.array((s_nom[n], v_nom[n], a_nom[n]))
            lower[n] = np.minimum(lower[n], recorded)
            upper[n] = np.maximum(upper[n], recorded)
        boxes = BridgeReachabilityBoxes(
            forward_lower=lower,
            forward_upper=upper,
            backward_lower=lower,
            backward_upper=upper,
            intersection_lower=lower,
            intersection_upper=upper,
        )
        self._bridge_reachability_cache = (cache_key, boxes)
        self._bridge_terminal_acceleration = None
        return boxes

    def _convert_lanelet_constraints_to_trajectory_constraints(self, *args, **kwargs):
        bounds = super()._convert_lanelet_constraints_to_trajectory_constraints(
            *args, **kwargs
        )
        if not self._rejoin_active():
            return bounds
        # Extracted bounds are only sufficient conditions.  The suffix after
        # the junction is the fixed nominal and is checked exactly by the
        # monitor, so its conservative bounds must not reject the junction.
        c = self.rejoin[0]
        # Optionally treat the pinned junction state like the suffix: it is a
        # fixed point and is checked exactly by the monitor.
        first = c - 1 if getattr(self, "exact_junction_bounds", False) else c
        widened = []
        for index, values in enumerate(bounds):
            values = np.asarray(values, dtype=float).copy()
            values[first:] = -1.0e9 if index % 2 == 0 else 1.0e9
            widened.append(values)
        if getattr(self, "nominal_branch_guidance", False):
            all_states = args[4] if len(args) > 4 else kwargs["all_states"]
            trajectory_clcs = args[7] if len(args) > 7 else kwargs["trajectory_clcs"]
            self._apply_nominal_lane_branch(
                widened, all_states, first, trajectory_clcs
            )
        return tuple(values.tolist() for values in widened)

    def _shares_lane_at(self, s, vehicle_ids, time_step, trajectory_clcs):
        """Exact ``in_same_lane`` test for the ego placed at path position s.

        Mirrors ``PredInSameLane.evaluate_boolean`` with the ego lanelet
        assignment computed from its shape, as in ``update_ego_vehicle``.
        """
        world = self.rule_monitor.world
        road_network = world.road_network
        ego = world.vehicle_by_id(self.ego_vehicle.obstacle_id)
        position = trajectory_clcs.convert_to_cartesian_coords(float(s), 0.0)
        orientation = self._orientation_from_trajectory_clcs(
            trajectory_clcs, float(s), fallback=0.0
        )
        shape = ego.shape.rotate_translate_local(
            np.asarray(position, dtype=float), orientation
        )
        ego_lanes = road_network.find_lanes_by_lanelets(
            set(road_network.lanelet_network.find_lanelet_by_shape(shape))
        )
        for vehicle in world.vehicles:
            if vehicle.id == ego.id or int(vehicle.id) not in vehicle_ids:
                continue
            assignment = getattr(vehicle, "lanelet_assignment", {}).get(time_step)
            if not assignment:
                continue
            if ego_lanes & road_network.find_lanes_by_lanelets(assignment):
                return True
        return False

    def _lane_change_boundary(self, vehicle_ids, time_step, s_upper, s_lower, trajectory_clcs,
                              coarse=0.5, fine=0.02):
        """Smallest s such that [s, s_upper] shares no lane at this time.

        Walks back from the nominal position (known not to share a lane) in
        coarse steps, then bisects the last transition.
        """
        if self._shares_lane_at(s_upper, vehicle_ids, time_step, trajectory_clcs):
            return float(s_upper)
        good, s = float(s_upper), float(s_upper)
        while s - coarse >= s_lower:
            s -= coarse
            if self._shares_lane_at(s, vehicle_ids, time_step, trajectory_clcs):
                bad = s
                while good - bad > fine:
                    mid = 0.5 * (good + bad)
                    if self._shares_lane_at(mid, vehicle_ids, time_step, trajectory_clcs):
                        bad = mid
                    else:
                        good = mid
                return good
            good = s
        return float(max(s_lower, good))

    def _nominal_not_same_lane_steps(self, all_states):
        """Nominal "no shared lane" steps and the monitor's vehicles per step.

        Returns ``(steps, vehicles)``: ``steps[k]`` is True where the nominal
        ego shares a lane with none of the vehicles the monitor quantifies
        over at k (the RG1 antecedent is false for all of them);
        ``vehicles[k]`` is that vehicle set.
        """
        monitor = self.rule_monitor
        offset = int(all_states[0].time_step) - int(monitor.start_time_step)
        steps = np.ones(len(all_states), dtype=bool)
        vehicles = [set() for _ in all_states]
        found = False
        for rule_props in monitor.all_props_all_ids_all:
            for name, per_vehicle in rule_props.items():
                if not name.startswith("in_same_lane"):
                    continue
                found = True
                for vehicle_id, values in per_vehicle.items():
                    values = np.asarray(values, dtype=float)
                    for k in range(len(all_states)):
                        i = k + offset
                        if 0 <= i < len(values) and np.isfinite(values[i]):
                            vehicles[k].add(int(vehicle_id))
                            if values[i] >= 0.0:
                                steps[k] = False
        if not found:
            steps[:] = False
        return steps, vehicles

    def _apply_nominal_lane_branch(self, bounds, all_states, first, trajectory_clcs=None):
        """Per-anchor branch taken from the nominal (prototype, RG1 only).

        The global SAT literal ``G keeps_safe_distance`` imposes safe-distance
        rows even where the nominal has already left the lead vehicle's lane.
        On such anchors the nominal's own branch ``not in_same_lane`` is used
        instead: the safe-distance rows are dropped and replaced by
        ``s_k >= s_branch(k)``.  With ``nominal_branch_mode == "nominal"``
        ``s_branch`` is the nominal position where the run of "no shared lane"
        starts (``s_nom(j0)``); with ``"exact"`` it is the lane-change boundary
        at time k, i.e. the smallest s whose interval up to ``s_nom(k)`` shares
        no lane with any vehicle (exact in_same_lane on the ego shape).  The
        monitor validates the final result.
        """
        s_nom = self._rejoin_nominal_cache[1][0]
        steps, monitored = self._nominal_not_same_lane_steps(all_states)
        exact = getattr(self, "nominal_branch_mode", "nominal") == "exact"
        boxes = getattr(self, "_bridge_reachability_cache", None)
        guided = {}
        run_start = None
        for k in range(1, len(all_states)):
            if not steps[k]:
                run_start = None
                continue
            run_start = k if run_start is None else run_start
            if k - 1 >= first:
                continue
            if exact and trajectory_clcs is not None:
                s_lower = (
                    float(boxes[1].intersection_lower[k, 0])
                    if boxes is not None else float(s_nom[0])
                )
                guided[k - 1] = self._lane_change_boundary(
                    monitored[k], int(all_states[k].time_step), float(s_nom[k]),
                    min(s_lower, float(s_nom[k])), trajectory_clcs,
                )
            else:
                guided[k - 1] = float(s_nom[run_start])  # LP index k-1
        if not guided:
            return
        s_min = bounds[0]
        for t, s_branch in guided.items():
            s_min[t] = max(s_min[t], s_branch)
        rows = getattr(self, "_vp_coupled_sv_upper_constraints", ())
        self._vp_coupled_sv_upper_constraints = tuple(
            row for row in rows if int(row[0]) not in guided
        )
        self.nominal_branch_anchor_count = len(guided)

    def _solve_velocity_planning_lp(self, **kwargs):
        if not self._rejoin_active():
            return super()._solve_velocity_planning_lp(**kwargs)
        if not getattr(self, "_early_probe", False):
            # Inputs of the latest rejoin LP, for the early rejoin (``_early_rejoin``).
            self._early_lp_context = (
                {k: (np.array(v, dtype=float) if isinstance(v, (list, tuple, np.ndarray)) else v)
                 for k, v in kwargs.items()},
                tuple(getattr(self, "_vp_coupled_sv_upper_constraints", ())),
                dict(getattr(self, "_vp_step_acceleration_lower_constraints", {})),
            )
        c, delay = self.rejoin
        m = c - delay
        horizon = len(kwargs["s_hat"])  # LP index t <-> all_states index t + 1
        nominal = self._rejoin_nominal_cache[1]
        s_nom, v_nom, _ = nominal
        junction = c - 1
        length = min(c + 1, horizon)
        trimmed = {
            key: np.asarray(kwargs[key], dtype=float)[:length].copy()
            for key in ("s_hat", "v_hat", "vmin", "vmax", "smin", "smax")
        }
        tolerance = 1.0e-6
        if not (
            trimmed["smin"][junction] - tolerance
            <= s_nom[m]
            <= trimmed["smax"][junction] + tolerance
            and trimmed["vmin"][junction] - tolerance
            <= v_nom[m]
            <= trimmed["vmax"][junction] + tolerance
        ):
            raise RuntimeError("rule bounds exclude the nominal junction state")
        trimmed["smin"][junction] = trimmed["smax"][junction] = s_nom[m]
        trimmed["vmin"][junction] = trimmed["vmax"][junction] = v_nom[m]
        if length == c + 1:
            # Pin the first suffix velocity so jerk and acceleration rows
            # cover the junction.  Its position follows the recorded suffix.
            trimmed["vmin"][c] = trimmed["vmax"][c] = v_nom[m + 1]
            trimmed["smin"][c] = s_nom[m] - 1.0e3
            trimmed["smax"][c] = s_nom[m] + 1.0e3
            trimmed["s_hat"][c] = s_nom[m + 1]
        # Optional safety margins (``bridge_lp_margin_s`` [m], ``bridge_lp_margin_v``
        # [m/s]; default 0): the extracted bounds of the free steps before the
        # junction are tightened, so that an LP vertex does not lie exactly on
        # an approximate rule constraint (coordinate conversion, safe-distance
        # linearization) that the monitor then evaluates exactly.  A bound is
        # only tightened while its interval stays wider than twice the margin.
        margin_s = float(getattr(self, "bridge_lp_margin_s", 0.0) or 0.0)
        margin_v = float(getattr(self, "bridge_lp_margin_v", 0.0) or 0.0)
        for t in range(junction):
            for lo_key, hi_key, margin in (("smin", "smax", margin_s), ("vmin", "vmax", margin_v)):
                if margin <= 0.0:
                    continue
                lo, hi = trimmed[lo_key][t], trimmed[hi_key][t]
                if np.isfinite(lo) and np.isfinite(hi) and hi - lo <= 2.0 * margin:
                    continue
                if np.isfinite(hi):
                    trimmed[hi_key][t] = hi - margin
                if np.isfinite(lo) and (lo_key != "vmin" or lo > 0.0):
                    trimmed[lo_key][t] = lo + margin
        call = dict(kwargs)
        call.update(trimmed)
        call["terminal_a"] = None
        # Suffix rows are fixed by the nominal and validated by the monitor.
        saved_coupled = getattr(self, "_vp_coupled_sv_upper_constraints", ())
        saved_step_lower = getattr(
            self, "_vp_step_acceleration_lower_constraints", {}
        )
        self._vp_coupled_sv_upper_constraints = tuple(
            (row[0], row[1], row[2] - margin_s) if margin_s > 0.0 and int(row[0]) < junction else row
            for row in saved_coupled if int(row[0]) < c
        )
        self._vp_step_acceleration_lower_constraints = {
            t: bound for t, bound in saved_step_lower.items() if int(t) < c
        }
        # Late start (``_late_start`` = b > 0, the window repair): the states
        # 1..b are the nominal ones; the LP starts from the nominal state at b
        # (position, velocity and acceleration, so the first acceleration and
        # jerk rows connect to it) and its rows are shifted by b.  The
        # extracted bounds of the kept prefix are dropped: it is checked
        # exactly by the monitor, like the suffix.
        b = int(getattr(self, "_late_start", 0) or 0)
        if b > 0:
            _, _, a_nom = nominal
            for key in ("s_hat", "v_hat", "vmin", "vmax", "smin", "smax"):
                call[key] = call[key][b:]
            call.update(initial_s=float(s_nom[b]), initial_v=float(v_nom[b]), initial_a=float(a_nom[b]),
                        s0=None, v0=None, time_offset=int(call.get("time_offset", 0)) + b)
            self._vp_coupled_sv_upper_constraints = tuple(
                (int(row[0]) - b, row[1], row[2])
                for row in self._vp_coupled_sv_upper_constraints if int(row[0]) >= b)
            self._vp_step_acceleration_lower_constraints = {
                int(t) - b: bound for t, bound in self._vp_step_acceleration_lower_constraints.items()
                if int(t) >= b}
        try:
            sol = super()._solve_velocity_planning_lp(**call)
        finally:
            self._vp_coupled_sv_upper_constraints = saved_coupled
            self._vp_step_acceleration_lower_constraints = saved_step_lower
        suffix = np.arange(c + 1, horizon + 1) - delay
        sol = dict(sol)
        if b > 0:
            sol["s"] = np.concatenate((s_nom[1:b + 1], np.asarray(sol["s"])))
            sol["v"] = np.concatenate((v_nom[1:b + 1], np.asarray(sol["v"])))
        sol["s"] = np.concatenate((np.asarray(sol["s"])[:c], s_nom[suffix]))
        sol["v"] = np.concatenate((np.asarray(sol["v"])[:c], v_nom[suffix]))
        return sol

    def _build_repaired_trajectory(self, all_states, trajectory_clcs, s, v, dt):
        trajectory = super()._build_repaired_trajectory(
            all_states, trajectory_clcs, s, v, dt
        )
        if not self._rejoin_active():
            return trajectory
        self._early_build_context = (all_states, trajectory_clcs, dt)
        if int(all_states[0].time_step) != int(self._tc):
            raise RuntimeError("rejoin demo assumes all_states[0] is the state at tc")
        c, delay = self.rejoin
        states = list(trajectory.state_list)
        for k in range(1, int(getattr(self, "_late_start", 0) or 0) + 1):  # kept nominal prefix
            states[k] = self._copy_state(all_states[k])
        for k in range(c, len(all_states)):
            state = self._copy_state(all_states[k - delay])
            state.time_step = int(all_states[k].time_step)
            states[k] = state
        return Trajectory(all_states[0].time_step, states)

    # ------------------------------------------------------------------
    # Counterexample-guided safe-distance leads (RG1), ``bridge_counterexample_leads``.
    #
    # The constraint extraction protects RG1 safe distance only for the
    # vehicle the monitor reported for the original trajectory
    # (``rule_monitor.other_id``).  RG1 quantifies over every vehicle, so a
    # candidate can be rejected by the monitor because of another lead in
    # the same lane (doc 10.4).  With this option, when the monitor rejects a
    # rejoin candidate and RG1 is violated first by another vehicle, that
    # vehicle is added to the protected leads and the same SAT model is
    # solved again (at most ``bridge_counterexample_max_leads`` vehicles per
    # repair; the protected set is kept for the later SAT models).  Its rows
    # use the same construction as the target's (piecewise secants over the
    # bridge velocity interval), at every step where the semantic reachable
    # set says that it may be in front of the ego in the same lane.  Adding
    # rows only removes LP solutions, so every accepted trajectory is still
    # validated by the monitor and the pre-filter stays sound.
    # ------------------------------------------------------------------
    bridge_counterexample_leads = False
    bridge_counterexample_max_leads = 5

    # The original constraint extraction of RG2 ("does not brake abruptly",
    # ``_constraint_not_break_abruptly``) raises ``qp_veh_config.a_lon_min``
    # globally and never restores it, so a repair run after another one on the
    # same repairer (the scan runs the one-sided repair first) would start with
    # the previous repair's limit.  Every repair starts from the limits the
    # repairer was created with.
    _LIMIT_FIELDS = ("a_lon_min", "a_lon_max", "j_lon_min", "j_lon_max", "v_lon_max")

    def _restore_initial_limits(self):
        qp = self.config.vehicle.qp_veh_config
        saved = getattr(self, "_initial_limits", None)
        if saved is None:
            self._initial_limits = {k: getattr(qp, k) for k in self._LIMIT_FIELDS if hasattr(qp, k)}
        else:
            for k, v in saved.items():
                setattr(qp, k, v)

    def repair(self, *args, **kwargs):
        self._restore_initial_limits()
        self._cex_leads = []
        self._cex_check = None
        self.cex_stats = {"cex_leads": "", "cex_resolves": 0}
        self._early_lp_context = self._early_build_context = None
        self.early_stats = (
            {"early_c": "", "early_b": "", "early_result": "", "early_lp_solves": 0, "early_lp_time": 0.0,
             "early_monitor_calls": 0, "early_monitor_time": 0.0}
            if self._early_enabled() else {}
        )
        return super().repair(*args, **kwargs)

    # ------------------------------------------------------------------
    # Early rejoin, ``bridge_early_rejoin``.
    #
    # After the monitor accepts a rejoin at T, the same SAT model and the
    # same extracted constraints are kept and only the LP is solved again,
    # pinned to the nominal from step c on (the rejoin LP above with
    # ``rejoin = (c, 0)``; the extracted bounds and coupled rows at the
    # junction c - 1 are dropped, as for the junction at T: a pinned state is
    # checked exactly by the monitor).  The smallest c with a feasible LP is
    # found by bisection (about log2 T LPs, no SAT, PVE or constraint
    # extraction).  Feasibility is not guaranteed to be monotone in c (the
    # step c - 1 is unconstrained only when it is the junction), so the
    # bisection is a heuristic.  The earlier candidate is kept only if the
    # monitor accepts it; otherwise the candidate halfway to T is tried, at
    # most ``bridge_early_rejoin_monitor_tries`` monitor checks, and the
    # solution at T is kept.  The success rate is therefore unchanged.
    # ------------------------------------------------------------------
    bridge_early_rejoin = False
    bridge_early_rejoin_monitor_tries = 2
    # Window repair: also keep the nominal before b (latest start by bisection,
    # b before the nominal's first violation), the LP starting from the nominal
    # state at b.  Monitor candidates: (b, c), then (0, c), then (0, halfway to T).
    bridge_late_start = False

    def _early_enabled(self):
        return bool(self.bridge_early_rejoin) and self.rejoin is not None and self.rejoin[1] == 0

    def _early_sweep(self, solve, c_first, T, stats):
        """Analysis only (``CB_EARLY_SWEEP=1``): the LP at every c from the earliest to T.

        Records ``c:deviation:peak|a|`` per c in ``early_sweep`` (deviation = sum of
        |s - s_nom| over the steps, in path coordinates; no monitor check).  The
        time of these LPs is taken out of the runtime and the early-rejoin stats.
        """
        s_nom, v_nom, _ = self._rejoin_nominal_cache[1]
        dt = float(self.config.scenario.dt)
        keep = (self.runtime_breakdown["lp"], stats["early_lp_solves"], stats["early_lp_time"])
        out = []
        for c in range(int(c_first), int(T) + 1):
            sol = solve(c)
            if sol is None:
                out.append(f"{c}:nan:nan")
                continue
            s = np.asarray(sol["s"], dtype=float)
            v = np.asarray(sol["v"], dtype=float)
            dev = float(np.sum(np.abs(s - s_nom[1:len(s) + 1])))
            acc = np.diff(np.concatenate(([v_nom[0]], v))) / dt
            out.append(f"{c}:{dev:.4f}:{float(np.max(np.abs(acc))):.4f}")
        self.runtime_breakdown["lp"], stats["early_lp_solves"], stats["early_lp_time"] = keep
        stats["early_sweep"] = ";".join(out)

    def _early_rejoin(self, trajectory):
        import math
        import time

        stats = self.early_stats
        T = self.rejoin[0]
        stats["early_c"] = T
        stats["early_b"] = 0
        lp_ctx, build_ctx = self._early_lp_context, self._early_build_context
        if lp_ctx is None or build_ctx is None:
            stats["early_result"] = "no_context"
            return trajectory
        kwargs, coupled, step_lower = lp_ctx
        all_states, trajectory_clcs, dt = build_ctx
        saved = (self.rejoin, getattr(self, "_vp_coupled_sv_upper_constraints", ()),
                 getattr(self, "_vp_step_acceleration_lower_constraints", {}))

        def solve(c, b=0):
            call = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kwargs.items()}
            for key, value in (("smin", -1.0e9), ("smax", 1.0e9), ("vmin", -1.0e9), ("vmax", 1.0e9)):
                call[key][c - 1:] = value
            self.rejoin = (c, 0)
            self._late_start = int(b)
            self._vp_coupled_sv_upper_constraints = tuple(r for r in coupled if int(r[0]) < c - 1)
            self._vp_step_acceleration_lower_constraints = {
                t: bound for t, bound in step_lower.items() if int(t) < c - 1}
            self._early_probe = True
            start = time.time()
            try:
                return self._solve_velocity_planning_lp(**call)
            except Exception:  # noqa: BLE001 - infeasible (or failed) LP
                return None
            finally:
                self._early_probe = False
                self._late_start = 0
                elapsed = time.time() - start
                stats["early_lp_solves"] += 1
                stats["early_lp_time"] += elapsed
                self.runtime_breakdown["lp"] += elapsed

        # The nominal is kept unchanged before b and from c on, so b must lie
        # before the nominal's first violation and c after its last one
        # (monitor robustness of the original; index 0 = monitor start step).
        c_lo, b_hi = 1, 0
        try:
            rob = np.atleast_2d(np.asarray(self.rule_monitor.rob_rule, dtype=float))
            violated = np.flatnonzero(np.any(rob < 0, axis=0))
            if len(violated):
                shift = int(getattr(self.rule_monitor, "_start_time_step", all_states[0].time_step)) \
                    - int(all_states[0].time_step)
                c_lo = max(1, int(violated[-1]) + shift + 1)
                b_hi = max(0, int(violated[0]) + shift - 1)
        except Exception:  # noqa: BLE001 - no robustness: search from step 1, no late start
            c_lo, b_hi = 1, 0
        if not self.bridge_late_start:
            b_hi = 0
        stats["early_c_min"] = c_lo
        stats["early_b_max"] = b_hi
        try:
            # 1. earliest c (bisection; the solution at T is the feasible upper end)
            lo, hi, c_star, sol_c = c_lo, T, T, None
            while lo < hi:
                mid = (lo + hi) // 2
                sol = solve(mid)
                if sol is not None:
                    hi, c_star, sol_c = mid, mid, sol
                else:
                    lo = mid + 1
            if os.environ.get("CB_EARLY_SWEEP") and c_star < T:
                self._early_sweep(solve, c_star, T, stats)
            # 2. latest start b for this c (bisection; b = 0 is feasible)
            b_star, sol_b = 0, sol_c
            lo, hi = 0, min(b_hi, c_star - 2)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                sol = solve(c_star, mid)
                if sol is not None:
                    lo, b_star, sol_b = mid, mid, sol
                else:
                    hi = mid - 1
            if c_star >= T and b_star == 0:
                stats["early_result"] = "none_feasible"
                return trajectory
            # 3. monitor: the window, then the earlier rejoin alone, then halfway to T
            candidates = [(b_star, c_star, sol_b)]
            if b_star > 0 and c_star < T:
                candidates.append((0, c_star, sol_c))
            if c_star < T:
                candidates.append((0, (c_star + T) // 2, None))
            for b, c, sol in candidates[:max(1, int(self.bridge_early_rejoin_monitor_tries))]:
                if c >= T and b == 0:
                    break
                if sol is None:
                    sol = solve(c, b)
                    if sol is None:
                        continue
                self.rejoin, self._late_start = (c, 0), b
                start = time.time()
                try:
                    candidate = self._build_repaired_trajectory(all_states, trajectory_clcs, sol["s"], sol["v"], dt)
                finally:
                    self._late_start = 0
                self.runtime_breakdown["trajectory_build"] += time.time() - start
                start = time.time()
                try:
                    tv, other, _ = self._monitor_check(candidate.state_list)
                except Exception:  # noqa: BLE001
                    tv, other = -math.inf, None
                elapsed = time.time() - start
                stats["early_monitor_calls"] += 1
                stats["early_monitor_time"] += elapsed
                self.runtime_breakdown["compliance_check"] += elapsed
                if math.isinf(tv) and tv > 0:
                    stats["early_c"], stats["early_b"] = c, b
                    stats["early_result"] = "window" if b > 0 else "earlier"
                    self._cex_check = (candidate.state_list, (tv, other))
                    return candidate
            stats["early_result"] = "monitor_rejected"
            return trajectory
        finally:
            self.rejoin, self._vp_coupled_sv_upper_constraints, self._vp_step_acceleration_lower_constraints = saved
            self._late_start = 0

    def _cex_enabled(self):
        return (
            bool(self.bridge_counterexample_leads)
            and self._rejoin_active()
            and "R_G1" in list(getattr(self.config.repair, "rules", ()))
        )

    def _extract_interstate_constraints_manually(self, all_states, lanelet_clcs, trajectory_clcs=None):
        result = super()._extract_interstate_constraints_manually(all_states, lanelet_clcs, trajectory_clcs)
        if self._cex_enabled() and getattr(self, "_cex_leads", None):
            self._add_counterexample_lead_rows(all_states, lanelet_clcs, trajectory_clcs)
        return result

    def _cex_may_lead(self, vehicle_id, time_step):
        """Reachable-set test of the RG1 antecedent (front and same lane) for one vehicle."""
        monitor = self.rule_monitor
        saved = monitor._other_id  # ``other_id`` is a read-only property over this list
        monitor._other_id = [int(vehicle_id)]
        try:
            return bool(self._rg1_reachable_safe_distance_lead_ids(int(time_step)))
        except Exception:
            return True  # unknown: protect
        finally:
            monitor._other_id = saved

    def _add_counterexample_lead_rows(self, all_states, lanelet_clcs, trajectory_clcs):
        import math
        import os

        from crrepairer.repairer.vp.constraints import safe_distance_piecewise_secant_constraints

        dt = float(self.config.scenario.dt)
        boxes = self._get_bridge_reachability_boxes(all_states, trajectory_clcs, dt)
        ego_id = int(self.ego_vehicle.obstacle_id)
        world = self.rule_monitor.world
        follow = world.vehicle_by_id(ego_id)
        deceleration = abs(float(follow.vehicle_param.get("a_min")))
        reaction = float(follow.vehicle_param.get("t_react"))
        width = float(os.environ.get("CRREPAIR_VP_SAFE_DISTANCE_SEGMENT_WIDTH", "1.0"))
        start, tc = int(all_states[0].time_step), int(self._tc)
        rows = self._rg1_safe_distance_lane_constraints
        for vehicle_id in self._cex_leads:
            for time_step in range(tc + 1, int(all_states[-1].time_step) + 1):
                index = time_step - start
                v_lo = max(0.0, float(boxes.intersection_lower[index, 1]))
                v_hi = float(boxes.intersection_upper[index, 1])
                if not math.isfinite(v_hi) or v_lo > v_hi:
                    continue
                if not self._cex_may_lead(vehicle_id, time_step):
                    continue
                s_up, v_up = self._constraint_keep_safe_distance(
                    world=world, lanelet_clcs=lanelet_clcs, time_step=time_step,
                    lead_id=vehicle_id, follow_id=ego_id, follow_velocity=v_hi)
                if not (math.isfinite(s_up) and math.isfinite(v_up)):
                    continue
                rows.setdefault(time_step - tc - 1, []).extend(
                    safe_distance_piecewise_secant_constraints(
                        float(s_up), v_lo, float(v_up), deceleration, reaction, max_segment_width=width))

    def _monitor_check(self, states):
        """``calc_tv_updated`` plus the first RG1 violation's vehicle (one monitor run)."""
        import math

        monitor = self.rule_monitor
        original = monitor.evaluate_consecutively
        captured = {}

        def capture(*args, **kwargs):
            out = original(*args, **kwargs)
            captured["out"] = out
            return out

        monitor.evaluate_consecutively = capture  # the shallow copy in calc_tv_updated keeps it
        try:
            tv, other = super().calc_tv_updated(states, self._tc)
        finally:
            del monitor.evaluate_consecutively
        culprit = None
        if not (math.isinf(tv) and tv > 0) and "out" in captured:
            try:
                rule_index = list(monitor._rules).index("R_G1")
                robustness, other_ids = captured["out"]
                rob = robustness[rule_index]
                if len(rob) and rob[-1] < 0 and other_ids[rule_index][-1]:
                    culprit = int(list(other_ids[rule_index][-1])[0])
            except (ValueError, IndexError, TypeError):
                culprit = None
        return tv, other, culprit

    def calc_tv_updated(self, updated_states, cut_off_time=None):
        cached = getattr(self, "_cex_check", None)
        if cached is not None and cached[0] is updated_states:
            return cached[1]
        return super().calc_tv_updated(updated_states, cut_off_time)

    def _repair_with_velocity_planning(self):
        early = self._early_enabled() and self._rejoin_active()
        if not self._cex_enabled() and not early:
            return super()._repair_with_velocity_planning()
        import math
        import time

        ego_id = int(self.ego_vehicle.obstacle_id)
        while True:
            trajectory = super()._repair_with_velocity_planning()
            if trajectory is None:
                return trajectory
            states = trajectory.state_list
            t0 = time.time()
            tv, other, culprit = self._monitor_check(states)
            self.runtime_breakdown["compliance_check"] += time.time() - t0
            self._cex_check = (states, (tv, other))
            if math.isinf(tv) and tv > 0:
                return self._early_rejoin(trajectory) if early else trajectory
            if not self._cex_enabled():
                return trajectory
            # The target itself may be the culprit: its rows are only at the
            # active anchors K, and K can drop a step where the rule turns out
            # to be violated.  It is then protected like another vehicle, at
            # every step where it may be in front in the same lane.
            if (culprit is None or culprit == ego_id or culprit in self._cex_leads
                    or len(self._cex_leads) >= int(self.bridge_counterexample_max_leads)):
                return trajectory
            self._cex_leads.append(culprit)
            self.cex_stats["cex_leads"] = ";".join(map(str, self._cex_leads))
            self.cex_stats["cex_resolves"] += 1
