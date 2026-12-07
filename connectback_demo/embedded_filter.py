"""The rejoin pre-filter run inside the rejoin repair (shared initialization).

The stand-alone filter (``RejoinFilterMixin.rejoin_filter``) runs the repair up
to the phase initialization (bridge tube, PVE, CNF), decides, and is thrown
away; the repair then repeats the same initialization.  Here the filter runs
right after the repair's own initialization of the bridge phase:

* filtered: the phase is reported unavailable, so the rejoin repair returns
  ``None`` at once (the caller falls back to the one-sided repair);
* not filtered: the repair continues on the same state.  A SAT model whose
  selected literals contain a literal the filter found unusable, or a literal
  set level 3 found infeasible together, is rejected before constraint
  extraction and LP (proposition 3: its LP is infeasible), with the same
  outcome as the LP failure (``AccelerationExitStepInfeasibleError``).

With ``embedded_learn`` the same conclusions are also conjoined to the SAT
formula as clauses (``~l`` for an unusable literal, the clause of negations for
an infeasible set), so the SAT does not propose these models at all.  This can
change which model the SAT proposes first, not only skip models.

If the filter itself fails (e.g. the trajectory CLCS cannot be built; 2 IN
cases), the case is undecided and the repair continues unchanged; the error is
kept in ``embedded_stats["ef_error"]``.

Only for rejoin at T (``set_rejoin(T, 0)``); other phases and modes are
unchanged.  ``embedded_stats`` holds the filter verdict and timing of the last
rejoin attempt.
"""

import time

from crrepairer.repairer.vp.constraints import AccelerationExitStepInfeasibleError

from connectback_demo.rejoin_filter import RejoinFilterMixin


def _same(x, y):
    """Exact equality of nested containers of numbers and arrays (NaN equals NaN)."""
    import numpy as np

    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        x, y = np.asarray(x), np.asarray(y)
        return x.shape == y.shape and bool(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
        return True
    return type(x) is type(y) and x == y


def _copy(x):
    return x.copy() if hasattr(x, "copy") else x


class EmbeddedFilterMixin(RejoinFilterMixin):
    #: Run the filter inside the rejoin repair.
    embedded_filter = True
    #: Reject SAT models with known-infeasible literals before the LP.
    embedded_skip = True
    #: Add the filter's conclusions to the SAT formula as clauses.
    embedded_learn = False
    #: Reuse the constraints of a selected-literal set (extraction and
    #: conversion) computed earlier in the same bridge phase, by the filter or
    #: for an earlier SAT model, instead of extracting them again.
    embedded_reuse = True
    #: Validation only: on a reuse hit, extract anyway, count the differences
    #: (``ef_reuse_mismatch``) and continue with the fresh constraints.
    embedded_reuse_validate = False
    #: State the extraction and conversion leave for the LP.
    _REUSE_LP_ATTRS = ("_vp_coupled_sv_upper_constraints", "_vp_step_acceleration_lower_constraints",
                       "_rg1_safe_distance_lane_constraints")

    def _embedded_applies(self):
        if not self.embedded_filter or getattr(self, "_filter_capture", False):
            return False
        if not self._rejoin_active() or self.rejoin[1] != 0:
            return False
        return self.rejoin[0] == len(self.ego_vehicle.prediction.trajectory.state_list)

    def repair(self, *args, **kwargs):
        self.embedded_stats = {}
        self._embedded_bad = {}
        self._embedded_infeasible = []
        self._reuse_cache, self._reuse_pending = {}, None
        return super().repair(*args, **kwargs)

    # ------------------------------------------------------------------
    # Constraint reuse.  The filter extracts the constraints of one literal
    # (``_literal_constraints``) with the same two calls the repair makes for
    # a SAT model: extraction, then conversion to the trajectory frame.  Both
    # are cached under the selected literals (``_sel_prop``) and the
    # counterexample leads; a repeat call replays the result and the
    # attributes the call (re)assigned.  The cache lives for one bridge phase.
    # ------------------------------------------------------------------
    def _reuse_active(self):
        return (self.embedded_reuse and getattr(self, "_vp_repair_mode", None) == "bridge"
                and self._embedded_applies())

    def _reuse_key(self, kind, args, kwargs):
        selected = tuple((id(p), str(p.alphabet)) for p in (getattr(self, "_sel_prop", None) or ()) if p is not None)
        # The curvilinear frames (a retry with a preprocessed trajectory CLCS
        # passes another object; the shared ones live for the whole phase).
        frames = tuple(id(x) for x in list(args[1:3]) + [kwargs.get("trajectory_clcs")] if x is not None)
        return (kind, selected, tuple(getattr(self, "_cex_leads", None) or ()), frames)

    def _reuse_run(self, compute, args, kwargs, final):
        import copy

        before = dict(self.__dict__)
        out = compute(*args, **kwargs)
        skip = ("runtime_breakdown", "_reuse_cache", "_reuse_pending", "embedded_stats")
        changed = {k: v for k, v in self.__dict__.items()
                   if k not in skip and "cache" not in k and (k not in before or before[k] is not v)}
        if final:
            # After the conversion the LP's inputs are complete: record them
            # whether or not the call reassigned them (an unchanged empty tuple
            # is not detected by identity).
            changed.update({k: self.__dict__[k] for k in self._REUSE_LP_ATTRS if k in self.__dict__})
        # The recorded attributes are kept by reference: the extraction builds
        # the LP attributes as new objects (it starts from fresh ``{}``) and
        # every later step only reads or reassigns them, so a cached object is
        # never changed afterwards.  Deep copies cost 1-6 ms per call.  The
        # returned bounds are copied (later steps may change them in place).
        return out, (copy.deepcopy(out), changed)

    def _reuse_replay(self, entry):
        import copy

        out, state = entry
        for k, v in state.items():
            setattr(self, k, v)
        return copy.deepcopy(out)

    def _reuse_call(self, key, compute, args, kwargs, final=False):
        cache = self._reuse_cache
        entry = cache.get(key)
        if entry is None:
            out, cache[key] = self._reuse_run(compute, args, kwargs, final)
            return out
        self._reuse_count("ef_reuse_hits")
        if not self.embedded_reuse_validate:
            return self._reuse_replay(entry)
        out, fresh = self._reuse_run(compute, args, kwargs, final)
        reused = (entry[0], {k: v for k, v in entry[1].items() if k in self._REUSE_LP_ATTRS})
        now = (fresh[0], {k: v for k, v in fresh[1].items() if k in self._REUSE_LP_ATTRS})
        if not _same(reused, now):
            self._reuse_count("ef_reuse_mismatch")
            import os
            if os.environ.get("CB_REUSE_DEBUG"):
                parts = [("out", entry[0], fresh[0])] + [
                    (k, entry[1].get(k), fresh[1].get(k)) for k in self._REUSE_LP_ATTRS]
                for name, x, y in parts:
                    if not _same(x, y):
                        with open(os.environ["CB_REUSE_DEBUG"], "a") as f:
                            f.write(f"REUSE-DIFF {key} {name}:\n  reused={x!r}\n  fresh={y!r}\n")
        return out

    def _reuse_count(self, name):
        if self.embedded_stats:  # the filter ran in this phase
            self.embedded_stats[name] = self.embedded_stats.get(name, 0) + 1

    def _reuse_extract(self, kind, compute, args, kwargs):
        if not self._reuse_active():
            return compute(*args, **kwargs)
        key = self._reuse_key(kind, args, kwargs)
        self._reuse_pending = key
        return self._reuse_call(key, compute, args, kwargs)

    # Only the RG (interstate) extraction is reused.  The IN extraction also
    # depends on the rest of the SAT model and on per-model retry state (once
    # end-time choice, conflict geometry): with the same selected literals it
    # gave different constraints in 24 of 32 reuse hits (``results/reuse_check``).
    def _extract_interstate_constraints_manually(self, *args, **kwargs):
        return self._reuse_extract("interstate", super()._extract_interstate_constraints_manually, args, kwargs)

    def _convert_lanelet_constraints_to_trajectory_constraints(self, *args, **kwargs):
        compute = super()._convert_lanelet_constraints_to_trajectory_constraints
        key, self._reuse_pending = getattr(self, "_reuse_pending", None), None
        if key is None or not self._reuse_active():
            return compute(*args, **kwargs)
        # The conversion follows the extraction of ``key``; its inputs
        # (bounds and the IN trajectory caps) are that extraction's outputs.
        curvature = bool(kwargs.get("apply_curvature_limits", True))
        return self._reuse_call(key + ("convert", curvature), compute, args, kwargs, final=True)

    def _convert_states_to_clcs(self, all_states, clcs):
        # The filter converts the phase's states to the lanelet frame for its
        # context; each LP of the same phase converts the same states again.
        # A pure function of the positions and the frame: replay it when both
        # are the same (the frame object is kept, so its id cannot be reused).
        compute = super()._convert_states_to_clcs
        if not self._reuse_active():
            return compute(all_states, clcs)
        positions = tuple((float(s.position[0]), float(s.position[1])) for s in all_states)
        entry = self._reuse_cache.get(("states_clcs", id(clcs)))
        if entry is not None and entry[0] is clcs and entry[1] == positions:
            return [_copy(x) for x in entry[2]]
        out = compute(all_states, clcs)
        self._reuse_cache[("states_clcs", id(clcs))] = (clcs, positions, [_copy(x) for x in out])
        return out

    def _begin_vp_repair_phase(self, repair_mode):
        self._reuse_cache, self._reuse_pending = {}, None
        available = super()._begin_vp_repair_phase(repair_mode)
        if not available or repair_mode != "bridge" or not self._embedded_applies():
            return available
        wall, cpu = time.time(), time.process_time()
        blank = {"filtered": False, "level": "", "literals_checked": 0, "literals_pruned": 0, "pruned": ""}
        try:
            result = self._rejoin_filter_decide(dict(blank))
            error = ""
        except Exception as exc:  # e.g. the trajectory CLCS cannot be built: undecided, repair as usual
            result = blank
            error = f"{type(exc).__name__}: {exc}"[:200]
            self._filter_bad_values, self._filter_infeasible_sets = {}, []
        # The literal extraction leaves the last literal's selection behind.
        self._model = None
        self._sel_prop = None
        self._embedded_bad = getattr(self, "_filter_bad_values", {}) or {}
        self._embedded_infeasible = list(getattr(self, "_filter_infeasible_sets", []) or [])
        self.embedded_stats = {
            "ef_filtered": bool(result["filtered"]), "ef_level": result["level"],
            "ef_pruned": result.get("pruned", ""), "ef_enum_status": result.get("enum_status", ""),
            "ef_time": time.time() - wall, "ef_cpu": time.process_time() - cpu,
            "ef_skips": 0, "ef_infeasible_sets": len(self._embedded_infeasible), "ef_error": error,
            "ef_learned": 0, "ef_reuse_hits": 0, "ef_reuse_mismatch": 0,
        }
        # Per-level CPU time and counts (``rejoin_filter._rejoin_filter_decide``).
        for key in ("cpu_ctx", "cpu_l0", "cpu_l1", "cpu_l2", "cpu_l2_extract", "cpu_l3", "cpu_l3_poly",
                    "literals_checked", "literals_pruned", "enum_checks", "polytope_runs"):
            self.embedded_stats[f"ef_{key}"] = result.get(key, 0)
        self.embedded_stats["ef_bad_literals"] = sum(len(v) for v in self._embedded_bad.values())
        if not result["filtered"] and self.embedded_learn:
            self.embedded_stats["ef_learned"] = self._embedded_add_clauses()
        return not result["filtered"]

    def _embedded_add_clauses(self):
        """Conjoin the filter's conclusions to the SAT formula (learned clauses).

        A literal found unusable becomes the unit of its negation; a literal
        set found infeasible together becomes the clause of the negations.  The
        SAT then never proposes these models (instead of proposing them and
        having them rejected one by one).
        """
        clauses = []
        for var, values in sorted(self._embedded_bad.items()):
            for value in sorted(values):
                clauses.append(f"~{var}" if value else var)
        for x in self._embedded_infeasible:
            lits = [f"~{v}" if s else v for v, s in sorted(x)]
            clauses.append(lits[0] if len(lits) == 1 else "(" + " | ".join(lits) + ")")
        if clauses:
            solver = self.sat_solver
            solver._formula = f"({solver._formula}) & " + " & ".join(clauses)
        return len(clauses)

    def _repair_with_velocity_planning(self):
        if self.embedded_skip and self.embedded_stats and getattr(self, "_vp_repair_mode", None) == "bridge":
            selected = set()
            for prop in getattr(self, "_sel_prop", None) or ():
                if prop is None:
                    continue
                literal = str(prop.alphabet)
                selected.add((literal.lstrip("~"), not literal.startswith("~")))
            bad = [f"{'' if s else '~'}{v}" for v, s in selected if int(s) in self._embedded_bad.get(v, ())]
            if not bad:
                bad = ["{" + ",".join(f"{'' if s else '~'}{v}" for v, s in sorted(x)) + "}"
                       for x in self._embedded_infeasible if x <= selected][:1]
            if bad:
                self.embedded_stats["ef_skips"] += 1
                raise AccelerationExitStepInfeasibleError(f"embedded filter: infeasible literal(s) {bad[0]}")
        return super()._repair_with_velocity_planning()
