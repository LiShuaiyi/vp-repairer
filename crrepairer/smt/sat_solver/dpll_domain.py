import math
import functools

from sympy.logic.boolalg import is_cnf
from copy import deepcopy
from z3 import sat, unsat

from crrepairer.smt.sat_solver.dpll import DPLL


class DomainDPLL:
    def __init__(
        self,
        sympy_cnf: str,
        prop_nodes=None,
        tv_time_step=0,
        domains=None,
        repair_literals=None,
        admissible_polarities=None,
    ):
        """
        Based on the pseudocode in Wikipedia page:
        https://en.wikipedia.org/wiki/DPLL_algorithm

        domains: dict[str, set[int]]
          e.g. {"a": {0,1}, "b": {1}, "c": {0}}
        """
        assert is_cnf(sympy_cnf), (
            "<DPLL>: the given formula {} is not CNF or"
            " not in the sympy CNF standard".format(sympy_cnf)
        )
        self._prop_nodes = prop_nodes
        self._tv_time_step = tv_time_step
        self._domains = domains or {}
        # Keep executable-polarity admissibility separate from reachable-set
        # truth domains; they have different semantics even when both prune.
        self._admissible_polarities = admissible_polarities or {}
        # Every singleton domain is a proven predicate fact over the reachable
        # set.  It remains active for the complete repair phase; {0, 1} is the
        # only representation of an unrestricted proposition.
        self._repair_literals = list(dict.fromkeys(repair_literals or ()))
        self._base_cnf = self._assign_cnf(sympy_cnf)
        self._cnf = list()
        self._literals = list()
        self._assign_true = set()
        self._assign_false = set()
        self._new_true = []
        self._new_false = []
        self._model = set()
        self._rebuild_cnf()

    @property
    def model(self):
        return set.union(self._assign_true, self._assign_false)

    @property
    def literals(self):
        return self._literals

    @property
    def cnf(self):
        return self._cnf

    @property
    def domains(self):
        return self._domains

    @property
    def repair_literals(self):
        return self._repair_literals

    @property
    def admissible_polarities(self):
        return self._admissible_polarities

    @staticmethod
    def get_literal(cnf, prop_nodes, tv_time_step: int):
        return DPLL.get_domain_guided_literal(cnf, prop_nodes, tv_time_step)

    @staticmethod
    def _assign_cnf(sympy_cnf):
        return (
            sympy_cnf.replace("(", "")
            .replace("~~", "")
            .replace(")", "")
            .replace("|", "")
            .split(" & ")
        )

    @staticmethod
    def _apply_domains(cnf, domains):
        """
        Turn variable domains into unit clauses and append to CNF.
        - {1} => x
        - {0} => ~x
        - {0,1} => no constraint
        """
        if not domains:
            return cnf

        extra_units = []
        for var, allowed in domains.items():
            if not isinstance(var, str) or len(var) != 1:
                raise ValueError(f"<DPLL>: domain key must be single-character var, got: {var}")
            allowed = set(allowed)
            if allowed == {1}:
                extra_units.append(var)
            elif allowed == {0}:
                extra_units.append("~" + var)
            elif allowed == {0, 1}:
                pass
            else:
                raise ValueError(f"<DPLL>: invalid domain for {var}: {allowed} (must be {{0}}, {{1}}, or {{0,1}})")
        return cnf + extra_units

    def _reset_search_state(self):
        self._assign_true = set()
        self._assign_false = set()
        self._new_true = []
        self._new_false = []

    def _rebuild_cnf(self):
        # Domains constrain a variable only when the DPLL search actually
        # selects it.  Encoding every singleton domain as a unit clause would
        # force irrelevant variables into the returned partial model.
        self._cnf = deepcopy(self._base_cnf)
        self._literals = self.get_literal(
            self._cnf, self._prop_nodes, self._tv_time_step
        )
        self._reset_search_state()

    def set_domains(self, domains=None):
        self._domains = dict(domains) if domains is not None else {}
        self._rebuild_cnf()

    def set_search_guidance(
        self,
        domains=None,
        repair_literals=None,
        admissible_polarities=None,
    ):
        self._domains = dict(domains) if domains is not None else {}
        self._repair_literals = list(dict.fromkeys(repair_literals or ()))
        self._admissible_polarities = {
            str(variable): set(values)
            for variable, values in (admissible_polarities or {}).items()
        }
        self._rebuild_cnf()

    def update_cnf(self, cnf, domains=None):
        """
        cnf: sympy CNF string
        domains: optional new domains
        """
        self._base_cnf = self._assign_cnf(cnf)
        if domains is not None:
            self._domains = dict(domains)
        self._rebuild_cnf()

    def solve(self):
        self._active_cnf_states = set()
        try:
            return self._solve(deepcopy(self._cnf))
        finally:
            self._active_cnf_states.clear()

    def back_tracking(self):
        for i in self._new_true:
            self._assign_true.remove(i)
        for i in self._new_false:
            self._assign_false.remove(i)

    def _solve(self, cnf):
        # A repeated CNF on the current recursion path means that the selected
        # literal did not simplify the formula.  Recursing again can never
        # discover a new assignment and previously ended in RecursionError for
        # larger IN5 formulas after counterexample clauses were appended.
        state = tuple(sorted(cnf))
        if state in self._active_cnf_states:
            return unsat
        self._active_cnf_states.add(state)
        try:
            return self._solve_active(cnf)
        finally:
            self._active_cnf_states.remove(state)

    def _solve_active(self, cnf):
        # On failure, restore the assignment this level was entered with.
        # Clearing all assignments (as before) also dropped the literals that
        # enclosing levels had derived by unit propagation, so an enclosing
        # level that then succeeded on its other branch returned a "model"
        # without them, e.g. ['~g'] instead of ['a', '~g'] for
        # a & (~g | e) & (~g | ~e) with repair_literals=['g'].
        saved = (set(self._assign_true), set(self._assign_false))

        def fail():
            self._assign_true, self._assign_false = set(saved[0]), set(saved[1])
            return unsat

        cnf = [clause.replace("~~", "") for clause in cnf]

        # An empty clause is a contradiction and must be handled before unit
        # propagation (the empty string otherwise behaves like a substring of
        # every clause in the string-based representation).
        if any(len(clause) == 0 for clause in cnf):
            return fail()

        units = [i for i in cnf if len(i) < 3]
        units = list(set(units))
        self._new_true = []
        self._new_false = []
        self._assign_true = set(self._assign_true)
        self._assign_false = set(self._assign_false)

        if any(not self._literal_allowed_by_domain(unit) for unit in units):
            return fail()

        if len(units):
            cnf = self.unit_propagation(cnf, units)

        if len(cnf) == 0:
            return sat

        if any(len(clause) == 0 for clause in cnf):
            return fail()

        literals = self.get_literal(cnf, self._prop_nodes, self._tv_time_step)
        lit = self.choose_literal(literals)

        allowed_values = self._allowed_values(lit[-1])
        if not allowed_values:
            return fail()
        required_lit = self._required_literal(lit[-1])
        if required_lit is not None:
            if self._solve(deepcopy(cnf) + [required_lit]) == sat:
                return sat
            return fail()

        if self._solve(deepcopy(cnf) + [lit]) == sat:
            return sat
        opposite_lit = lit[1:] if lit.startswith("~") else "~" + lit
        if self._solve(deepcopy(cnf) + [opposite_lit]) == sat:
            return sat
        return fail()

    def choose_literal(self, literals):
        literal_vars = {literal[-1] for literal in literals}
        for preferred in self._repair_literals:
            if preferred[-1] in literal_vars:
                return preferred
        return literals[0]

    def _singleton_domain_literal(self, var):
        allowed = set(self._domains.get(var, {0, 1}))
        if allowed == {1}:
            return var
        if allowed == {0}:
            return "~" + var
        if allowed == {0, 1}:
            return None
        raise ValueError(
            f"<DPLL>: invalid domain for {var}: {allowed} "
            "(must be {0}, {1}, or {0,1})"
        )

    def _literal_allowed_by_domain(self, literal):
        allowed = self._allowed_values(literal[-1])
        requested = 0 if literal.startswith("~") else 1
        return requested in allowed

    def _allowed_values(self, var):
        domain = set(self._domains.get(var, {0, 1}))
        admissible = set(self._admissible_polarities.get(var, {0, 1}))
        return domain.intersection(admissible)

    def _required_literal(self, var):
        allowed = self._allowed_values(var)
        if allowed == {1}:
            return var
        if allowed == {0}:
            return "~" + var
        if allowed == {0, 1}:
            return None
        if not allowed:
            return None
        raise ValueError(f"<DPLL>: invalid admissible values for {var}: {allowed}")

    def unit_propagation(self, cnf, units):
        for unit in units:
            if "~" in unit:
                self._assign_false.add(unit)
                self._new_false.append(unit)
                i = 0
                while True:
                    if unit in cnf[i]:
                        cnf.remove(cnf[i])
                        i -= 1
                    elif unit[-1] in cnf[i]:
                        cnf[i] = cnf[i].replace(unit[-1], "").strip()
                        if "  " in cnf[i]:
                            cnf[i] = cnf[i].replace("  ", " ")
                    i += 1
                    if i >= len(cnf):
                        break
            else:
                self._assign_true.add(unit)
                self._new_true.append(unit)
                i = 0
                while True:
                    if "~" + unit in cnf[i]:
                        cnf[i] = cnf[i].replace("~" + unit, "").strip()
                        if "  " in cnf[i]:
                            cnf[i] = cnf[i].replace("  ", " ")
                    elif unit in cnf[i]:
                        cnf.remove(cnf[i])
                        i -= 1
                    i += 1
                    if i >= len(cnf):
                        break
        return cnf


if __name__ == "__main__":
    # Example 1: a & b, with a in {0,1}, b in {1}
    dpll_solver = DomainDPLL("a & b")
    dpll_solver.set_domains({"a": {0, 1}, "b": {1}})
    print(dpll_solver.solve())
    print(dpll_solver.model)

    # Example 2: a & b, with b in {0} => UNSAT
    dpll_solver2 = DomainDPLL("a & b")
    dpll_solver2.set_domains({"a": {0, 1}, "b": {0}})
    print(dpll_solver2.solve())
    print(dpll_solver2.model)
