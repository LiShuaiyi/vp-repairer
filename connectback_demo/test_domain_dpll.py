"""Checks that ``DomainDPLL`` keeps unit-propagated literals when it backtracks (doc 11.3 item 8)."""

import random

import sympy as sp
from z3 import sat

from crrepairer.smt.sat_solver.dpll_domain import DomainDPLL

VARS = "abcdefgh"


def random_cnf(rng):
    clauses = []
    for _ in range(rng.randint(1, 7)):
        chosen = rng.sample(VARS, rng.randint(1, 4))
        clauses.append([("~" if rng.random() < 0.5 else "") + v for v in chosen])
    text = " & ".join("(" + " | ".join(c) + ")" if len(c) > 1 else c[0] for c in clauses)
    return clauses, str(sp.to_cnf(sp.sympify(text), simplify=False))


def satisfies(clauses, model):
    return all(any(literal in model for literal in clause) for clause in clauses)


def test_minimal_example_keeps_unit_literal():
    # Before the fix the solver returned ['~g'], dropping the unit clause a.
    solver = DomainDPLL("a & (~g | e) & (~g | ~e)", repair_literals=["g"])
    assert solver.solve() == sat and sorted(solver.model) == ["a", "~g"]


def test_random_cnfs_models_are_models():
    # The same generator found 5 non-models in 2000 CNFs before the fix.
    rng = random.Random(0)
    for _ in range(2000):
        clauses, cnf = random_cnf(rng)
        if cnf in ("True", "False"):
            continue
        guidance = rng.sample(
            [("~" if rng.random() < 0.5 else "") + v for v in VARS], rng.randint(0, 3))
        domains = {v: {rng.randint(0, 1)} for v in rng.sample(VARS, rng.randint(0, 2))}
        expected = bool(sp.satisfiable(sp.And(
            sp.sympify(cnf),
            *[sp.Symbol(v) if d == {1} else ~sp.Symbol(v) for v, d in domains.items()])))
        solver = DomainDPLL(cnf, repair_literals=guidance, domains=domains)
        # Domains only prune literals the search assigns, so SAT may hold
        # without the domain units; only the model property is required.
        if solver.solve() == sat:
            assert satisfies(clauses, solver.model), (cnf, guidance, solver.model)
            for v, d in domains.items():
                assert (("~" + v) if d == {1} else v) not in solver.model
        else:
            assert not expected or domains, cnf
