"""Rule-level constraint-activation anchors K as a runtime patch.

Port of ``commonroad-repairer-vp`` commit ``f2d7f69`` (2026-11-22,
``CRREPAIR_VP_UNIFIED_CONSTRAINT_ANCHORS=1``) to this checkout, which is at
``8b047aa`` and does not contain it.  The original files are not modified.

Default (per-variable ``K_i``): at each evaluation anchor the selected
proposition is treated as unknown; the anchor is dropped only if the complete
rule formula is certified true with that proposition fixed to False and to
True (other propositions at their reachable-set estimates, after a nominal
two-cofactor guard).

Unified ``K``: the selected proposition also uses its own reachable-set
estimate, so the anchor is dropped when the complete formula is certified
true.  The commit implements this by running the same proof with a
placeholder target that does not occur in the formula; the cache key then no
longer depends on the proposition, so all assigned propositions of a rule
share one set.  ``K`` is a subset of every ``K_i``.

``install()`` recompiles ``VPConstraintExtraction._implication_active_source_anchors``
from its own source with the two code changes of the commit (the diagnostic
``unified_anchors`` fields are left out) and sets the environment switch, so
the patched function behaves like the commit's.  The connect-back repair and
the pre-filter both call this function through ``_assign_proposition``; they
must be patched together.
"""

import inspect
import os
import textwrap

ENV = "CRREPAIR_VP_UNIFIED_CONSTRAINT_ANCHORS"
TARGET = "__unified_constraint_anchors__"

_REPLACEMENTS = (
    (
        'target_variable = str(proposition.alphabet).lstrip("~")\n',
        'unified_anchors = _unified_constraint_anchors_enabled()\n'
        '    proposition_variable = str(proposition.alphabet).lstrip("~")\n'
        '    target_variable = (\n'
        '        _UNIFIED_ANCHOR_TARGET if unified_anchors else proposition_variable\n'
        '    )\n',
    ),
    (
        "if target_variable not in formula_symbols:\n",
        "if proposition_variable not in formula_symbols:\n",
    ),
)


def enabled():
    return os.environ.get(ENV, "0").strip().lower() in {"1", "true", "yes", "on"}


def install():
    """Patch the anchor proof and switch it on for this process."""
    from crrepairer.repairer.vp import constraints

    cls = constraints.VPConstraintExtraction
    original = cls._implication_active_source_anchors
    os.environ[ENV] = "1"
    if getattr(original, "_unified_anchor_patch", False):
        return
    source = textwrap.dedent(inspect.getsource(original))
    for old, new in _REPLACEMENTS:
        if source.count(old) != 1:
            raise RuntimeError(f"unified_anchors: expected one occurrence of {old!r}")
        # Replacement lines are written for the dedented body (4 spaces).
        indent = source[: source.index(old)].rsplit("\n", 1)[-1]
        source = source.replace(old, new.replace("\n    ", "\n" + indent))
    namespace = dict(vars(constraints))
    namespace["_unified_constraint_anchors_enabled"] = enabled
    namespace["_UNIFIED_ANCHOR_TARGET"] = TARGET
    exec(compile(source, inspect.getsourcefile(original), "exec"), namespace)
    patched = namespace[original.__name__]
    patched._unified_anchor_patch = True
    patched.__doc__ = (original.__doc__ or "") + "\n\n(unified anchors K: connectback_demo/unified_anchors.py)"
    cls._implication_active_source_anchors = patched
