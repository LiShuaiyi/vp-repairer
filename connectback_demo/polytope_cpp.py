"""ctypes wrapper of ``cpp/polytope_reach.cpp`` (same interface as ``polytope_feasible``).

The shared library is (re)built with g++ when missing or older than the
source.  Returns ``(feasible, empty_step, max_vertices)``; an "unknown" result
of the C++ code (topology failure, unsupported skip steps or more than
``max_vertices`` vertices, if given) is reported as
feasible with a negative vertex count, exactly like the Python version.
"""

import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent / "cpp"
_SRC = _DIR / "polytope_reach.cpp"
_LIB = _DIR / "build" / "libpolytope_reach.so"
#: Timing comparisons only: load this prebuilt library instead (e.g. an earlier version).
_LIB_OVERRIDE = os.environ.get("CONNECTBACK_POLYTOPE_LIB")
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if not _LIB_OVERRIDE and (not _LIB.exists() or _LIB.stat().st_mtime < _SRC.stat().st_mtime):
        _LIB.parent.mkdir(parents=True, exist_ok=True)
        prefix = Path(sys.prefix)  # conda env with libqhull_r headers and library
        subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", f"-I{prefix / 'include'}",
                        "-o", str(_LIB), str(_SRC), f"-L{prefix / 'lib'}", "-lqhull_r",
                        f"-Wl,-rpath,{prefix / 'lib'}"], check=True)
    lib = ctypes.CDLL(_LIB_OVERRIDE or str(_LIB))
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.polytope_feasible_cpp.argtypes = [dp, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                          ctypes.c_double, dp, dp, dp, dp, dp, dp, ip, dp, dp,
                                          ctypes.c_int, dp, ctypes.c_int, ctypes.c_double, ip, ip, ctypes.c_int]
    lib.polytope_feasible_cpp.restype = ctypes.c_int
    lib.polytope_last_error.argtypes = [ip]
    lib.polytope_last_error.restype = ctypes.c_int
    _lib = lib
    return lib


def _arr(values):
    a = np.ascontiguousarray(values, dtype=np.float64)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def polytope_feasible_cpp(initial, terminal, n, dt, jmin, jmax, a_bounds, s_bounds, v_bounds, coupled,
                          skip_jerk_steps=(2,), eps=1.0e-7, max_vertices=None):
    lib = _load()
    if tuple(skip_jerk_steps) != (2,):
        return True, None, -1
    keep = []

    def bounds(d, i):
        a, p = _arr([math.nan] + [d[k][i] for k in range(1, n + 1)])
        keep.append(a)
        return p

    rows = [(k, c, u) for k, rs in coupled.items() for c, u in rs if c > 0.0]
    steps = np.ascontiguousarray([r[0] for r in rows] or [0], dtype=np.int32)
    rc, rc_p = _arr([r[1] for r in rows] or [0.0])
    ru, ru_p = _arr([r[2] for r in rows] or [0.0])
    x0, x0_p = _arr(initial)
    term_p = None
    if terminal is not None:
        t, term_p = _arr([terminal[0][0], terminal[0][1], terminal[1][0], terminal[1][1]])
        keep.append(t)
    empty_step, vertices = ctypes.c_int(), ctypes.c_int()
    r = lib.polytope_feasible_cpp(
        x0_p, int(n), float(dt), float(jmin), float(jmax),
        bounds(a_bounds, 0), bounds(a_bounds, 1), bounds(s_bounds, 0), bounds(s_bounds, 1),
        bounds(v_bounds, 0), bounds(v_bounds, 1),
        steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), rc_p, ru_p, len(rows), term_p,
        2, float(eps), ctypes.byref(empty_step), ctypes.byref(vertices), int(max_vertices or 0))
    if r == 0:
        return False, empty_step.value, vertices.value
    if r == 1:
        return True, None, vertices.value
    return True, None, -max(1, vertices.value)  # unknown
