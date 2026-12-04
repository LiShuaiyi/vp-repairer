"""ctypes wrapper of ``cpp/interval_prop.cpp``: bit-identical C++ port of
``rejoin_filter.propagate_intervals`` (same interface and result).

The shared library is (re)built with g++ when missing or older than the
source; ``-ffp-contract=off`` keeps every operation as in Python (no fused
multiply-add).  If it cannot be built or loaded, the Python version is used.
"""

import ctypes
import math
import subprocess
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent / "cpp"
_SRC = _DIR / "interval_prop.cpp"
_LIB = _DIR / "build" / "libinterval_prop.so"
_lib = None
_failed = False


def _load():
    global _lib, _failed
    if _lib is not None or _failed:
        return _lib
    try:
        if not _LIB.exists() or _LIB.stat().st_mtime < _SRC.stat().st_mtime:
            _LIB.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-fno-fast-math", "-shared",
                            "-fPIC", "-o", str(_LIB), str(_SRC)], check=True)
        lib = ctypes.CDLL(str(_LIB))
    except (OSError, subprocess.CalledProcessError):
        _failed = True
        return None
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    up = ctypes.POINTER(ctypes.c_ubyte)
    d = ctypes.c_double
    lib.interval_prop.argtypes = [ctypes.c_int, d, d, d, d, d, d, d, d, d, dp, dp, dp, dp, dp, dp, ip, up,
                                  ip, dp, dp, ctypes.c_int, ctypes.c_int, d, dp, dp, dp, dp, dp, dp, ip]
    lib.interval_prop.restype = ctypes.c_int
    _lib = lib
    return lib


def _ptr(a, kind=ctypes.c_double):
    return a.ctypes.data_as(ctypes.POINTER(kind))


def propagate_intervals_cpp(initial, terminal, n, dt, amin, amax, jmin, jmax, vmax,
                            s_bounds, v_bounds, a_lower, coupled, skip_jerk_steps=(), max_sweeps=50,
                            tol=1.0e-6):
    """Same arguments and result as ``rejoin_filter.propagate_intervals``."""
    lib = _load()
    if lib is None:
        from connectback_demo.rejoin_filter import propagate_intervals_py

        return propagate_intervals_py(initial, terminal, n, dt, amin, amax, jmin, jmax, vmax, s_bounds,
                                      v_bounds, a_lower, coupled, skip_jerk_steps, max_sweeps, tol)
    inf = math.inf
    f = np.float64
    sb_lo = np.array([0.0] + [float(s_bounds[k][0]) for k in range(1, n + 1)], dtype=f)
    sb_hi = np.array([0.0] + [float(s_bounds[k][1]) for k in range(1, n + 1)], dtype=f)
    vb_lo = np.array([0.0] + [float(v_bounds[k][0]) for k in range(1, n + 1)], dtype=f)
    vb_hi = np.array([0.0] + [float(v_bounds[k][1]) for k in range(1, n + 1)], dtype=f)
    a_low = np.array([-inf] + [float(a_lower.get(k, -inf)) for k in range(1, n + 1)], dtype=f)
    term = term_has = None
    if terminal is not None:
        vals, has = [], []
        for value in terminal:
            has.append(int(value is not None))
            vals += [float(value[0]), float(value[1])] if value is not None else [0.0, 0.0]
        term, term_has = np.array(vals, dtype=f), np.array(has, dtype=np.int32)
    skip = np.zeros(n + 1, dtype=np.uint8)
    for k in skip_jerk_steps:
        if 0 <= int(k) <= n:
            skip[int(k)] = 1
    rows = [(int(k), float(c), float(ub)) for k, r in coupled.items() for c, ub in r if c > 0.0]
    row_step = np.array([r[0] for r in rows] or [0], dtype=np.int32)
    row_c = np.array([r[1] for r in rows] or [0.0], dtype=f)
    row_ub = np.array([r[2] for r in rows] or [0.0], dtype=f)
    out = [np.empty(n + 1, dtype=f) for _ in range(6)]
    bad = ctypes.c_int()
    ok = lib.interval_prop(
        int(n), float(dt), float(amin), float(amax), float(jmin), float(jmax), float(vmax),
        float(initial[0]), float(initial[1]), float(initial[2]),
        _ptr(sb_lo), _ptr(sb_hi), _ptr(vb_lo), _ptr(vb_hi), _ptr(a_low),
        _ptr(term) if term is not None else None, _ptr(term_has, ctypes.c_int) if term_has is not None else None,
        _ptr(skip, ctypes.c_ubyte), _ptr(row_step, ctypes.c_int), _ptr(row_c), _ptr(row_ub), len(rows),
        int(max_sweeps), float(tol), *[_ptr(a) for a in out], ctypes.byref(bad))
    sL, sU, vL, vU, aL, aU = out
    L = np.array([sL, vL, aL]).T
    U = np.array([sU, vU, aU]).T
    return bool(ok), L, U, (None if ok else bad.value)
