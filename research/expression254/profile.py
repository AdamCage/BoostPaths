"""254. Run each width and method in a fresh warmed Python process."""
import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


MODES = ("axis-local", "local-4")
WIDTHS = (8, 128, 512)
N = 1200


def memory():
    """Return cumulative peak and current working set in bytes on Windows."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("remaining", ctypes.c_size_t * 6),
            ]

        info = Counters()
        info.cb = ctypes.sizeof(info)
        read = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        read.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        read.restype = wintypes.BOOL
        if not read(wintypes.HANDLE(-1), ctypes.byref(info), info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(info.PeakWorkingSetSize), int(info.WorkingSetSize)
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss) * (1 if sys.platform == "darwin" else 1024), None


def job(mode, p):
    import numpy as np
    from boostpaths.expression_paths import ExpressionBoost

    warm = np.random.default_rng(25401).normal(size=(192, 8))
    for kind in MODES:
        check = ExpressionBoost(mode=kind, n_estimators=2, max_depth=3, seed=254)
        check.fit(warm, (warm[:, 0] > warm[:, 1]).astype(int)).decision_function(warm)
    if not p:
        return None  # Populate the Numba disk cache in a disposable process.

    # Identical first p columns across widths, independent stream for label noise.
    x = np.empty((N, p))
    rng = np.random.default_rng(25402)
    for j in range(p):
        x[:, j] = rng.normal(size=N)
    y = (x[:, 0] * x[:, 1] > .25) ^ (np.random.default_rng(25403).random(N) < .15)
    model = ExpressionBoost(mode=mode, seed=254, learning_rate=.1, max_depth=6, n_estimators=12)
    gc.collect()
    before_peak, before = memory()
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    model.fit(x, y)
    elapsed = time.process_time_ns() - cpu
    duration = time.perf_counter_ns() - wall
    peak, after = memory()
    raw = model.decision_function(x)
    if not np.isfinite(raw).all() or model.best_iteration != 12 or peak < before_peak:
        raise ArithmeticError("Invalid scale profile")
    return dict(mode=mode, n=N, p=p, cpu_ns=elapsed, wall_ns=duration,
                before_peak_bytes=before_peak, peak_bytes=peak,
                working_before_bytes=before, working_after_bytes=after,
                trees=model.best_iteration, nodes=len(model.trees_),
                sha256=hashlib.sha256(raw.astype("<f8").tobytes()).hexdigest())


def run(mode, p):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    cmd = [sys.executable, "-m", "research.expression254.profile", "--case", mode, str(p)]
    return json.loads(subprocess.check_output(cmd, env=env))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--case", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        print(json.dumps(job(args.case[0], int(args.case[1]))))
        return
    if args.out.exists():
        raise FileExistsError(args.out)
    run(MODES[0], 0)
    rows = []
    for p in WIDTHS:
        for mode in MODES:
            row = run(mode, p)
            print(mode, p, row["cpu_ns"] / 1e9, row["peak_bytes"], flush=True)
            rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(rows, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
