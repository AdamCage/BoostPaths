"""Source split keys for 066. No external labels are passed to estimators."""

import os
import sys
from pathlib import Path

for env in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA"):
    os.environ[env + "_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "signal066"
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "decision065"), str(HERE)]
import inputs65 as old
import numpy as np
from signal_run import generate


def tables(panel):
    if panel == "external":
        import panel66

        for task, x, y in panel66.panels():
            yield "external", task, x, y
    elif panel == "pilot":
        yield from old.tables("pilot")
    elif panel == "transfer":
        import further64
        import panel65
        import third64

        for task, x, y in [*further64.panels(), *third64.panels()]:
            yield "late64", task, x, y
        for task, x, y in panel65.panels():
            if task not in ("madelon", "climate"):
                yield "late65", task, x, y
    else:
        raise ValueError(panel)


def jobs(which, stream, reps):
    names = set()
    for panel, task, x, y in tables(which):
        assert task not in names and len(x) == len(y) and len(y) > 128
        names.add(task)
        key = int.from_bytes(task.encode("utf8"), "little")
        for r in range(reps):
            rng = np.random.default_rng([stream, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for n in (128, 64):
                tr, te = order[:n], order[128:]
                yield (panel, task, r, n, x, y, tr, te, old.split(x, y, tr, seed), seed)
    assert names and len(names) == {"pilot": 67, "transfer": 39}.get(which, len(names))


def cases(stage):
    if stage == "synthetic":
        for i in range(9000, 9040):
            for b in (128, 64):
                for law in ["xor", "switch", "shift", "step", "linear", "noise"]:
                    yield ("sim", law, i, b)
    else:
        yield from jobs(stage, 660101, 4)


def unpack(j):
    panel, task, r, n = j[:4]
    if panel == "sim":
        x, y, test, yt, seed, folds = generate((r, n, 128, task), stream=630301)
        return x, y, test, yt, folds, seed
    return old.ss.real(j)[1:]


def location(key):
    return OUT / "pilot" / ("_".join(map(str, key[:4])) + ".npz")
