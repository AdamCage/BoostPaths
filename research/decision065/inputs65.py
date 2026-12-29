"""Inputs for study 065, no outside labels used to construct training folds."""

import os
import sys
from pathlib import Path

for env in ("OPENBLAS", "MKL", "OMP", "NUMEXPR"):
    os.environ[env + "_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / "decision065"
sys.path[:0] = [str(ROOT / "src"), str(HERE), str(HERE.parent / "auto064")]
import numpy as np
import prefix_budget as prefix_budget
from inputs64 import cases, split
from inputs64 import ss as ss


def tables(which):
    if which == "open":
        import panel65

        for task, x, y in panel65.panels():
            yield "open", task, x, y
        return
    if which not in ("known", "pilot"):
        raise ValueError(which)
    for batch in ("development", "new"):
        for panel, task, _, b, x, y, *_ in cases(batch, reps=[0]):
            if b == 128:
                yield panel, task, x, y
    import public64

    for task, x, y in public64.panels():
        yield "external", task, x, y
    if which == "known":
        import further64
        import third64

        for task, x, y in [*further64.panels(), *third64.panels()]:
            yield "transfer", task, x, y


def jobs(which, stream, reps):
    names = set()
    for panel, task, x, y in tables(which):
        assert task not in names and len(x) == len(y) and len(x) > 128
        names.add(task)
        key = int.from_bytes(task.encode("utf8"), "little")
        for r in range(reps):
            rng = np.random.default_rng([stream, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for n in (128, 64):
                tr, te = order[:n], order[128:]
                yield (panel, task, r, n, x, y, tr, te, split(x, y, tr, seed), seed)
    assert len(names) == {"pilot": 67, "known": 93}.get(which, len(names)) and names
