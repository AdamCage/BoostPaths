"""Known panels only. Nested budgets and external split identifiers."""

import os
import sys
from pathlib import Path

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(ROOT / "src"),
    str(HERE.parent / "pair063"),
    str(HERE.parent / "maxbias"),
]
import numpy as np
import study063 as ss
from sklearn.model_selection import StratifiedKFold


def split(x, y, tr, seed):
    if np.bincount(y[tr].astype(int), minlength=2).min() < 3:
        return []
    return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x[tr], y[tr]))


def pilot():
    for panel, task, r, n, x, y, tr, te, folds, seed in ss.study.jobs("development"):
        assert n == 128
        yield panel, task, r, n, x, y, tr, te, folds, seed
        yield panel, task, r, 64, x, y, tr[:64], te, split(x, y, tr[:64], seed), seed


def cases(batch="development", stream=640901, reps=range(6)):
    seen = set()
    for panel, task, _, n, x, y, *_ in ss.study.jobs(batch):
        if task in seen or n != 128:
            continue
        seen.add(task)
        key = int.from_bytes(task.encode("utf8"), "little")
        for r in reps:
            rng = np.random.default_rng([stream, key, r])
            order = rng.permutation(len(y))
            seed = int(rng.integers(1 << 30))
            for b in (128, 64):
                tr, te = order[:b], order[128:]
                yield (panel, task, r, b, x, y, tr, te, split(x, y, tr, seed), seed)
    assert len(seen) == (42 if batch == "development" else 12)
