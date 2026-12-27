"""Development tasks of study 054 only. Run from repository root."""
from hashlib import sha256

import numpy as np
from sklearn.model_selection import StratifiedKFold

from boostpaths import label_budget as b


def index_hash(indices):
    return sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def jobs():
    """Yield (series, task, repeat, B, x, y, tr, te, folds, seed) with relative folds."""
    data = b.panels()  # checks the exact two 054 development data digests
    assert len(data) == 42 and sum(len(y) >= 640 for _, _, _, y in data) == 22
    for series in ("base", "sizes"):
        for panel, task, x, y in data:
            i = b.NAMES.index(task)
            assert panel in (28, 33) and np.array_equal(np.unique(y), [0, 1])
            assert np.isfinite(x).all() and len(x) == len(y)
            if series == "base":
                for r in range(8):
                    tr, te, folds = b.partition(i, r, y)
                    yield series, task, r, 128, x, y, tr, te, folds, b.model_seed(i, r, 0, 0)
            elif len(y) >= 640:
                for r in range(4):
                    order = np.random.default_rng([62410, i, r]).permutation(len(y))
                    te = order[512:]
                    seed = 624100000 + 8192 * 4 * (4*i + r)
                    for B in (64, 128, 256, 512):
                        tr = order[:B]
                        folds = []
                        if np.bincount(y[tr], minlength=2).min() >= 3:
                            cv = StratifiedKFold(3, shuffle=True, random_state=62410000 + 10*i + r)
                            folds = list(cv.split(x[tr], y[tr]))
                        yield series, task, r, B, x, y, tr, te, folds, seed
