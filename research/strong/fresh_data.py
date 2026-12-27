"""Fresh splits of the known 054 development tasks only. Run at repository root."""
from hashlib import sha256

import numpy as np
from sklearn.model_selection import StratifiedKFold

from boostpaths import label_budget as b


def index_hash(indices):
    return sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def jobs():
    """Yield (series, task, repeat, B, x, y, tr, te, folds, seed) with relative folds."""
    data = b.panels()  # verifies the exact 054 digests before yielding any task
    assert len(data) == 42
    for panel, task, x, y in data:
        i = b.NAMES.index(task)
        assert panel in (28, 33) and np.array_equal(np.unique(y), [0, 1])
        assert np.isfinite(x).all() and len(x) == len(y) > 128
        for r in range(4):
            order = np.random.default_rng([737631, i, r]).permutation(len(y))
            tr, te = order[:128], order[128:]
            folds = []
            if np.bincount(y[tr], minlength=2).min() >= 3:
                cv = StratifiedKFold(3, shuffle=True, random_state=737631000 + 4*i + r)
                folds = list(cv.split(x[tr], y[tr]))
            seed = 1373000000 + 32768*(4*i + r)
            yield "fresh", task, r, 128, x, y, tr, te, folds, seed
