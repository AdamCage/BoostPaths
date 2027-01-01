"""Out-of-group logit offsets from independently fitted Strand dictionaries."""
from numbers import Integral

import numpy as np

from ..offset_paths.encoding import _matrix
from ..strand_paths import atlas


def crossfit(x, y, cats, group, seed):
    """Fit the entire dictionary on each complement and center there by row.

    The caller supplies consecutive component IDs. Each component is held out
    once, including all its rows. No fitted lookup is shared between folds.
    """
    x = _matrix(x)
    y, group = np.asarray(y), np.asarray(group)
    if y.shape != (len(x),) or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary label per row")
    y = y.astype(np.float64, copy=False)
    if group.shape != y.shape or group.dtype.kind not in "iu":
        raise ValueError("Expected one integer group ID per row")
    levels = np.unique(group)
    count = len(levels)
    if not np.array_equal(levels, np.arange(count)):
        raise ValueError("Expected consecutive zero-based group IDs")
    cats = tuple(cats)
    if (any(isinstance(c, bool) or not isinstance(c, Integral) or not 0 <= c < x.shape[1]
            for c in cats) or len(set(cats)) != len(cats)):
        raise ValueError("Expected distinct categorical field indices")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")

    folds = min(5, count)
    fold = np.random.default_rng([int(seed), 265]).permutation(count)[group] % folds
    signal = np.zeros(len(x), dtype=np.float64)
    records = []
    for k in range(folds):
        held = fold == k
        train = ~held
        levels, ids = np.unique(group[train], return_inverse=True)
        labels = y[train]
        fallback = len(levels) < 3 or np.unique(labels).size < 2
        terms, center = 0, 0.
        if not fallback:
            base = x[train]
            model = atlas.train(base, labels, cats, ids.ravel(), policies=("strand",))[0]["strand"]
            terms = len(model.terms)
            center = float(model.predict(base).sum(axis=1).mean())
            signal[held] = model.predict(x[held]).sum(axis=1) - center
        records.append(dict(fold=k, train=len(labels), groups=len(levels), held=int(held.sum()),
                            terms=terms, center=center, fallback=fallback))
    return signal, fold, records
