"""Complementary reference rows for exact single-field Shapley games.

This optional estimator targets the *uniform binary* background. It does
not estimate attributions for an arbitrary empirical distribution.
"""
from numbers import Integral

import numpy as np


def explain_uniform_binary(model, x, *, pairs=2, random_state=None):
    """Average two exact logit games per independent pair of complementary references.

    Every column represents one binary player, with values 0 or 1. The
    model exposes explain(x, reference=z, groups=...) -> scalar, matrix.
    This returns the mean baseline and mean attribution matrix. The
    variance guarantee concerns the matrix, not the scalar baseline.
    """
    x = np.asarray(x)
    if (x.ndim != 2 or not x.size or x.dtype.kind not in "biuf" or
            not np.all((x==0) | (x==1))):
        raise ValueError("Expected a nonempty binary matrix with one field per player")
    if isinstance(pairs, (bool, np.bool_)) or not isinstance(pairs, Integral) or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    rng = np.random.default_rng(random_state)
    groups = np.arange(x.shape[1])
    effects = np.zeros(x.shape, dtype=np.float64)
    intercept = 0.
    for _ in range(int(pairs)):
        ref = rng.integers(2, size=x.shape[1])
        for z in (ref, 1-ref):
            base, phi = model.explain(x, reference=z, groups=groups)
            phi = np.asarray(phi, dtype=np.float64)
            if (np.ndim(base) or phi.shape != x.shape or not np.isfinite(base)
                    or not np.isfinite(phi).all()):
                raise ValueError("Expected a finite scalar baseline and one attribution per field")
            effects += phi
            intercept += float(base)
    return intercept/(2*int(pairs)), effects/(2*int(pairs))
