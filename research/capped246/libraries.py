"""246. Single-threaded numeric controls, retaining the best validation prefix."""

import json

import numpy as np

from research.canopy243 import race
from research.cpu202 import search


LIBS = ("catboost", "lightgbm", "xgboost")
SEED = 246011
SLOTS = (1, 0, 4, 3, 2, 5, 6, 7, 8, 9, 10, 11)


def _positive(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError("Expected a positive integer")
    return int(value)


def proposals(name, n_train):
    """Return twelve distinct configurations in fixed order for the inner training size."""
    n = _positive(n_train)
    configs = [race.proposal(name, n, SEED, i) for i in SLOTS]
    if len({json.dumps(p, sort_keys=True, allow_nan=False) for p in configs}) != 12:
        raise ValueError("Duplicate library configuration")
    return configs


def count(name, native):
    """Count physically retained binary trees, excluding any discarded patience tail."""
    if name == "catboost":
        return int(native.tree_count_)
    if name == "lightgbm":
        return int(native.num_trees())
    if name == "xgboost":
        # All proposals use binary logistic gbtree with one tree per round.
        return int(native.num_boosted_rounds())
    raise ValueError(f"Unknown control {name!r}")


def wrap(name, native):
    """Expose the single selected native model as a raw-margin predictor."""
    if name not in LIBS:
        raise ValueError(f"Unknown control {name!r}")
    return search.Ensemble(name, None, ((native, False),), [1.0])


def train(name, params, x_train, y_train, x_val, y_val, cap):
    """Fit once with patience 50 and return the first minimum's model and full curve.

    The native model itself must represent the chosen prefix. Both the numeric
    prediction wrapper and the tree reader in 244 consume that same object.
    """
    if name not in LIBS:
        raise ValueError(f"Unknown control {name!r}")
    cap = _positive(cap)
    native, curve = search.train(name, params, x_train, y_train, cap, (x_val, y_val), [])
    loss = np.asarray(curve, dtype=np.float64)
    if loss.ndim != 1 or not 1 <= loss.size <= cap or not np.isfinite(loss).all():
        raise ValueError("Invalid validation curve")
    best = int(loss.argmin()) + 1
    if count(name, native) > best:
        if name == "catboost":
            native.shrink(ntree_end=best)
        elif name == "lightgbm":
            native.model_from_string(native.model_to_string(num_iteration=best))
            native.best_iteration = best
        else:
            # Unlike the sklearn wrapper, a native Booster predicts with all trees.
            native = native[:best]
            native.set_param({"nthread": 1})
    kept = count(name, native)
    # LightGBM may report iterations on which it added no new tree.
    if not 1 <= kept <= best or (name != "lightgbm" and kept != best):
        raise ValueError("Unexpected validation prefix length")
    return native, loss.tolist()
