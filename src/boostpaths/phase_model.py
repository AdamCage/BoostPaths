"""Fixed-horizon boosting experiment with explicit control of the previous update.

One tree updates all classes at once. The result is a research trace on train and
query rows; query labels are never arguments of the fitting routine.
"""
from collections.abc import Callable

import numpy as np
from scipy.special import softmax
from sklearn.tree import DecisionTreeRegressor

MODES = ("plain", "shrink", "late", "fast", "push", "early", "even", "inertia",
         "constant", "short", "slow", "damp", "all_memory", "reset")
STEPS = 65


def schedule(mode: str, step: int, switch: int = 33) -> tuple[float, float]:
    """Multipliers of the ordinary negative gradient step and the previous update."""
    if mode not in MODES or not 1 <= step <= STEPS or not 1 <= switch < STEPS:
        raise ValueError("Invalid phase mode, step or switch")
    if mode == "constant":
        return 0., 0.
    if mode == "short":
        # Separate short training, matched to total nominal step size of shrink.
        return ((switch + (STEPS-switch)/3) / switch, 0.) if step <= switch else (0., 0.)
    if step == 1:
        return 1., 0.
    if mode == "even":
        return 1/3, 1/3
    if mode == "all_memory":
        return 1/3, 2/3
    if mode == "slow":
        return .5, 0.
    if step <= switch:
        return {"early": (.2, .4), "fast": (1.25, 0.), "push": (1.25, -.25)}.get(
            mode, (1., 0.)
        )
    if mode == "reset":
        return .2, 0. if step == switch+1 else .4
    if mode in ("late", "fast", "push"):
        return .2, .4
    return {"shrink": (1/3, 0.), "inertia": (1/3, 2/3), "damp": (.2, 0.)}.get(
        mode, (1., 0.)
    )


def fit_path(x, y, xt, k: int, mode: str, seed: int, *, switch: int = 33,
             depth: int = 2, min_leaf: int = 6, rate: float = .08,
             observer: Callable | None = None) -> np.ndarray:
    """Return scores at 0..65 for training rows then xt. k=1 means regression.

    Class indices must be zero based. Known but absent classes remain coordinates
    of the softmax with finite scores. The observer sees only the fitted tree.
    """
    x = np.asarray(x, dtype=np.float32)
    xt = np.asarray(xt, dtype=np.float32)
    y = np.asarray(y)
    if x.ndim != 2 or not len(x) or y.shape != (len(x),) or k < 1:
        raise ValueError("Invalid training dimensions")
    if xt.ndim != 2 or x.shape[1] != xt.shape[1]:
        raise ValueError("Query features do not match training features")
    if not np.isfinite(y).all() or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid response or rate")
    if k > 1:
        if np.any((y < 0) | (y >= k) | (y != y.astype(int))):
            raise ValueError("Labels must be integers in [0,k)")
        target = np.eye(k)[y.astype(int)]
    else:
        target = y.astype(float)[:, None]
    full = np.vstack((x, xt))
    n = len(x)
    path = np.empty((STEPS+1, len(full), k), dtype=np.float64)
    path[0] = 0. if k > 1 else target.mean()
    previous = np.zeros_like(target)
    for t in range(1, STEPS+1):
        a, b = schedule(mode, t, switch)
        if a == b == 0:
            path[t:] = path[t-1]
            break
        score = path[t-1, :n]
        error = target - (softmax(score, axis=1) if k > 1 else score)
        update = a * (rate*k*error) + b*previous
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf,
                                     random_state=int(seed)+t)
        tree.fit(x, update)
        v = tree.predict(full).reshape(-1, k)
        path[t] = path[t-1]+v
        previous = v[:n]
        if observer is not None:
            observer(t, tree)
    return path
