"""110. Independent synthetic binary experiments with known test probabilities."""

import numpy as np


N_TRAIN = 3072
N_TEST = 8192
WIDTH = 12
SEEDS = (110011, 110012, 110013, 110014)

# Explicit stream identifiers keep the draws invariant to registering another task.
_LAWS = {
    "noise": (1, 0),
    "axis": (2, 1),
    "oblique": (3, 2),
    "circle": (4, 2),
    "ring": (5, 2),
    "hyperbola": (6, 2),
    "xor2": (7, 2),
    "xor4": (8, 4),
    "nested_xor": (9, 4),
    "branches": (10, 5),
    "mixture": (11, 5),
}

# For independent uniform magnitudes on [0,1], Pr(U*V <= t) = t*(1-log t).
_PRODUCT_MEDIAN = 0.18668230885083704


def tasks() -> list[str]:
    return list(_LAWS)


def _rng(task, seed, stream):
    if task not in _LAWS:
        raise ValueError(f"Unknown synthetic law: {task}")
    return np.random.Generator(np.random.PCG64([seed, _LAWS[task][0], stream]))


def active_columns(task: str, seed: int) -> tuple[int, ...]:
    """Semantic order (a, b, ...) in this replicate. For diagnostics only."""
    order = _rng(task, seed, 0).permutation(WIDTH)
    return tuple(map(int, order[:_LAWS[task][1]]))


def _probability(task, z):
    """P(Y=1 | X) in semantic column order, before sampling the binary response."""
    if task == "noise":
        return np.full(len(z), .5)
    if task == "axis":
        signal = z[:, 0] > 0
    elif task == "oblique":
        a, b = z.T
        signal = a + .75*b > 0
    elif task in ("circle", "ring"):
        a, b = z.T
        inner = .25 if task == "ring" else 0.
        r2 = a*a + b*b
        signal = (inner <= r2) & (r2 <= inner + 2/np.pi)
    elif task == "hyperbola":
        a, b = z.T
        signal = np.abs(a*b) > _PRODUCT_MEDIAN
    elif task in ("xor2", "xor4"):
        signal = np.logical_xor.reduce(z > 0, axis=1)
    elif task == "nested_xor":
        a, b, c, d = z.T
        gate = (a > 0) ^ (b > 0)
        signal = np.where(gate, c > .5, d > -.5)
    elif task == "branches":
        a, b, c, d, e = z.T
        signal = np.where(a > 0, b*b + c*c <= 1/np.pi, d + e > np.sqrt(2) - 2)
    elif task == "mixture":
        a, b, c, d, e = z.T
        score = a + .6*b + 1.5*c*d + .85*np.sin(np.pi*e)
        return .5 + .4*np.tanh(1.75*score)
    else:
        raise ValueError(f"Unknown synthetic law: {task}")
    return np.where(signal, .9, .1)


def load_split(task: str, seed: int):
    """Return x, y, test, yt, p_test. The last vector is never a predictor."""
    cols = active_columns(task, seed)

    def draw(n, stream):
        x = _rng(task, seed, stream).uniform(-1., 1., size=(n, WIDTH))
        p = _probability(task, x[:, cols])
        y = (_rng(task, seed, stream + 1).random(n) < p).astype(np.int8)
        return x, y, p

    x, y, _ = draw(N_TRAIN, 1)
    test, yt, p_test = draw(N_TEST, 3)
    return x, y, test, yt, p_test
