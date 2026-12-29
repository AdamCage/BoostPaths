"""070. New feature matrices, known conditional risks and nested training sizes."""

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

REGIMES = ("ind", "block", "ordinal", "proxy")
WIDTHS = (12, 24, 48)
LAWS = ("noise", "main", "smooth", "multi", "mixed")
N = 640


def _design(mode, p):
    """Make six independent blocks followed by distractors, then permute columns."""
    rng = np.random.default_rng([700401, mode, p])
    x = rng.standard_normal((N, p))
    latent = rng.standard_normal((N, 6))
    width = WIDTHS.index(p) + 2
    block = x[:, : 6 * width].reshape(N, 6, width)
    if mode in (1, 2):
        rho = 0.65 if mode == 1 else 0.45
        block[:] = np.sqrt(rho) * latent[:, :, None] + np.sqrt(1 - rho) * block
        if mode == 2:
            x = np.digitize(x, [-1.1, -0.35, 0.35, 1.1]).astype(float) - 2
    elif mode == 3:
        block[:, :, 0] = latent
        for j in range(1, width):
            proxy = np.sin(1.7 * latent) if j % 2 else (latent**2 - 1) / np.sqrt(2)
            block[:, :, j] = proxy + 0.4 * block[:, :, j]
    elif mode != 0:
        raise ValueError("Invalid feature regime")
    perm = np.random.default_rng([700402, mode, p]).permutation(p)
    indices = np.argsort(perm)[np.arange(6) * width]
    return np.ascontiguousarray(x[:, perm]), indices


def _logits(x, indices):
    """The generating functions depend only on observed, post-transform features."""
    raw = x[:, indices]
    u = np.tanh(0.9 * raw).T
    g = -0.75 + 1.15 * u[0] - 0.85 * u[1] + 0.8 * u[2] + 0.7 * (u[3] ** 2 - 0.4)
    return {
        "noise": np.full(len(x), -np.log(3.0)),
        "main": g,
        "smooth": 3.4 * u[0] * u[1],
        "multi": (3.4 / np.sqrt(3)) * (u[0] * u[1] - u[2] * u[3] + u[4] * u[5]),
        "mixed": g + 2.4 * u[0] * np.tanh(1.6 * raw[:, 1]),
    }


def cases():
    """Yield (task, law, repeat, B, X_train, y_train, X_test, p_test, folds, seed).

    Only X_train, y_train, folds and seed are training inputs. The probability
    vector is for external evaluation, with no sampled test labels.
    """
    for mode, name in enumerate(REGIMES):
        for p in WIDTHS:
            task = f"{name}{p}"
            x, indices = _design(mode, p)
            scores = _logits(x, indices)
            for repeat in range(2):
                key = [mode, p, repeat]
                order = np.random.default_rng([700403, *key]).permutation(N)
                unif = np.random.default_rng([700404, *key]).random(128)
                seed = int(np.random.default_rng([700405, *key]).integers(1 << 30))
                for law in LAWS:
                    prob = expit(scores[law][order])
                    labels = (unif < prob[:128]).astype(np.int64)
                    for b in (128, 64):
                        train = x[order[:b]]
                        y = labels[:b].copy()
                        folds = []
                        if min(y.sum(), b - y.sum()) >= 3:
                            cv = StratifiedKFold(3, shuffle=True, random_state=seed)
                            folds = list(cv.split(train, y))
                        yield (
                            task,
                            law,
                            repeat,
                            b,
                            train,
                            y,
                            x[order[128:]],
                            prob[128:].copy(),
                            folds,
                            seed,
                        )
