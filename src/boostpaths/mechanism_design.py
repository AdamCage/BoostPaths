"""055. Controlled synthetic designs with known conditional risk."""
import numpy as np
from scipy.special import expit

WORLDS = ("regular", "proxy", "duplicate", "rare")
N, TEST, HISTORIES = 128, 4096, 64
STEPS = (3, 12, 40)
POLICIES = ("standard", "history", "zero", "shuffle")


def sample(world, repeat):
    if world not in WORLDS or not 0 <= repeat < HISTORIES:
        raise ValueError("Invalid 055 case")
    rng = np.random.default_rng(5500000 + repeat)
    x = rng.normal(size=(N + TEST, 8))
    if world in ("duplicate", "proxy"):
        rho = 1. if world == "duplicate" else .95
        x[:, 4:] = rho * x[:, :1] + np.sqrt(1. - rho**2) * x[:, 4:]
    p = expit(1.25 * np.sign(x[:, 0]) + .85 * np.sign(x[:, 1]))
    if world == "rare":
        p = .012 + .16 * (x[:, 0] > .8)
    while True:
        y = (rng.random(N) < p[:N]).astype(np.int32)
        if world != "rare" or y.sum() == 4:
            break
    if y.min() == y.max():
        raise ValueError("Constant outcome")
    return x[:N], y, x[N:], p[N:]


def cuts(train):
    # No held-out rows. Include known zero and .8 among symmetric fixed anchors
    # for every variable, even the irrelevant ones.
    return [[-1.2, -.8, -.4, 0., .4, .8, 1.2] for _ in range(train.shape[1])]
