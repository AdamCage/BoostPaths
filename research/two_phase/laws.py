"""Fixed synthetic laws for the two-phase study. Training and evaluation RNGs are disjoint."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

SEEDS = dict(pilot=59010, main=59020, sizes=59030, timing=59040, stress=59050)
TASKS = (2, 3, 8, 1)
WORLDS = ("additive", "interaction")
EXTRA = ("wide_add", "wide_pair", "smooth", "mixed", "rare", "copies", "noisy", "null")
GRID = np.r_[0, 1:66:4]


@dataclass(frozen=True)
class Law:
    x: np.ndarray
    target: np.ndarray  # E[Y|X] or class probabilities
    floor: np.ndarray   # irreducible conditional loss
    groups: dict[str, np.ndarray]


def law(x, k, world):
    if world not in WORLDS + EXTRA:
        raise ValueError(world)
    x = x.copy()
    s = np.sign(x)
    a, b = s[:, 0], s[:, 1]
    rare = x[:, 4] > 1.2815515655446004
    if world == "copies":
        x[:, 8:12] = .95*x[:, :4] + np.sqrt(1-.95**2)*x[:, 8:12]
    if world in ("interaction", "copies", "wide_pair"):
        a, b = a*s[:, 2], b*s[:, 3]
    if world == "smooth":
        a, b = x[:, 0], x[:, 1]
    if world == "mixed":
        a, b = (a+s[:, 2]*s[:, 4])/np.sqrt(2), (b+s[:, 3]*s[:, 5])/np.sqrt(2)
    if world == "rare":
        a, b = np.where(rare, a*s[:, 2], a), np.where(rare, b*s[:, 3], b)
    if world == "null":
        a, b = np.zeros(len(x)), np.zeros(len(x))
    f = (a+.6*b)/np.sqrt(1.36)
    if k == 1:
        target = f[:, None]
        floor = np.ones(len(x))
        if world == "noisy":
            target = .75*target
            floor = .75 + .25*2 + .75*.25*f**2
        margin = abs(target[:, 0])
    else:
        angle = np.arange(k)*2*np.pi/k
        z = np.stack((.8*f, -.8*f), axis=1) if k == 2 else (
            a[:, None]*np.cos(angle) + b[:, None]*np.sin(angle))
        target = softmax(z, axis=1)
        if world == "noisy":
            target = .75*target + .25/k
        floor = -(target*np.log(target)).sum(1)
        top = np.sort(target, axis=1)
        margin = top[:, -1]-top[:, -2]
    # Define strata without using fitted models. Equal margins are kept together.
    low = np.round(margin, 9) <= np.median(np.round(margin, 9))
    norm2 = (x*x).sum(1)
    groups = {"weak": low, "strong": ~low, "outer": norm2 > x.shape[1],
              "inner": norm2 <= x.shape[1]}
    if world == "rare":
        groups.update(rare=rare, common=~rare)
    return Law(x, target, floor, groups)


def evaluation(series, k, world):
    n = 1024 if series == "main" else 512
    rng = np.random.default_rng([SEEDS[series], 81])
    x = rng.normal(size=(n, 128 if world.startswith("wide") else 12))
    pattern = rng.permutation(np.arange(n) % 16)
    x[:, :4] = abs(x[:, :4])*(2*((pattern[:, None] >> np.arange(4)) & 1)-1)
    return law(x, k, world)


def draw(series, k, world, n, r):
    rng = np.random.default_rng([SEEDS[series], 19, r])
    x = rng.normal(size=(512, 128 if world.startswith("wide") else 12))
    gen = law(x, k, world)
    if k == 1:
        noise = rng.normal(size=512)
        if world == "noisy":
            y = np.where(rng.random(512) < .25, np.sqrt(2)*rng.normal(size=512),
                         gen.target[:, 0]/.75 + noise)
        else:
            y = gen.target[:, 0]+noise
    else:
        y = (rng.random((512, 1)) > gen.target.cumsum(axis=1)).sum(axis=1).clip(max=k-1)
    return gen.x[:n], y[:n], SEEDS[series]*10000+100*r


def conditional(score, test):
    if score.shape[-1] == 1:
        return (score[..., 0]-test.target[:, 0])**2 + test.floor
    # Finite logits; avoid forming probabilities before the log.
    m = np.max(score, axis=-1)
    return m + np.log(np.exp(score-m[..., None]).sum(-1)) - (score*test.target).sum(-1)


def empirical(score, y):
    if score.shape[-1] == 1:
        return (score[..., 0]-y)**2
    m = score.max(axis=-1)
    return m+np.log(np.exp(score-m[..., None]).sum(-1))-score[..., np.arange(len(y)), y]


def weight(y, k):
    return 1./np.var(y, ddof=1) if k == 1 else 1.
