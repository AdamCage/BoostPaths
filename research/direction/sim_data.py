"""Binary development simulations with nested budgets. See sim_cat_plan.md."""
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

WORLDS = ("null", "linear", "sparse", "interaction", "rare", "duplicates",
          "contrast", "reversal")
BASE = 719031
TEST = 512


def _generator(world, r, stream):
    return np.random.default_rng([BASE, WORLDS.index(world), int(r), stream])


def _law(world, x):
    """Return conditional probabilities and an evaluation-only group mask."""
    g = x[:, 6] > 0.
    s = np.sign(x)
    if world == "null":
        z = np.zeros(len(x))
    elif world == "linear":
        z = 1.3*x[:, 0] + .85*x[:, 1] + .55*x[:, 2]
    elif world == "interaction":
        z = 1.3*s[:, 0]*s[:, 3] + .85*s[:, 1]*s[:, 4] + .55*s[:, 2]*s[:, 5]
    elif world == "rare":
        g = x[:, 6] > 1.2815515655446004
        z = -4.5 + .9*x[:, 0] + g*(3.25 + .8*x[:, 1])
    else:
        z = 1.3*s[:, 0] + .85*s[:, 1] + .55*s[:, 2]
        if world == "contrast":
            z *= np.where(g, 1.8, .15)
        elif world == "reversal":
            z *= np.where(g, 1., -1.)
        elif world not in ("sparse", "duplicates"):
            raise ValueError(world)
    return expit(z), g


def _features(world, r, p, stream):
    x = _generator(world, r, stream).standard_normal((512, 128))
    if world == "duplicates":
        x[:, 8:10] = x[:, :2]
        x[:, 10:12] = .98*x[:, :2] + np.sqrt(1-.98**2)*x[:, 10:12]
    return x[:, :p].copy()


def test_labels(world, r, prob):
    """Optional independent evaluation labels, never passed to any fitter."""
    return (_generator(world, r, 3).random(TEST) < prob).astype(np.int64)


def draw(world, r, B, p):
    """Return x,y,xt,prob,group,folds,seed. Empty folds signal the common fallback."""
    if world not in WORLDS or B not in (64, 128, 256, 512) or p not in (12, 128):
        raise ValueError((world, B, p))
    if not isinstance(r, (int, np.integer)) or r < 0:
        raise ValueError(r)
    x = _features(world, r, p, 0)[:B]
    y = (_generator(world, r, 1).random(B) < _law(world, x)[0]).astype(np.int64)
    xt = _features(world, r, p, 2)
    prob, group = _law(world, xt)
    seed = int(_generator(world, r, 4).integers(0, 2**30))
    folds = []
    if np.bincount(y, minlength=2).min() >= 3:
        split_seed = int(_generator(world, r, 5).integers(0, 2**31))
        folds = list(StratifiedKFold(3, shuffle=True, random_state=split_seed).split(x, y))
    return x, y, xt, prob, group, folds, seed
