"""Frozen LightGBM objectives and split-priority interventions for 039–041."""
from itertools import product

import numpy as np

from . import expected_priority, lgb_history as lgb, permutation_average, random_priority
from . import temporal_core as c

GRID = tuple(product((.05,.10), ((7,25,5.),(15,10,3.),(31,5,1.))))
LENGTHS = (20,40,60,80,120)


def tune(train, validation, method, seed):
    if method not in ("standard","history","zero"):
        raise ValueError(method)
    transform = np.zeros_like if method == "zero" else None
    fits, candidates = [], []
    for i, (eta,(leaves,minimum,l2)) in enumerate(GRID):
        strength = 0. if method == "standard" else .5
        profile = lgb.Profile(eta, leaves, minimum, l2, 0., 0., strength)
        model = lgb.fit(train.X, train.y, profile, seed, method, transform)
        fits.append(model)
        for t in LENGTHS:
            z = lgb.predict(model, validation.X, t)
            candidates.append(dict(profile=i, trees=t, loss=lgb.loss(validation.y,z), selected=0))
    pick = min(candidates, key=lambda a:a["loss"])
    pick["selected"] = 1
    return fits[pick["profile"]], pick["trees"], candidates


def split_model(train, method, seed):
    args = dict(eta=.1, rounds=64, leaves=8, min_rows=8, n_bins=16,
                lam=0. if method == "standard" else .5, l2=3., seed=seed)
    if method in ("one","avg64"):
        return permutation_average.fit(train.X,train.y,draws=1 if method=="one" else 64, **args)
    if method == "expected":
        return expected_priority.fit(train.X,train.y,k=.5,**args)
    return random_priority.fit(train.X,train.y,mode=method,k=.5,**args)


def interventions(stage, train, validation, seed):
    if stage == 39:
        for method in ("standard","history","zero"):
            yield method, 0, *tune(train, validation, method, seed+10)
    elif stage == 40:
        for method in ("standard","zero","history","one","avg64","gaussian","expected"):
            for j in range(4 if method in ("one","avg64","gaussian") else 1):
                yield method, j, split_model(train, method, seed+10+j), None, []
        yield "lightgbm", 0, c.lightgbm(train.X,train.y,"conservative",seed+10), None, []
    else:
        raise ValueError(stage)
