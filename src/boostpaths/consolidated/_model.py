"""Deployment of the six calibrated trajectories from 262, including ordered validation."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..canopy_paths.kernel import predict
from ..canopy_paths.model import _encode
from ..crest_paths.basis import compile_path
from ..crest_paths.model import clusters
from ..strand_paths.atlas import Key, Readout, train as fit_tables
from ..strand_paths.trees import EntityMap, basis, calibrate
from ..weave_paths.model import WeaveBoost, WeavePath


METHOD = "weave262"
PROFILES = ((256, 50, 0), (768, 50, 0))
BIDIRECTIONAL = True
COMPONENTS = (WeaveBoost, WeavePath, EntityMap, Key, Readout)


def validate(t, v, cats):
    # The historical learner merges identical encoded profiles within a role.
    if clusters(t["x"], t["g"]).max() < 2:
        raise ValueError("At least three training groups after encoding required")
    if v["time"] is None and clusters(v["x"], v["g"]).max() < 1:
        raise ValueError("At least two validation groups after encoding required")


def _forward(model, t, v, cats):
    """Stop only on the earlier period, fit the readout only on the later one."""
    x, y = t["x"], t["y"].astype(float)
    g = clusters(x, t["g"])
    stop, cal = v["stop"], v["cal"]
    a, z = v["x"], v["y"].astype(float)
    tables, _ = fit_tables(x, y, cats, g, (model.policy,))
    # No random-fold target encodings across training dates.
    paths = model._trees(x, y, (), g, a[stop], z[stop])
    nodes, center, design, _ = basis(paths, x, a[cal])
    mu = center[-1]
    mapping = tables[model.policy]
    base = mapping.predict(x).mean(0)
    extra = mapping.predict(a[cal]) - base
    b, w, alpha, stats = calibrate(design, extra, z[cal], mu, v["g"][cal])
    shift = float(mu+b-center@w-base@alpha)
    model.estimators_ = tuple(compile_path(m, vals, w, shift)
                              for m, vals in zip(paths, nodes, strict=True))
    model.n_estimators_ = sum(m.n_estimators_ for m in model.estimators_)
    model.tables_, model.slopes_ = mapping, alpha
    model.classes_, model.n_features_in_ = np.array([0, 1]), x.shape[1]
    model.calibration_ = (dict(fits={model.policy: dict(weights=w.tolist(),
        blocks=alpha.tolist(), b=b, shift=shift, **stats)}),)
    np.testing.assert_allclose(model.decision_function(a[cal]), mu+b+design@w+extra@alpha,
                               atol=1e-9, rtol=0.)
    return model


def train(t, v, cats, seed, rounds, patience, j):
    model = WeaveBoost(n_estimators=rounds, patience=patience, random_state=seed, policy="strand")
    if v["time"] is None:
        model.fit(t["x"], t["y"], eval_set=(v["x"], v["y"]), cats=cats,
                  entities=t["g"], validation_entities=v["g"])
    else:
        _forward(model, t, v, cats)
    # Calibration is already folded into the tree values and table slopes.
    # Retain coefficients for inspection, omit group assignments and training traces.
    model.coefficients_ = tuple(r["fits"][model.policy] for r in model.calibration_)
    for attr in ("validation_fold_", "dictionary_", "calibration_"):
        vars(model).pop(attr, None)
    for path in model.estimators_:
        del path.encoder_.fold_, path.levels_, path.validation_curve_
    return model


def count(model):
    return len(model.estimators_)


def structure(model):
    trees = sum(p.n_estimators_ for p in model.estimators_)
    splits = sum(np.count_nonzero(p.rules_[:, :, 0] >= 0) for p in model.estimators_)
    return dict(trees=int(trees), nodes=int(trees+2*splits), stored_trees=int(trees))


def lookup_bytes(model):
    """Numeric storage of the saved field dictionaries and table terms."""
    def size(value):
        if isinstance(value, np.ndarray):
            return value.nbytes
        if isinstance(value, dict):
            return sum(size(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(size(v) for v in value)
        return 0
    return (sum(size(path.encoder_.levels_) for path in model.estimators_) +
            sum(size((k.specs, k.seen, k.support, term)) for k, term in model.tables_.terms))


def stages(model, x):
    """Advance every unfinished path once. The fitted readout stays fixed throughout."""
    paths = model.estimators_
    bins = [_encode(p.encoder_.transform(x), p.thresholds_) for p in paths]
    raw = [np.full(len(x), p.intercept_) for p in paths]
    extra = (model.tables_.predict(x)*model.slopes_).sum(axis=1)
    yield np.mean(raw, axis=0) + extra
    for i in range(max(p.n_estimators_ for p in paths)):
        for f, inputs, p in zip(raw, bins, paths, strict=True):
            if i < p.n_estimators_:
                f += predict(inputs, 0., p.rules_[i:i+1], p.values_[i:i+1])
        yield np.mean(raw, axis=0) + extra


@lru_cache(maxsize=1)
def warmup():
    rng = np.random.default_rng(411)
    x = rng.standard_normal((160, 5))
    x[:, 2] = np.arange(len(x)) % 20
    y = (x[:, 0]+rng.normal(size=len(x)) > 0).astype(int)
    t = dict(x=x[:120], y=y[:120], g=np.arange(120))
    v = dict(x=x[120:], y=y[120:], g=np.arange(40), time=None)
    train(t, v, (2,), 11, 8, 4, 0).decision_function(x[:8])
