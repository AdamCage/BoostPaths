"""Frozen scoring cohorts, model paths and four-period diagnostics for 036–041."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import io
import json

import lightgbm as lgb
import numpy as np
from scipy.special import expit, xlogy

from . import temporal_metrics as tm

WORLDS = ("consumer", "business", "proxy")
PROFILES = ("free", "bounded", "conservative")
REPS = 24
PERIODS = ("train", "validation", "test")
OUTCOMES = {36: ("h0",), 37: ("h0", "x05", "x10", "x15", "concept", "prior", "joint"),
            38: ("h0", "x15", "joint"), 39: ("h0", "x10", "x15", "joint"),
            40: ("h0", "x10", "x15", "joint")}
NAMES = ("debt", "utilization", "income", "late", "reserve", "tenure",
         "amount", "channel", "proxy", "noise1", "noise2", "noise3")


@dataclass(frozen=True)
class Cohort:
    X: np.ndarray
    y: np.ndarray
    p: np.ndarray | None = None


def seed_for(stage, world, r):
    return stage*1000000 + WORLDS.index(world)*10000 + r*100


def draw(world, n, seed, dose=0., *, concept=False, prior=False):
    """Common latent draws across X shifts. No date, scenario or label enters X."""
    if world not in WORLDS or (prior and (dose or concept)):
        raise ValueError("Invalid scenario")
    rng = np.random.default_rng(seed)
    size = 4*n if prior else n
    a = rng.normal(size=(size, 12))
    income = a[:, 2] - .24*dose
    debt = .88*a[:, 0] - .30*income + .46*dose
    use = .35*debt + .84*a[:, 1] + .24*dose
    late = (a[:, 3] + .28*debt > 1.28).astype(float)
    reserve = .34*income + a[:, 4] - .24*dose
    tenure = a[:, 5] - .14*dose
    amount = .50*income + .85*a[:, 6] + .44*dose
    channel = (a[:, 7] + .55*dose > .4).astype(float)
    # X includes the original signal even when the channel proxy loses reliability.
    proxy = (.95-.85*dose)*debt + (.32+.4*dose)*a[:, 8]
    X = np.column_stack((debt, use, income, late, reserve, tenure, amount, channel,
                         proxy, a[:, 9:]))
    if world == "consumer":
        logit = -2.52 + .74*debt + .41*use - .32*income + .91*late - .30*reserve + .24*amount
    elif world == "business":
        logit = (-2.72 + .26*debt - .30*tenure + 1.12*late + .88*(use > .6)
                 + 1.36*((amount > .4) & (reserve < -.3)) + .66*channel*(debt > .4))
    else:
        logit = (-2.67 + 1.04*debt - .39*reserve + .95*late + .58*channel
                 + .70*(debt > .7)*(amount > .35))
    if concept:
        logit += .66*channel - .70*debt + .62*amount
    p = expit(logit)
    y = (rng.random(size) < p).astype(np.int8)
    if prior:
        ids = np.flatnonzero((y == 1) | (rng.random(size) < .5))[:n]
        if len(ids) != n:
            raise ValueError("Insufficient prior-shift sample")
        return Cohort(X[ids], y[ids], expit(logit[ids]+np.log(2.)))
    return Cohort(X, y, p)


def simulation(stage, world, r):
    seed = seed_for(stage, world, r)
    blocks = {k: draw(world, n, seed+j) for j, (k, n) in
              enumerate(zip(PERIODS, (1600, 1000, 2000)), 1)}
    for label in OUTCOMES[stage]:
        dose = {"x05": .5, "x10": 1., "x15": 1.5, "joint": 1.5}.get(label, 0.)
        blocks[label] = draw(world, 2400, seed+(5 if label == "prior" else 4),
                             dose, concept=label in ("concept", "joint"), prior=label == "prior")
    return blocks


def lightgbm(X, y, profile, seed):
    if profile not in PROFILES:
        raise ValueError(profile)
    careful = profile == "conservative"
    params = dict(objective="binary", boost_from_average=False, learning_rate=.07,
                  num_leaves=8 if careful else 16, min_data_in_leaf=20 if careful else 5,
                  max_depth=4 if profile == "bounded" else -1, max_bin=63,
                  lambda_l2=8. if careful else 3., min_sum_hessian_in_leaf=1.,
                  feature_fraction=.85, bagging_fraction=.8, bagging_freq=1,
                  seed=seed, feature_fraction_seed=seed, bagging_seed=seed, deterministic=True,
                  num_threads=1, force_col_wise=True, verbosity=-1)
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=80,
                     keep_training_booster=True).free_dataset()


def complexity(increments):
    v = np.asarray(increments, float)
    if v.ndim != 2 or not v.size or not np.isfinite(v).all():
        raise ValueError("Invalid path")
    length = np.abs(v).sum(axis=1)
    net = np.abs(v.sum(axis=1))
    excess = np.maximum(0., length-net)
    energy = np.square(v).sum(axis=1).mean()
    return dict(C=np.square(np.diff(v, axis=1)).sum(axis=1).mean(),
                Cpi=2*(energy-np.square(net).mean()/v.shape[1]),
                energy=energy, A=excess.mean(), relative=excess.sum()/max(length.sum(), 1e-30),
                trees=v.shape[1])


def predict(model, X, rounds=None):
    if isinstance(model, lgb.Booster):
        return model.predict(X, raw_score=True, num_iteration=rounds, num_threads=1)
    return model.margin(X)


def trace(model, X, rounds=None):
    if isinstance(model, lgb.Booster):
        lines = model.model_to_string(num_iteration=rounds).splitlines()
        values = [np.fromstring(line[11:], sep=" ") for line in lines if line.startswith("leaf_value=")]
        idx = model.predict(X, pred_leaf=True, num_threads=1, num_iteration=rounds).reshape(len(X), -1)
        v = np.column_stack([a[b] for a, b in zip(values, idx.T, strict=True)])
        leaves = sum(map(len, values))
    else:
        v = model.trace(X)[1]
        leaves = int((model.features >= 0).sum()+len(model.features))
    np.testing.assert_allclose(v.sum(axis=1), predict(model, X, rounds), rtol=0., atol=1e-10)
    return v, leaves


def score(y, z, p=None):
    out = tm.metrics(y, z)
    if p is not None:
        ideal = -(xlogy(p, p)+xlogy(1.-p, 1.-p)).mean()
        risk = (np.logaddexp(0., z) - p*z).mean()
        out.update(risk=risk, ideal=ideal, excess=risk-ideal)
    return out


def evaluate(model, blocks, rounds=None):
    v, nleaf = trace(model, blocks["train"].X, rounds)
    path = dict(leaves=nleaf, **complexity(v))
    periods = {}
    for key, cohort in blocks.items():
        z = predict(model, cohort.X, rounds) if key != "train" else v.sum(axis=1)
        periods[key] = score(cohort.y, z, cohort.p)
    return path, periods


def differences(periods, horizon):
    tr, va, te, ho = (periods[k] for k in (*PERIODS, horizon))
    out = tm.gaps([a["loss"] for a in (tr, va, te, ho)])
    out.update(optimism=te["loss"]-tr["loss"], absolute=abs(out["future"]),
               auc_drop=te["auc"]-ho["auc"], gini_drop=te["gini"]-ho["gini"],
               brier_change=ho["brier"]-te["brier"],
               bias_change=abs(ho["calibration"])-abs(te["calibration"]))
    if "excess" in te:
        out.update(excess_change=ho["excess"]-te["excess"], risk_change=ho["risk"]-te["risk"])
    return out


def drift_rows(blocks):
    return [dict(period=k, n=len(c.y), events=int(c.y.sum()), **tm.drift(blocks["train"].X, c.X))
            for k, c in blocks.items()]


def encode(obj):
    def scalar(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item))
    return (json.dumps(obj, indent=2, allow_nan=False, default=scalar)+"\n").encode()


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def packed(rows):
    return gzip.compress(csv_bytes(rows), compresslevel=5, mtime=0)


def table(file):
    mode = gzip.open if str(file).endswith(".gz") else open
    with mode(file, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path, binary=False):
    data = Path(path).read_bytes()
    return sha256(data if binary else data.replace(b"\r\n", b"\n")).hexdigest()
