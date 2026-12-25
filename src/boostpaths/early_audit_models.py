"""042. Observe LightGBM's attempts, stored trees and actual training scores."""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit

from . import cohorts, lgb_history as h, temporal_core as c
from . import temporal_real as real, temporal_treatments as t

BUDGET = 120
ATOL = 1e-10
CONSTANT = 1e-12
ARMS = (("standard", 0.), ("history", 0.), ("zero", 0.), ("history", .5), ("zero", .5))
STARTS = ("original", "prior")


def design():
    return ([("sba", i, p) for i in (12, 13) for p in range(6)]
            + [("bank", 3, p) for p in (3, 15)]
            + [(s, i, 0) for s in ("null", "signal") for i in range(24)])


def panel(source, i, profile):
    if source == "bank":
        seed = 24_006_030
        X, y = cohorts.load("bank")
        rows = np.random.default_rng(seed).permutation(len(y))[:1000]
        chunks = np.split(rows, (550, 700, 850))
        blocks = {k: c.Cohort(X[j], y[j])
                  for k, j in zip((*c.PERIODS, "far"), chunks, strict=True)}
        return blocks, h.grid("standard")[profile], seed
    eta, (leaves, minimum, l2) = t.GRID[profile]
    spec = h.Profile(eta, leaves, minimum, l2, 0., 0., 0.)
    if source == "sba":
        return real.cohorts(source, i)[0], spec, real.seed_for(source, i) + 10
    beta = ("null", "signal").index(source)
    seed = 42_000_000 + 10_000 * beta + 100 * i
    blocks = {}
    for j, k in enumerate((*c.PERIODS, "far")):
        rng = np.random.default_rng(seed + j)
        n = 4000 if j == 0 else 2000
        X = rng.normal(size=(n, 8))
        p = expit(-5. + beta * X[:, 0])
        blocks[k] = c.Cohort(X, (rng.random(n) < p).astype(np.int8), p)
    return blocks, spec, seed + 10


@dataclass
class Fit:
    model: lgb.Booster
    offset: float
    lengths: np.ndarray
    weights: list
    observed: list

    def predict(self, X, rounds=BUDGET):
        # Dataset.init_score lives in the training data, not in the model.
        return self.offset + h.predict(self.model, X, rounds)

    def path(self, X):
        """One column per attempted update, even if the booster discarded a tree."""
        ids = self.model.predict(X, pred_leaf=True, num_threads=1).reshape(len(X), -1)
        z = np.stack([w[j] for w, j in zip(self.weights, ids.T, strict=True)])
        np.cumsum(z, axis=0, out=z)
        z += self.offset
        np.testing.assert_allclose(z[-1], self.predict(X), rtol=0., atol=ATOL)
        return z[self.lengths - 1]

    def first_split(self):
        for i, size in enumerate(self.lengths):
            if self.weights[size - 1].size > 1:
                return i + 1
        return 0


def fit(dataset, profile, seed, method, strength, offset, budget=BUDGET):
    native = method == "standard"
    target = "binary" if native else h.objective(
        profile.eta, strength, np.zeros_like if method == "zero" else None)
    params = dict(objective=target, learning_rate=profile.eta,
                  num_leaves=profile.leaves, min_data_in_leaf=profile.minimum,
                  lambda_l1=profile.l1, lambda_l2=profile.l2, min_gain_to_split=profile.gain,
                  min_sum_hessian_in_leaf=.001, boost_from_average=False, max_bin=63,
                  force_col_wise=True, deterministic=True, num_threads=1, seed=seed + 2,
                  verbosity=-1)
    lengths, observed = [], []

    def observe(scores, _):
        # eval_train exposes probabilities for "binary" and logits for custom losses.
        observed.append(logit(scores) if native else scores.copy())
        return []

    def after_attempt(env):
        lengths.append(env.model.num_trees())
        if env.iteration < 2:
            env.model.eval_train(feval=observe)

    booster = lgb.train(params, dataset, num_boost_round=budget,
                        keep_training_booster=True, callbacks=[after_attempt]).free_dataset()
    weights = [np.fromstring(line[11:], sep=" ") for line in booster.model_to_string().splitlines()
               if line.startswith("leaf_value=")]
    if (len(weights) != lengths[-1] or len(lengths) != budget or lengths[0] != 1
            or not np.isin(np.diff(lengths), (0, 1)).all()):
        raise ValueError("Invalid tree counts")
    return Fit(booster, offset, np.array(lengths), weights, observed)


def train(train_block, profile, seed, budget=BUDGET):
    # Reuse the same constructed Dataset, including its feature bins. No fitted
    # booster retains this dataset when we set init_score for the second batch.
    X, y = train_block.X, train_block.y
    data = lgb.Dataset(X, y)
    n = int(y.sum())
    batches = {}
    for start in STARTS:
        offset = 0.
        if start == "prior":
            if n in (0, len(y)):
                break
            offset = float(np.log(n / (len(y) - n)))
            data.set_init_score(np.full(len(y), offset))
        batches[start] = [fit(data, profile, seed, *arm, offset, budget) for arm in ARMS]
    return batches


def scores(block, z):
    y = block.y
    if y.min() != y.max():
        return c.tm.metrics(y, z)
    p = expit(z)
    return dict(loss=h.loss(y, z), auc=None, gini=None, brier=np.square(p - y).mean(),
                calibration=p.mean() - y.mean(), slope=None, rate=y.mean(), predicted=p.mean())


def compare(blocks, batches):
    """Maximum absolute prefix discrepancies over every row, including holdouts."""
    budget = len(batches["original"][0].lengths)
    names = ("native_history", "native_zero", "history_zero", "aligned")
    errors = {start: {name: np.zeros(budget) for name in names} for start in batches}
    for block in blocks.values():
        original = None
        for start, models in batches.items():
            native = models[0].path(block.X)
            if start == "original" and models[0].weights[0].size == 1:
                original = native
            if start == "prior" and original is not None:
                # The original one-leaf tree occupies attempt 1. Compare it to
                # the external initial score, then attempts 2..T to 1..T-1.
                aligned = errors[start]["aligned"]
                aligned[0] = max(aligned[0], np.abs(original[0] - models[0].offset).max())
                aligned[1:] = np.maximum(aligned[1:], np.abs(original[1:] - native[:-1]).max(axis=1))
            history = None
            for idx, m in enumerate(models):
                path = native if idx == 0 else m.path(block.X)
                if block is blocks["train"]:
                    np.testing.assert_allclose(path[:len(m.observed)], m.observed, rtol=0., atol=ATOL)
                if idx in (1, 2):
                    field = names[idx - 1]
                    errors[start][field] = np.maximum(
                        errors[start][field], np.abs(path - native).max(axis=1))
                    if idx == 1:
                        history = path
                    else:
                        errors[start]["history_zero"] = np.maximum(
                            errors[start]["history_zero"], np.abs(path - history).max(axis=1))
    return errors


def root_gain_bound(tr, spec, p):
    """Exploratory upper bound over all raw thresholds before LightGBM binning."""
    n, events = len(tr.y), int(tr.y.sum())

    def gain(size, count):
        return (size * p - count) ** 2 / (size * p * (1. - p) + spec.l2)

    best = -np.inf
    for column in tr.X.T:
        order = np.argsort(column)
        cuts = np.flatnonzero(np.diff(column[order]) > 0) + 1
        cuts = cuts[(cuts >= spec.minimum) & (n - cuts >= spec.minimum)]
        if len(cuts):
            left = np.cumsum(tr.y[order])[cuts - 1]
            best = max(best, np.max(gain(cuts, left) + gain(n - cuts, events - left)))
    return best - gain(n, events)


def measure(job):
    source, i, profile = job
    blocks, spec, seed = panel(*job)
    tr, va = blocks["train"], blocks["validation"]
    batches = train(tr, spec, seed)
    errors = compare(blocks, batches)
    fits, paths, grid, metrics, contenders = [], [], [], [], []
    labels = ("standard", "history", "zero", "history_half", "zero_half")
    fallback = batches["original"][0].weights[0].size == 1
    for start, models in batches.items():
        base = dict(source=source, history=i, profile=profile, start=start)
        bound = root_gain_bound(tr, spec, .5 if start == "original" else tr.y.mean())
        for j in range(BUDGET):
            lengths = {k + "_trees": m.lengths[j] for k, m in zip(labels, models, strict=True)}
            gaps = {k: v[j] for k, v in errors[start].items()}
            if not (start == "prior" and fallback):
                gaps["aligned"] = None
            paths.append(dict(**base, attempt=j + 1, **lengths, **gaps))
        for (method, strength), m in zip(ARMS, models, strict=True):
            who = dict(**base, method=method, strength=strength)
            final = m.predict(tr.X)
            first, second = m.observed
            w = m.weights[0]
            fits.append(dict(**who, seed=seed + 2, n=len(tr.y), events=int(tr.y.sum()),
                             offset=m.offset, raw_gain_bound=bound, first_leaves=len(w),
                             leaf_min=w.min(), leaf_max=w.max(),
                             train1_min=first.min(), train1_max=first.max(),
                             train2_min=second.min(), train2_max=second.max(),
                             first_split=m.first_split(), trees=m.lengths[-1],
                             train_range=np.ptp(final), constant=int(np.ptp(final) <= CONSTANT)))
            for k, b in blocks.items():
                z = final if k == "train" else m.predict(b.X)
                metrics.append(dict(**who, period=k, n=len(b.y), events=int(b.y.sum()),
                                    **scores(b, z)))
            if source not in ("bank", "sba"):
                continue
            candidates = []
            for size in (h.PREFIXES if source == "bank" else t.LENGTHS):
                loss = h.loss(va.y, m.predict(va.X, size))
                candidates.append(dict(**who, requested=size, trees=min(m.lengths[-1], size),
                                       loss=loss, selected=0))
            grid.extend(candidates)
            if source == "sba":
                # Only this profile's best validation prefix can win overall.
                best = min(candidates, key=lambda row: row["loss"])
                size = best["requested"]
                constant = int(np.ptp(m.predict(tr.X, size)) <= CONSTANT)
                for k, b in blocks.items():
                    contenders.append(dict(**who, requested=size, trees=best["trees"],
                                           constant=constant, period=k, n=len(b.y),
                                           events=int(b.y.sum()), **scores(b, m.predict(b.X, size))))
    return fits, paths, grid, metrics, contenders
