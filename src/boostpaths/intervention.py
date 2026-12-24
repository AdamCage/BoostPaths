"""Paired data plans and training for 010/011. No test inputs in model selection."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
import xgboost as xgb

from . import cohorts, trajectory as tr
from .worlds import generate, scenario

PATH_FIELDS = ("A", "B", "C", "D", "energy", "C_rel", "mean_size",
               "zero_high", "large_sparse")
DIAGNOSTICS = ("train_loss", "leaves", *PATH_FIELDS)


@dataclass
class Panel:
    X: np.ndarray
    y: np.ndarray
    high: np.ndarray
    learn: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    labels: np.ndarray
    prob: np.ndarray | None
    seed: int
    grid: list | None = None
    ordinary: object = None
    copies: np.ndarray | None = None


def design(cfg):
    if cfg["id"] == "010":
        return ([(d, r, rate) for d in cfg["synthetic"] for r in range(cfg["synthetic_repeats"])
                 for rate in cfg["noise"]] +
                [(d, r, 0) for d in cfg["datasets"] for r in range(cfg["public_repeats"])])
    return [("credit", r, h) for r in range(cfg["replicates"]) for h in cfg["n_high"]]


def load_panel(cfg, key):
    d, r, level = key
    shifted = cfg["id"] == "011"
    domain = 0 if shifted else (cfg["synthetic"] + cfg["datasets"]).index(d)
    root = np.random.SeedSequence([cfg["seed"], domain, r])
    a, b, c, e, f, random = root.spawn(6)
    train_seed = int(a.generate_state(1)[0])
    query_seed = int(b.generate_state(1)[0])
    seed = int(random.generate_state(1)[0] % np.uint32(2147483647))
    n = cfg["train"]
    if shifted:
        train = generate(d, n, train_seed, n_high=level)
        # Exclude all potentially raised accounts from validation, even in the zero arm.
        largest = generate(d, n, train_seed, n_high=max(cfg["n_high"]))
        valid = np.random.default_rng(c).permutation(np.flatnonzero(largest.amount <= 25))[:cfg["validation"]]
        learn = np.setdiff1d(np.arange(n), valid)
        test = generate(d, cfg["queries"], query_seed, segment="high")
        ordinary = generate(d, cfg["queries"], query_seed)
        return Panel(train.X, train.y, train.amount > 25, learn, valid, test.X, test.y, test.p,
                     seed, [scenario(test, amount) for amount in cfg["amounts"]], ordinary,
                     np.random.default_rng(f).integers(n, size=(cfg["refits"], n)))
    learn = np.arange(n-cfg["validation"])
    valid = np.arange(len(learn), n)
    if d in cfg["datasets"]:
        X, y = cohorts.load(d)
        idx = np.random.default_rng(c).permutation(len(y))
        t, q = idx[:n], idx[n:n+cfg["public_queries"]]
        if len(q) != cfg["public_queries"]:
            raise ValueError("Insufficient independent rows")
        return Panel(X[t], y[t], np.zeros(n, bool), learn, valid, X[q], y[q], None, seed)
    train = generate(d, n, train_seed)
    test = generate(d, cfg["synthetic_queries"], query_seed)
    labels = train.y.copy()
    # Corruption applies only to fit rows. Reserved validation labels stay clean.
    flip = np.random.default_rng(e).permutation(learn)[:int(level*len(learn))]
    labels[flip] = 1-labels[flip]
    return Panel(train.X, labels, np.zeros(n, bool), learn, valid, test.X, test.y, test.p, seed)


def loss(y, logits):
    return float(np.mean(np.logaddexp(0., logits)-np.asarray(y, float)*logits))


def calibration(y, logits):
    p = expit(logits)
    bins = np.minimum((10*p).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=p-y)).sum()/len(p))


def fit(cfg, method, trial, X, y, high, seed):
    profile = cfg["profiles"][trial]
    lam = cfg["strengths"][method][profile["level"]]
    params = {name: profile[name] for name in ("eta", "l2", "l1", "rounds")}
    if method in ("xgb", "dart"):
        args = dict(objective="binary:logistic", booster="gbtree",
                    max_depth=cfg["depth"], eta=params["eta"], base_score=.5, subsample=1.,
                    reg_alpha=params["l1"], reg_lambda=params["l2"], min_child_weight=1.,
                    tree_method="hist", max_bin=cfg["n_bins"], nthread=1, seed=int(seed))
        if method == "dart":
            args.update(rate_drop=lam, skip_drop=0., sample_type="uniform", normalize_type="tree")
        return xgb.train(args, xgb.DMatrix(X, label=y, nthread=1), num_boost_round=params["rounds"])
    return tr.fit(X, y, mode=method, lam=lam, depth=cfg["depth"], n_bins=cfg["n_bins"],
                  min_rows=cfg["min_rows"], high=high, **params)


def predict(model, X):
    if isinstance(model, tr.Booster):
        return model.margin(X)
    return model.predict(xgb.DMatrix(X, nthread=1), output_margin=True, training=False,
                         iteration_range=(0, model.num_boosted_rounds())).astype(float)


def select(cfg, method, X, y, high, learn, valid, seed):
    # Raw held-out labels are used only for validation loss.
    rows = []
    for trial in range(len(cfg["profiles"])):
        model = fit(cfg, method, trial, X[learn], y[learn], high[learn], seed)
        rows.append(predict(model, X[valid]))
    scores = [loss(y[valid], pred) for pred in rows]
    return int(np.argmin(scores)), np.stack(rows)


def diagnostics(model, data):
    ids, inc = model.trace(data.test)
    train_id, tr_inc = model.trace(data.X)
    span = model.features.shape[1]
    add = np.arange(len(model.features))*span
    train_id = train_id+add
    size = len(add)*span
    n = np.bincount(train_id.ravel(), minlength=size)[ids+add]
    k = np.bincount(train_id[data.high].ravel(), minlength=size)[ids+add]
    sq = np.diff(inc, axis=1)**2
    energy = (inc**2).sum(axis=1)
    terms = [abs(inc).sum(axis=1)-abs(inc.sum(axis=1)),
             np.maximum(0., -inc[:, :-1]*inc[:, 1:]).sum(axis=1), sq.sum(axis=1),
             (sq/np.sqrt(1+n[:, 1:])).sum(axis=1), energy,
             np.divide(sq.sum(axis=1), energy, out=np.zeros_like(energy), where=energy>0),
             n.mean(axis=1), (k == 0).mean(axis=1), ((n >= 100) & (k <= 1)).mean(axis=1)]
    # For a binary tree, each internal node adds exactly one terminal node.
    return np.array([loss(data.y, tr_inc.sum(axis=1)), len(add)+(model.features >= 0).sum(),
                     *[v.mean() for v in terms]])


def compute(cfg, key):
    data = load_panel(cfg, key)
    X, y, flag = data.X, data.y, data.high
    joined = [data.test]
    if data.grid is not None:
        joined.extend(s.X for s in data.grid)
        joined.append(data.ordinary.X)
    query = np.vstack(joined)
    cache = {k: [] for k in ("validation", "predictions", "details", "matched")}
    if data.copies is not None:
        cache["refits"] = []
    chosen = {}
    for method in cfg["methods"]:
        trial, valid = select(cfg, method, X, y, flag, data.learn, data.valid, data.seed)
        chosen[method] = trial
        cache["validation"].append(valid)
        model = fit(cfg, method, trial, X, y, flag, data.seed)
        pred = predict(model, query).reshape(len(joined), -1)
        cache["predictions"].append(pred)
        if method in tr.MODES:
            cache["details"].append(diagnostics(model, data))
        # Secondary sensitivity: hold all ordinary hyperparameters fixed to standard.
        if trial == chosen["standard"]:
            same = pred[0]
        else:
            fixed = fit(cfg, method, chosen["standard"], X, y, flag, data.seed)
            same = predict(fixed, data.test)
        cache["matched"].append(same)
        if data.copies is not None:
            repeats = []
            for i, rows in enumerate(data.copies):
                again = fit(cfg, method, trial, X[rows], y[rows], flag[rows],
                            (data.seed+i+1) % (2**31))
                repeats.append(predict(again, data.test))
            cache["refits"].append(np.stack(repeats))
    return {k: np.stack(v) for k, v in cache.items()}
