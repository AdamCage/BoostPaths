"""Vary only validation-row multipliers on the fixed single-mode paths of 128."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from boostpaths.adaptive_table import AdaptiveTableBoost
from boostpaths.adaptive_paths import perturbations
from boostpaths.tail import _prior
from research.blend128 import run as blend
from research.joint115 import run as source

OUT = Path("results/134")
PAIRS = {"paired16":16, "ordinary":0, "paired1":1, "paired4":4, "paired64":64}
IID = ("iid_half", "dirichlet", "multinomial")
ARMS = ("paired16", "ordinary", *IID, "paired1", "paired4", "paired64")
REPLAY = ("raw_hash", "pred_hash", "conditional_hash", "curves_hash", "rounds", "weights",
          "steps", "logloss", "brier", "auc")


def draws(law, n, seed, size=32):
    """Independent replications, each containing exactly n units of mass."""
    rng = np.random.default_rng(seed)
    if law == "iid_half":
        return 1.+perturbations(n, size, seed)[::2]
    if law == "dirichlet":
        return n*rng.dirichlet(np.ones(n), size)
    if law == "multinomial":
        return rng.multinomial(n, np.full(n, 1./n), size).astype(float)
    raise ValueError("Unknown resampling law")


def joint_rows(curves, traces, y, multipliers):
    """Mirror the centered loss arithmetic of adaptive_paths.evidence at T=1."""
    n = len(y)
    lengths = list(map(len, curves))
    if (multipliers.ndim != 2 or multipliers.shape[1] != n or not len(multipliers)
            or not np.isfinite(multipliers).all() or multipliers.min() < 0
            or not np.allclose(multipliers.sum(1), n, rtol=1e-12, atol=1e-12)):
        raise ValueError("Invalid validation weights")
    offsets = multipliers-1.
    blocks = []
    for length, f in zip(lengths, traces, strict=True):
        if f.shape != (length, n):
            raise ValueError("Mismatched prefix matrix")
        blocks.append(offsets @ (np.logaddexp(0., f)-y*f).T)
    logits = np.log(_prior(curves))-n*np.concatenate(curves)-np.concatenate(blocks, axis=1)
    if not np.isfinite(logits).all():
        raise ValueError("Invalid scores")
    return softmax(logits, axis=1)


def median(rows, curves):
    masses = np.split(rows.mean(axis=0), np.cumsum(list(map(len, curves)))[:-1])
    weights = np.array([m.sum() for m in masses])
    conditional = []
    for m, w in zip(masses, weights, strict=True):
        stop = min(len(m), 1+int(np.searchsorted((m/w).cumsum(), .5))) if w else 1
        point = np.zeros(stop)
        point[-1] = 1.
        conditional.append(point)
    return weights/weights.sum(), conditional


def select_median(curves, traces, y, multipliers):
    return median(joint_rows(curves, traces, y, multipliers), curves)


def dispersion(paired, iid):
    """Estimate trace variance of each mean over 32 draws before taking medians."""
    m = (paired[::2]+paired[1::2])/2
    d = (paired[::2]-paired[1::2])/2
    v = m.var(axis=0, ddof=1).sum()
    return dict(paired=float(v/len(m)), independent=float((v+(d*d).sum(axis=1).mean())/len(paired)),
                direct=float(iid.var(axis=0, ddof=1).sum()/len(iid)))


class IndependentControl(AdaptiveTableBoost):
    """Use the same paths and refit procedure with an alternative multiplier law."""
    def __init__(self, *, law, random_state=0, n_estimators=768, patience=50):
        super().__init__(random_state=random_state, n_estimators=n_estimators, patience=patience)
        self.law = law

    def select(self, curves, traces, vy):
        rows = joint_rows(curves, traces, vy, draws(self.law, len(vy), self.random_state))
        if self.law == "iid_half":
            offsets = perturbations(len(vy), 16, self.random_state)
            paired = joint_rows(curves, traces, vy, 1+offsets)
            def path_mass(a):
                blocks = np.split(a, np.cumsum(list(map(len, curves)))[:-1], axis=1)
                return np.column_stack([b.sum(axis=1) for b in blocks])
            self.paired_weights_ = path_mass(paired).mean(axis=0)
            self.dispersion_ = dispersion(path_mass(paired), path_mass(rows))
        return median(rows, curves)


def models(seed, **options):
    return {name: (AdaptiveTableBoost(random_state=seed, pairs=PAIRS[name], **options)
                   if name in PAIRS else IndependentControl(law=name, random_state=seed, **options))
            for name in ARMS}


@lru_cache(maxsize=1)
def baseline():
    rows = list(map(json.loads, (blend.OUT/"runs.jsonl").read_bytes().splitlines()))
    if [(r["panel"], r["task"]) for r in rows] != blend.jobs() or len(rows) != 50:
        raise ValueError("Changed panel")
    return {(r["panel"], r["task"]): (r["data_hash"],
            next(a for a in r["fits"] if a["model"]=="single")) for r in rows}


def signature():
    prior = blend.signature()
    if prior != json.loads((blend.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs to 128")
    settings = AdaptiveTableBoost().get_params()
    if prior["models"]["single"] != settings:
        raise ValueError("Changed public defaults")
    files = ("research/aggregation134/run.py", "research/aggregation134/plan.md",
             "research/joint115/run.py", "src/boostpaths/adaptive_table.py",
             "src/boostpaths/tail.py", "src/boostpaths/tail_tree.py", "src/boostpaths/joint_six.py",
             "src/boostpaths/retention.py", "src/boostpaths/compact.py", "src/boostpaths/compact_six.py",
             "results/128/protocol.json", "results/128/runs.jsonl", "env/regularization/uv.lock")
    return dict(models=list(ARMS), pairs=PAIRS, iid_draws=32, settings=settings,
                files={p:source.hash_file(p) for p in files}, prior=prior)


def fit(job):
    panel, task = job
    ref = blend.history()[0][job]
    seed = ref["seed"]
    with threadpool_limits(limits=1):
        meta, data, _ = blend.PANELS[panel].prepare(task, seed, bool(ref["categorical"]))
        if any(meta[q] != ref[q] for q in blend.first.IDENTITY):
            raise ValueError(("Different data or splits",job))
        x, y, test, yt, tr, val, _, _ = data
        rows = []
        for name, m in blend.shared(models(seed), x, y, tr, val):
            if name == "iid_half":
                np.testing.assert_allclose(m.paired_weights_, rows[0]["weights"], atol=1e-12, rtol=0)
                mc = m.dispersion_
            raw = m.decision_function(test)
            rows.append(dict(model=name, raw_hash=source.digest(raw),
                curves_hash=source.digest(*m.validation_curves_), conditional_hash=source.digest(*m.conditional_),
                rounds=m.rounds_.tolist(), weights=m.weights_.tolist(), steps=int(m.rounds_.sum()),
                **blend.first.previous.metrics(raw, yt)))
        return dict(panel=panel, task=task, seed=seed, n_valid=len(val), fits=rows, mc=mc,
                    data_hash=meta["data_hash"], split_hash=meta["split_hash"])


def check(item, ref, old):
    rows = item["fits"]
    if ([r["model"] for r in rows] != list(ARMS) or item["data_hash"] != old[0]
            or any(item[k]!=ref[k] for k in ("data_hash","split_hash","seed"))):
        raise ValueError("Incorrect comparison")
    for field in REPLAY:
        if rows[0][field] != old[1][field]:
            raise ValueError(("Different from single in 128",item["task"],field))
    for row in rows:
        if (row["curves_hash"] != rows[0]["curves_hash"] or len(row["weights"]) != 6
                or not np.isclose(sum(row["weights"]), 1.) or min(row["weights"]) < 0
                or len(row["rounds"]) != 6 or min(row["rounds"]) < 1
                or row["steps"] != sum(row["rounds"])
                or not np.isfinite([row[k] for k in ("logloss","auc","brier")]).all()):
            raise ValueError(("Changed path or invalid output",item["task"],row["model"]))


def tables(data):
    if [(r["panel"],r["task"]) for r in data] != blend.jobs():
        raise ValueError("Wrong task order")
    rows = []
    for item in data:
        key = item["panel"],item["task"]
        check(item, blend.history()[0][key], baseline()[key])
        target = item["fits"][0]
        for row in item["fits"]:
            delta = row["logloss"]-target["logloss"]
            tv = .5*np.abs(np.subtract(row["weights"], target["weights"])).sum()
            rows.append(dict(panel=key[0],task=key[1],n_valid=item["n_valid"],
                model=row["model"],logloss=row["logloss"],brier=row["brier"],auc=row["auc"],
                delta=delta,win=int(delta < -1e-12),loss=int(delta > 1e-12),steps=row["steps"],
                changed=int(row["rounds"] != target["rounds"]),tv=tv))
    frame = pd.DataFrame(rows)
    def aggregate(by):
        return frame.groupby(by,sort=False,as_index=False).agg(
            n=("task","size"),logloss=("logloss","mean"),delta=("delta","mean"),
            median=("delta","median"),wins=("win","sum"),losses=("loss","sum"),
            brier=("brier","mean"),auc=("auc","mean"),steps=("steps","mean"),
            changed=("changed","mean"),tv=("tv","mean"))
    mc = pd.DataFrame([dict(panel=r["panel"],task=r["task"],**r["mc"]) for r in data])
    return dict(tasks=frame,means=aggregate("model"),panels=aggregate(["panel","model"]),dispersion=mc)


if __name__=="__main__":
    source.run(OUT,signature,blend.jobs,fit,tables)
