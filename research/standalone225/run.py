"""225. Reconstruct the stand-alone tree on every selected switch row of 222."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

from boostpaths.scale_paths.trajectory import _encode, prepare, predict
from boostpaths.switch_paths.screen import Rule, Sign, build, confirm
from research.joint115 import run as source
from research.switch222 import run as old


OUT = Path("results/225")
ref = old.ref
SCORES = ("risk", "observed", "error", "exact", "approximation", "off", "exact_off")


@lru_cache(maxsize=1)
def archive():
    records = {}
    lines = (old.OUT/"runs.jsonl").read_bytes().splitlines()
    for key, row in zip(old.jobs(), map(json.loads, lines), strict=True):
        if (row["case"], row["seed"], row["model"]) != key:
            raise ValueError(key)
        if key[-1] == "switch":
            if row["kept"] != int(row["info"]["selected"]):
                raise ValueError("Inconsistent inclusion")
            records[key[:2]] = row
    return records


def jobs():
    return [k for k, v in archive().items() if v["kept"]]


def signature():
    if old.signature() != json.loads((old.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 222")
    files = ("research/standalone225/plan.md", "research/standalone225/run.py",
             "results/222/protocol.json", "results/222/runs.jsonl", "research/joint115/run.py",
             "research/truth197/run.py", "research/conditional219/run.py", "research/switch222/run.py",
             "src/boostpaths/scale_paths/trajectory.py", "src/boostpaths/switch_paths/screen.py",
             *(f"src/boostpaths/{p}.py" for p in ("fork_table", "fork_kernel", "contrast_kernel", "partition_table")))
    return dict(order=list(old.CASES), seeds=list(old.SEEDS), profiles=["tree", "switch"],
                metrics=list(SCORES), selected=list(map(list, jobs())), bins=96,
                files={k: source.hash_file(k) for k in files})


def restore(d):
    return Rule(Sign(**d["left"]), Sign(**d["right"]), tuple(d["columns"]), tuple(d["cuts"]), d["orientation"])


def fields(rule):
    return [*rule.columns, rule.left.column, rule.right.column]


def gaps(rule):
    return [*rule.cuts, rule.left.cut, rule.right.cut]


class Tree:
    def __init__(self, path):
        self.path = path
        self.table = path[3][0]

    def decision_function(self, x):
        return predict(self.path, _encode(x, self.path[1]))

    def explain(self, x, reference):
        grid = _encode(x, self.path[1])
        anchor = _encode(reference[None], self.path[1])
        out = np.zeros_like(x)
        self.table.contribute(out, grid, anchor[:, 0], np.arange(x.shape[1]))
        base = predict(self.path, anchor)[0]
        np.testing.assert_allclose(base+out.sum(1), predict(self.path, grid), atol=1e-12, rtol=0.)
        return base, out


def route(x, rule, thresholds):
    signs = np.where(x[:, fields(rule)] > thresholds, 1, -1)
    left = rule.orientation*signs[:, :-2].prod(axis=1) > 0
    positive = np.where(left, rule.left.direction*signs[:, -2], rule.right.direction*signs[:, -1]) > 0
    return 2*left.astype(int) + positive


def fit(job):
    t, s = job
    original = archive()[job]
    info = original["info"]
    data, cols, f = old.old.sample(t, s)
    x, y, z, yt, tr, va, groups = data
    if source.digest(*data, f) != original["data"]:
        raise ValueError("Unpaired design")
    inner, full = prepare(x[tr], 96), prepare(x, 96)
    candidate = restore(info["proposal"])
    valid = _encode(x[va], inner[1])
    check = confirm(candidate, valid, y[va])
    if not check["passed"] or any(info[k] != v for k, v in check.items()):
        raise ValueError("Changed holdout decision")
    vf = predict(build(candidate, inner, y[tr]), valid)
    loss = float(np.mean(np.logaddexp(0., vf)-y[va]*vf))
    if loss != info["loss"] or loss + 1/len(va) >= min(original["original"]):
        raise ValueError("Changed validation loss")
    rule = restore(info["refit"])
    if candidate.transfer(inner[1], full[1]) != rule or set(fields(rule)) != set(cols):
        raise ValueError("Transferred rule or support mismatch")
    before, after, neighbors = [], [], []
    for c, k, j in zip(fields(rule), gaps(candidate), gaps(rule), strict=True):
        prev = float(inner[1][c][k-1])
        cuts = full[1][c].tolist()
        if min(range(len(cuts)), key=lambda i: abs(cuts[i]-prev)) != j-1:
            raise ValueError("Wrong physical threshold")
        before.append(prev)
        after.append(cuts[j-1])
        neighbors.append([cuts[j-2] if j > 1 else None, cuts[j] if j < len(cuts) else None])

    model = Tree(build(rule, full, y))
    train = route(x, rule, after)
    ids = route(z, rule, after)
    total = np.bincount(train, minlength=4)
    ones = np.bincount(train[y == 1], minlength=4)
    logits = np.log((ones+1.)/(total-ones+1.))
    raw = model.decision_function(z)
    np.testing.assert_array_equal(train, model.table.indices(full[0]))
    np.testing.assert_array_equal(ids, model.table.indices(_encode(z, full[1])))
    np.testing.assert_array_equal(logits, model.table.values)
    np.testing.assert_array_equal(logits[ids], raw)
    np.testing.assert_array_equal(logits[train], model.decision_function(x))

    with patch.object(ref, "terms", old.old.terms):
        errors = ref.errors(model, t, cols, s, x, z, raw, f, True)
    p = expit(f)
    bayes = float(np.mean(np.logaddexp(0., f)-p*f))
    if any(v != original[k] for k, v in {**errors, "bayes": bayes}.items() if k in ("game", "noise", "zero", "bayes")):
        raise ValueError("Changed attribution game")
    risk = float(np.mean(np.logaddexp(0., raw)-p*raw))
    observed = float(np.mean(np.logaddexp(0., raw)-yt*raw))

    # Sufficient statistics for a second implementation using binary games only.
    refs, test = x[:ref.REFS], z[:ref.ROWS]
    _, rank = ref.design(test, refs, s)
    endpoints = np.vstack((refs, test))[:, cols]
    thresholds = np.array([after[fields(rule).index(c)] for c in cols])
    game = dict(truth=(endpoints > 0).astype(int).tolist(),
                fitted=(endpoints > thresholds).astype(int).tolist(),
                orders=np.argsort(rank[:, :, cols], axis=-1).tolist())
    counts = []
    for leaf in range(4):
        for logit in np.unique(f):
            take = (f == logit) & (ids == leaf)
            if take.any():
                counts.append([leaf, float(logit), int(take.sum()), int(yt[take].sum())])
    return dict(case=t, seed=s, data=original["data"], pred=source.digest(raw), valid=loss,
                weight=original["weight"], fields=cols.tolist(), before=before, after=after,
                neighbors=neighbors, train=total.tolist(), ones=ones.tolist(), logits=logits.tolist(),
                test=counts, inputs=game, risk=risk, observed=observed, bayes=bayes, **errors)


def tables(rows):
    points, means, effects = [], [], []
    for key, row in zip(jobs(), rows, strict=True):
        t, s = key
        rival = archive()[key]
        if (row["case"], row["seed"]) != key or any(row[k] != rival[k] for k in ("data", "game", "weight", "bayes")):
            raise ValueError(key)
        for m, r in (("tree", row), ("switch", rival)):
            points.append(dict(case=t, seed=s, model=m, **{k: r[k] for k in SCORES}))
    df = pd.DataFrame(points)
    for case in old.CASES:
        frame = df[df.case == case]
        n = len(frame)//2
        means.append(dict(case=case, runs=len(old.SEEDS), selected=n))
        if not n:
            continue
        for metric in SCORES:
            pair = frame.pivot(index="seed", columns="model", values=metric)
            d = pair.tree-pair.switch
            half = ref.student.ppf(.975, n-1)*d.std()/np.sqrt(n)
            effects.append(dict(case=case, metric=metric, n=n, tree=pair.tree.mean(), switch=pair.switch.mean(),
                                delta=d.mean(), low=d.mean()-half, high=d.mean()+half,
                                wins=int((d < -1e-12).sum()), losses=int((d > 1e-12).sum())))
    return dict(means=pd.DataFrame(means), tasks=df, effects=pd.DataFrame(effects))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
