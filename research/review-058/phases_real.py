"""Exploratory quarter profiles on previously used splits 0,1,2 of 054."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from trajectory_real import DIR, OLD, b, ratio, recover

METHODS = ["lgb", "path", "cat_default"]


def describe(part):
    a = np.abs(part).sum(axis=1)
    m = part.shape[1]
    fields = dict(amp=a/m, rms=np.sqrt(np.einsum("ij,ij->i", part, part)/m),
                  cancel=ratio(np.maximum(a-np.abs(part.sum(axis=1)), 0), a),
                  net=np.abs(part.sum(axis=1)), still=(a <= 1e-14).astype(float))
    if m >= 2:
        dv = np.diff(part, axis=1)
        total = np.abs(dv).sum(axis=1)
        fields.update(rough=ratio(total, a), jump=total/(m-1),
                      rms_jump=np.sqrt(np.einsum("ij,ij->i",dv,dv)/(m-1)),
                      flips=((part[:, 1:]*part[:, :-1]) < 0).mean(axis=1))
    out = {}
    for k, values in fields.items():
        a, b_ = values[:128], values[128:]
        out["train_"+k], out["test_"+k] = a.mean(), b_.mean()
        out["w1_"+k] = wasserstein_distance(a, b_)
    return out


def fit(job):
    task, x, y, r, lengths = job
    i = b.NAMES.index(task)
    tr, te, _ = b.partition(i, r, y)
    order = np.r_[tr, te]
    args = x[tr], y[tr], x[order], b.model_seed(i, r, 0, 3)
    rows = []
    for kind in METHODS:
        v, base, z, err = recover(*args, kind, lengths[kind])
        assert err < 1e-10
        t = v.shape[1]
        m = t//4
        assert m >= 1
        prefix = np.full(len(z), base)
        for j,(start,end) in enumerate([(0,m),(m,t//2),(t//2,t-m),(t-m,t)]):
            part = v[:, start:end]
            margin = prefix + part.sum(axis=1)
            ll = np.logaddexp(0., margin)-y[order]*margin
            prev = np.logaddexp(0., prefix)-y[order]*prefix
            rows.append(dict(task=task, repeat=r, method=kind, quarter=j+1, trees=t,
                             steps=end-start, train_ll=ll[:128].mean(), test_ll=ll[128:].mean(),
                             train_dll=(ll-prev)[:128].mean(), test_dll=(ll-prev)[128:].mean(),
                             **describe(part)))
            prefix = margin
    return rows


def refit(jobs):
    manifest = json.loads((OLD / "manifest.json").read_bytes())
    if b.environment() != manifest["environment"] or b.inputs() != manifest["inputs"]:
        raise ValueError("This numerical check requires the 054 environment")
    for m in b.MODULES.values():
        if not all((m._CACHE / f"{s.uci_id}.csv").is_file() for s in m._SOURCES.values()):
            raise FileNotFoundError("Prepare original offline data caches for 028/033 first")
    choices = pd.read_csv(OLD / "choices.csv")
    chosen = choices[(choices.draw == 0) & (choices.cap == 640) & choices.method.isin(METHODS)]
    lengths = chosen.pivot(index=["task", "repeat"], columns="method", values="param").astype(int)
    tasks = [(name, x, y, r, lengths.loc[name, r].to_dict())
             for _, name, x, y in b.panels() for r in range(3)]
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, result in enumerate(pool.map(fit, tasks), 1):
            rows.extend(result)
            if j % 21 == 0:
                print(j, "splits", flush=True)
    pd.DataFrame(rows).to_csv(DIR/"phases_real.csv", index=False, lineterminator="\n")


def report():
    d = pd.read_csv(DIR/"phases_real.csv")
    keys = ["task","repeat","method"]
    original = pd.read_csv(DIR/"trajectory_real.csv")
    orig = original[(original.repeat < 3) & original.method.isin(METHODS)].set_index(keys).sort_index()
    assert len(d) == 42*3*3*4 and not d.duplicated(keys+["quarter"]).any()
    assert d.train_rough.isna().equals(d.steps < 2)
    last = d[d.quarter == 4].set_index(keys).sort_index()
    pd.testing.assert_index_equal(last.index, orig.index)
    np.testing.assert_array_equal(d.groupby(keys).steps.sum(), orig.trees)
    for split in ["train","test"]:
        delta = abs(last[split+"_ll"]-orig[split+"_ll"])
        print("Maximum",split,"LL discrepancy",delta.max())
        assert delta.max() < 1e-10
        v = (d[split+"_amp"]*d.steps).groupby([d[k] for k in keys]).sum()
        np.testing.assert_allclose(v, orig[split+"_tv"], atol=1e-10, rtol=0)
    mins = d.groupby(["task","repeat"]).trees.transform("min")
    for min_len in [0,8,20]:
        sel = d[mins >= min_len]
        print("Minimum length", min_len, "triplets",len(sel)//12,"tasks",sel.task.nunique())
        names = ["train_amp","test_amp","train_rms","test_rms","train_cancel","test_cancel",
                 "train_dll","test_dll","train_ll","test_ll"]
        if min_len:
            names += ["train_jump","test_jump","train_rough","test_rough","w1_rough",
                      "train_flips","test_flips"]
        a = sel.groupby(["task","method","quarter"])[names].mean()
        print(a.groupby(["method","quarter"]).mean().to_string(float_format="%.6f"))
        changes = a.xs(4,level="quarter")-a.xs(1,level="quarter")
        print("Q4 > Q1, number of tasks")
        print((changes>0).groupby("method").sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.refit:
        refit(args.jobs)
    report()
