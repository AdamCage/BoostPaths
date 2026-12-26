"""Post hoc decomposition of the same natural-search histories by the four true signals.

The four centers average predictions within each fitted model's test signal cells.
They are not averages over retrainings. No extra independent sample is claimed.
"""
import json
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from discovery import TASKS, WORLDS, REPS, N, ROOT, fit, sample, path
import numpy as np
import pandas as pd
from scipy.special import log_softmax


def verify():
    info = json.loads((ROOT / "discovery-checks.json").read_text(encoding="utf-8"))
    for name, digest in info["sha256_LF"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert actual == digest, name
    data = pd.read_csv(path("runs"))
    assert len(data) == info["records"]
    assert (data.short_leaf == 0).all() and (data.empty_leaf == 0).all()
    np.testing.assert_allclose(data.err, data.miss_floor+data.visible_err, atol=1e-14)
    np.testing.assert_allclose(data.err, data.err1+data.err2, atol=1e-14)
    return data[data["head"] == "natural"]


def metrics(s, groups, z, risk):
    z = z[N:]
    mu = np.zeros_like(z)
    for g in range(4):
        mask = groups == g
        assert mask.any() and np.ptp(s.truth[mask], axis=0).max() < 1e-12
        mu[mask] = z[mask].mean(axis=0)
    if s.k == 1:
        center = 1 + np.square(mu-s.truth).mean()
        scatter = np.square(z-mu).mean()
    else:
        lp = log_softmax(mu, axis=1)
        center = -np.sum(s.truth * lp, axis=1).mean()
        scatter = np.sum(np.exp(lp) * (lp-log_softmax(z, axis=1)), axis=1).mean()
    assert abs(risk-center-scatter) < 1e-12
    return center, scatter


def run(job):
    s = sample(job)
    x = s.x[N:]
    bits = [x[:, axes].prod(axis=1) > 0 for axes in s.groups]
    group = 2*bits[0]+bits[1]
    out = []
    for rule in ("f", "p"):
        row, plan, z = fit(s, "natural", rule == "p")
        for weight in ("f", "p"):
            if weight == rule:
                v, scores = row, z
            else:
                v, _, scores = fit(s, "natural", weight == "p", locked=plan)
            center, scatter = metrics(s, group, scores, v["risk"])
            out.append(dict(k=s.k, world=s.world, repeat=s.r, arm=rule+weight,
                            loss=v["risk"], center=center, scatter=scatter,
                            scaled=v["risk"]/s.y.var(ddof=1) if s.k == 1 else v["risk"],
                            absent=int((s.y.sum(axis=0)==0).sum()) if s.k > 1 else 0))
    return out


def main():
    raw = verify()
    jobs = list(product(TASKS, WORLDS, range(REPS)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for result in pool.map(run, jobs, chunksize=4) for r in result]
    df = pd.DataFrame(rows)
    check = df.merge(raw, on=["k", "world", "repeat", "arm"], validate="one_to_one")
    assert len(check) == 4*len(jobs)
    np.testing.assert_allclose(check.loss, check.risk, atol=1.e-13, rtol=0.)
    summary = []
    for (k, world), g in df.groupby(["k", "world"]):
        series = {key: block.set_index("repeat") for key, block in g.groupby("arm")}
        for left, right in [("pp", "ff"), ("fp", "ff"), ("pp", "fp"),
                            ("pf", "ff"), ("pp", "pf")]:
            record = dict(k=k, world=world, left=left, right=right,
                          histories_missing_class=(series[left].absent>0).sum())
            for name in ("loss", "center", "scatter", "scaled"):
                l, r = series[left][name], series[right][name]
                record[name+"_left"] = l.mean()
                record[name+"_right"] = r.mean()
                record[name+"_delta"] = (l-r).mean()
                record[name+"_se"] = (l-r).sem()
            summary.append(record)
    pd.DataFrame(summary).to_csv(path("cells"), index=False, lineterminator="\n")
    print("Verified", len(check), "losses and exact finite-test decompositions.")


if __name__ == "__main__":
    main()
