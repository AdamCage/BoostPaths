"""Independent prefix audit through public path objects, plus outcome-free slot checks."""

import argparse
from dataclasses import replace

import branch69 as study
import numpy as np
import pandas as pd
from branch_core import HERE, HORIZONS
from scipy.special import log_expit
from threadpoolctl import threadpool_limits

from boostpaths.decision_kernel import paths_local
from boostpaths.pairboost import paths, schedule


def risk(target, z):
    return -np.mean(target * log_expit(z) + (1 - target) * log_expit(-z))


def logits(path, n, x):
    short = replace(
        path, splits=path.splits[:n], values=path.values[:n], trace=path.trace[:n]
    )
    return short.predict_parts(x).sum(axis=1)


def independent(events):
    groups = events.groupby(study.ORDER)
    checked = 0
    selections = ["slot", "known", "switched", "displaced", "repeated"]
    for key, sample, truth in study.cases():
        if key[1] != 0:
            continue
        x, y, test, yt, folds, seed = sample
        if not len(folds):
            assert key not in groups.groups
            continue
        fresh = paths(x, y, seed + 24576, "fresh", members=1)[0]
        edges, spare = schedule(len(fresh.active), 128, [seed + 24576, 63071, 0])
        rows = groups.get_group(key)
        for rec in rows.drop_duplicates(selections).itertuples():
            checked += 1
            t = rec.t
            mask = np.zeros((1, 128), bool)
            mask[0, t] = True
            other = paths_local(x, y, seed + 24576, members=1, fixed=mask)[0]
            assert np.array_equal(fresh.splits[:t], other.splits[:t])
            assert np.array_equal(fresh.values[:t], other.values[:t])
            assert np.array_equal(fresh.trace[:t], other.trace[:t, :7])
            a, b = fresh.splits[t - 1, :2]
            k = tuple(fresh.columns()[t - 1])
            assert rec.known == int(k == truth)
            planned = set(map(tuple, edges[t]))
            eligible = b >= 0 and (a, b) not in planned and spare[t, 0] >= 0
            same = eligible and tuple(spare[t]) == (a, b)
            assert same == (rec.slot == "same")
            assert (eligible and not same) == (rec.slot == "different")
            if not eligible or same:
                assert np.array_equal(fresh.splits, other.splits)
                assert np.array_equal(fresh.values, other.values)
            assert rec.switched == int(np.any(fresh.splits[t] != other.splits[t]))
            both = np.vstack((x, test))
            for h in HORIZONS:
                f = logits(fresh, t + h, both)
                r = logits(other, t + h, both)
                n = len(y)
                diff = r[n:] - f[n:]
                observed = [
                    risk(y, r[:n]) - risk(y, f[:n]),
                    risk(yt, r[n:]) - risk(yt, f[n:]),
                    np.linalg.norm(diff) / np.sqrt(len(diff)),
                    np.max(np.abs(diff)),
                ]
                expected = [
                    getattr(rec, name + str(h))
                    for name in ("train", "test", "rms", "max")
                ]
                np.testing.assert_allclose(observed, expected, rtol=0.0, atol=2e-14)
    print(
        f"{checked} windows checked with full Fresh and one-mask paths on all three horizons."
    )


def breakdown(w):
    # Descriptive decomposition added after observing the main results.
    for law, g in w[w.switched == 1].groupby("law"):
        for (r, f), d in g.groupby(["repeated", "displaced"]):
            assert r or f
            yield {
                "law": law,
                "previous_won": r,
                "reserve_won_fresh": f,
                "tasks": d.task.nunique(),
                "slots": len(d),
                "train1": d.train1.mean(),
                "test1": d.test1.mean(),
                "test16": d.test16.mean(),
                "wins16": (d.test16 < -1e-12).sum(),
                "losses16": (d.test16 > 1e-12).sum(),
                "train_worse1": (d.train1 > 1e-12).sum(),
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    events = pd.read_csv(study.EVENTS)
    with threadpool_limits(limits=1):
        independent(events)
    result = pd.DataFrame(breakdown(events))
    file = HERE / "branch_switches.csv"
    if not args.check:
        result.to_csv(file, index=False, mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(file), result, atol=1e-13, rtol=1e-13)
    print("All switch counts and losses match.")
