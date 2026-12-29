"""Descriptive counterfactuals retaining the entire accepted Auto ensemble."""

import argparse
from copy import copy

import numpy as np
import pandas as pd
from analysis68 import HERE, SPLIT, compare, load, output, stop
from budget68 import digest, ss

from boostpaths.decision_kernel import paths_local
from boostpaths.pairboost import paths, schedule


def compare_paths(model, x, y, test, z, seed):
    counts = {
        "recorded": model.repeat_count_,
        "swaps": 0,
        "changed": 0,
        "winner": 0,
        "changed_always": 0,
    }
    if not model.active_:
        assert not model.fitted_[2] and model.repeat_count_ == 0
        return z, z, counts
    seed += 24576
    fresh = paths(x, y, seed, "fresh", members=2)
    fixed = np.ones((2, 128), dtype=bool)
    fixed[:, 0] = False
    always = paths_local(x, y, seed, fixed=fixed)
    for m, (p, q) in enumerate(zip(model.fitted_[2], fresh, strict=True)):
        np.testing.assert_array_equal(p.active, q.active)
        edges, extra = schedule(len(p.active), 128, [seed, 63071, m])
        changes = set()
        for t in np.flatnonzero(p.trace[:, 9]):
            assert t > 0 and p.trace[t, 8]
            last = p.splits[t - 1, :2]
            assert not np.any((edges[t] == last).all(1))
            if not np.array_equal(extra[t], last):
                changes.add(t)
        counts["swaps"] += len(changes)
        diff = np.flatnonzero(np.any(p.splits != q.splits, axis=1))
        if len(diff):
            assert diff[0] in changes, (seed, len(p.active), diff[0])
            counts["winner"] = 1
        else:
            np.testing.assert_allclose(p.values, q.values, rtol=0, atol=1e-14)

    def replace(pair):
        candidate = copy(model)
        candidate.fitted_ = (*model.fitted_[:2], pair)
        return candidate.decision_function(test)

    new, all_allowed = replace(fresh), replace(always)
    counts["changed"] = int(np.max(np.abs(new - z)) > 1.0e-12)
    counts["changed_always"] = int(np.max(np.abs(all_allowed - z)) > 1.0e-12)
    assert (
        counts["changed"] <= counts["winner"] <= counts["swaps"] <= counts["recorded"]
    )
    return new, all_allowed, counts


class Diagnostic:
    def __init__(self, meta, test):
        self.row = {k: meta[k] for k in SPLIT}
        self.row.update(
            n=0,
            active=0,
            permits=0,
            recorded=0,
            swaps=0,
            had_record=0,
            had_swap=0,
            winner=0,
            changed=0,
            changed_always=0,
        )
        self.fresh = np.zeros(len(test))
        self.always = np.zeros(len(test))
        self.base = None

    def add(self, model, x, y, test, seed, pred, point):
        self.base = point.copy()
        self.row["n"] += 1
        self.row["active"] += int(model.active_)
        self.row["permits"] += model.permits_
        fresh, always, counts = compare_paths(model, x, y, test, pred, seed)
        self.fresh += fresh
        self.always += always
        self.row["had_record"] += int(counts["recorded"] > 0)
        self.row["had_swap"] += int(counts["swaps"] > 0)
        for k, v in counts.items():
            self.row[k] += v

    def finish(self, yt):
        n = self.row["n"]
        z = self.base
        fresh = self.fresh / n if n else z
        always = self.always / n if n else z
        self.row["digest"] = digest(z)
        self.row["auto"] = ss.study.metrics(yt, z)["loss"]
        for k, value in [("fresh", fresh), ("always", always)]:
            self.row[k] = ss.study.metrics(yt, value)["loss"]
            self.row[k + "_diff"] = int(np.max(np.abs(z - value)) > 1e-12)
        return self.row


def report(check):
    z, _, cap = load("external")
    q = stop(z, "cpu", cap)
    a = q[q.model == "Blend"].set_index(SPLIT)
    df = pd.read_csv(HERE / "external_slots.csv")
    f = df.set_index(SPLIT).reindex(a.index)
    assert len(f) == len(df) == len(a) and f.digest.eq(a.digest).all()
    assert f.n.eq(a.step).all() and f.had_record.eq(a.replays).all()
    np.testing.assert_allclose(f.auto, a.loss, rtol=0, atol=1e-12)
    assert f.swaps.le(f.recorded).all() and f.recorded.le(f.permits).all()
    assert f.changed.le(f.winner).all() and f.winner.le(f.had_swap).all()
    assert f.had_swap.le(f.had_record).all() and f.had_record.le(f.active).all()
    out = []
    for b in (0, 64, 128):
        p = df if not b else df[df.B == b]
        scores = p.groupby("task")[["auto", "fresh", "always"]].mean()
        counts = p.loc[:, "n":"changed_always"].sum().rename({"n": "members"}).to_dict()
        for other in ("fresh", "always"):
            out.append(
                {
                    "other": other,
                    "B": b,
                    **counts,
                    "different": p[other + "_diff"].sum(),
                    "affected": p.loc[p[other + "_diff"] == 1, "task"].nunique(),
                    **compare(scores.auto, scores[other]),
                }
            )
    output(pd.DataFrame(out), "external_slot_summary", check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    report(cli.parse_args().check)
