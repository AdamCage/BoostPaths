"""One-fit policy screen on the development data. No timing claims."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import data66
import inject69 as inj
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boostpaths.blend_components import term
from boostpaths.pair_screen import Decision, assess
from boostpaths.probepair import RULES, SEARCH, ProbePairBoost

HERE = Path(__file__).resolve().parent
CHOICES = RULES[:4]


def loss(y, z):
    return float((np.logaddexp(0.0, z) - y * z).mean())


class Shared(ProbePairBoost):
    def _anchor(self, x, y, parts):
        self.cv_ = super()._anchor(x, y, parts)
        return self.cv_


def score(task, law, balanced, rep, pair, batch):
    x, y, test, yt, folds, seed = batch
    base = Shared(seed=seed, rule="off").fit(x, y, folds=folds)
    z = base.decision_function(test)
    off = loss(yt, z)
    for search in SEARCH:
        decision = (
            assess(x, y, folds, seed, base.cv_, search)
            if folds
            else Decision(None, (), (), ())
        )
        key = decision.pair
        fit = term(x, y, key) if key is not None else None
        assert (key is None) == (fit is None)
        direction = fit.margin(test) if fit is not None else np.zeros(len(test))
        row = {
            "task": task,
            "law": law,
            "balanced": balanced,
            "repeat": rep,
            "B": len(y),
            "seed": seed,
            "p": x.shape[1],
            "search": search,
            "candidate": int(key is not None),
            "hit": int(key == pair and pair is not None),
            "support": decision.support,
            "score": sum(decision.scores),
            "radius": sum(decision.radii),
            "off": off,
        }
        for rule in RULES[:-1]:
            w = decision.weight(rule)
            row[rule] = loss(yt, z + w * direction)
            row[rule + "_w"] = w
        yield row


def realcases():
    for _, task, rep, b, x, y, tr, te, folds, seed in data66.jobs("pilot", 690101, 2):
        yield (task, "real", -1, rep, None, (x[tr], y[tr], x[te], y[te], folds, seed))


def controlled():
    for task, x in inj.tables():
        for rep in range(2):
            for balanced in (True, False):
                h = inj.make(task, x, rep, 690102, balanced=balanced)
                for law in inj.LAWS:
                    for b in (64, 128):
                        yield (task, law, int(balanced), rep, h.pair, h.split(b, law))


def one(job):
    return list(score(*job))


def aggregate(data):
    keys = ["search", "law"]
    for (search, law), group in data.groupby(keys):
        for b in (0, 64, 128):
            f = group if not b else group[group.B == b]
            for rule in RULES[:-1]:
                a = f.groupby("task")[[rule, "off"]].mean()
                d = a[rule] - a.off
                used = f[rule + "_w"].gt(0)
                yield {
                    "search": search,
                    "law": law,
                    "B": b,
                    "rule": rule,
                    "tasks": len(a),
                    "splits": len(f),
                    "hits": f.hit.sum(),
                    "active": used.sum(),
                    "true_active": f.loc[used, "hit"].sum(),
                    "support": f.support.ge(2).sum(),
                    "off": a.off.mean(),
                    "value": a[rule].mean(),
                    "delta": d.mean(),
                    "wins": (d < -1e-12).sum(),
                    "losses": (d > 1e-12).sum(),
                    "force_delta": (f[rule] - f.force).groupby(f.task).mean().mean(),
                }


def choose(frame):
    d = frame.query("B==0 and rule in @CHOICES").pivot(
        index=["search", "rule"], columns="law", values="delta"
    )
    d["admit"] = d[["noise", "main", "real"]].max(axis=1) <= 0.001
    d["objective"] = d[["weak", "strong", "mixed"]].mean(axis=1)
    return d.sort_values(["admit", "objective"], ascending=[False, True]).reset_index()


def save(f, name, check):
    path = HERE / ("pilot_" + name + ".csv")
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            f,
            check_names=False,
            check_dtype=False,
            check_exact=False,
            atol=1.0e-12,
            rtol=1.0e-12,
        )
    else:
        f.to_csv(path, index=False, float_format="%.16g")


def main(workers, check):
    if check:
        data = pd.read_csv(HERE / "pilot_rows.csv")
    else:
        groups = []
        with threadpool_limits(limits=1), ProcessPoolExecutor(workers) as pool:
            for gen in (realcases, controlled):
                for i, records in enumerate(pool.map(one, gen()), 1):
                    groups.extend(records)
                    if i % 100 == 0:
                        print(gen.__name__, i, flush=True)
        data = pd.DataFrame(groups)
        save(data, "rows", False)
    assert not data.duplicated(
        ["task", "law", "balanced", "repeat", "B", "search"]
    ).any()
    assert len(data) == 2 * (67 * 4 + 18 * 2 * 2 * 5 * 2)
    assert (
        data.groupby(["task", "law", "balanced", "repeat", "B"])
        .off.nunique()
        .eq(1)
        .all()
    )
    summary = pd.DataFrame(aggregate(data))
    save(summary, "summary", check)
    selection = choose(summary)
    save(selection, "selection", check)
    print(selection.round(6).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    main(args.workers, args.check)
