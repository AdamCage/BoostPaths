"""Independently reconstruct the three CSV tables of 226, without fitting."""
from collections import Counter, defaultdict
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_scale import _table
from research.joint115.verify import archive, require, student, table


LAWS = ("silent", "visible", "axis")
STAGES = ("quarter", "last")
ACTIONS = ("next", "pair", "switch", "contrast")
MODELS = ("none", *ACTIONS, "compete")
PAIRS = (*((m, "next") for m in MODELS[2:]), *((m, "none") for m in MODELS[1:]),
         ("switch", "pair"))


def _points(rows):
    # The 31 passed recordings are individual (source, seed) observations.
    # Check membership against the archived gate, including both seeds when
    # a task passed twice. No synthetic row enters this subset.
    previous = {(r["task"], r["seed"]): r["info"]["passed"] for r in archive(223, 216)}
    require(len(previous) == 216 and sum(previous.values()) == 31
            and set(Counter(t for t, _ in previous).values()) == {2}, "223 source pairs")
    expected = {(False, *k) for k in previous} | set(product((True,), LAWS, range(226011, 226043)))
    result = []
    for r in rows:
        t, s, synth = r["task"], r["seed"], r["synth"]
        key = synth, t, s
        require(type(synth) is bool and type(s) is int and key in expected
                and set(r["points"]) == set(STAGES), (key, "226 unexpected or duplicate job"))
        expected.remove(key)
        if synth:
            cases = (t,)
        else:
            require(r["passed"] is previous[t, s], (key, "223 gate membership"))
            cases = ("real", "passed") if r["passed"] else ("real",)
        for stage, point in r["points"].items():
            train, loss = point["train"], point["loss"]
            require(set(train) == set(loss) == set(MODELS)
                    and all(isfinite(x) and x >= 0 for x in (*train.values(), *loss.values())),
                    (key, stage, "226 loss vector"))
            winner = min(ACTIONS, key=train.__getitem__)
            require(winner == point["winner"] and train["compete"] == train[winner]
                    and loss["compete"] == loss[winner], (key, stage, "training choice"))
            for case in cases:
                result.append(dict(case=case, stage=stage, task=t, seed=s, winner=winner, **loss))
    require(not expected and len(result) == 686, "226 incomplete job grid")
    return result


def _summaries(points):
    blocks = defaultdict(list)
    for row in points:
        blocks[row["case"], row["stage"]].append(row)
    choices, means = [], []
    for case, stage in product(("real", "passed", *LAWS), STAGES):
        rows = blocks[case, stage]
        # Counts always use fits, even when the risk analysis uses sources.
        selected = Counter(r["winner"] for r in rows)
        choices.extend(dict(case=case, stage=stage, model=m, wins=selected[m]) for m in ACTIONS)
        if case == "real":
            sources = defaultdict(list)
            for r in rows:
                sources[r["task"]].append(r)
            require(len(sources) == 108 and all(len(v) == 2 for v in sources.values()),
                    (case, stage, "missing two-seed mean"))
            units = [{m: mean(r[m] for r in pair) for m in MODELS} for pair in sources.values()]
        else:
            units = rows
        n = len(units)
        require(n == {"real": 108, "passed": 31}.get(case, 32), (case, stage, n))
        factor = student(n-1, .975)/sqrt(n)
        for left, right in PAIRS:
            d = [v[left]-v[right] for v in units]
            center, radius = mean(d), factor*stdev(d)
            means.append(dict(case=case, stage=stage, model=left, rival=right, n=n,
                              value=mean(v[left] for v in units), baseline=mean(v[right] for v in units),
                              delta=center, low=center-radius, high=center+radius,
                              wins=sum(x < -1e-12 for x in d), losses=sum(x > 1e-12 for x in d)))
    return choices, means


def _means(expected):
    # The published cells have 12 significant digits. Allow a small
    # multiple of the interval radius for independent t-quantile rounding
    # when one of the endpoints is very close to zero.
    key = lambda v: (v["case"], v["stage"], v["model"], v["rival"])
    index = {key(v): v for v in expected}
    require(len(index) == len(expected) == 100, "226 contrast grid")
    for row in table(226, "means", 100):
        k = key(row)
        require(k in index, (k, "226 unknown or duplicate contrast"))
        ref = index.pop(k)
        require(row.keys() == ref.keys(), (k, "226 contrast columns"))
        for field, value in ref.items():
            text = row[field]
            if isinstance(value, float):
                extra = 1e-10*(ref["high"]-ref["low"])/2 if field in ("low", "high") else 0.
                ok = isclose(float(text), value, rel_tol=8e-12, abs_tol=extra+1e-15)
            else:
                ok = text == str(value)
            require(ok, (k, field, text, value))


def audit(rows):
    """Match all 686 points, 40 choice counts and 100 paired summaries."""
    points = _points(rows)
    choices, means = _summaries(points)
    _table(226, "points", "case stage task seed", points)
    _table(226, "choices", "case stage model", choices)
    _means(means)


if __name__ == "__main__":
    audit(archive(226, 312))
    print("226 verified 686 points, 40 choice counts and 100 paired summaries.")
