"""Audit the four-way contrast experiment using Python -BS.

The archived smooth, chain, order and joint controls are from 231. Only the
pure hierarchy is repeated here. Changes to path 3 may change the weights
and the final group correction even on the five unchanged trajectories.
Verifying the actual transitions and logits from raw data requires replay.
"""
from itertools import combinations, product
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, require, student, table
from research.lattice231 import check as prev
from research.lattice231.verify import STAMP as PREVIOUS
from research.reuse223.check import _point
from research.start230.check import _paired


MODES = ("pure", "bridge", "main", "full", "blend")
CONTROLS = ("scaled", "catboost", "lightgbm", "xgboost", "smooth", "chain", "order", "joint")
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")


def _references():
    require(_sha(231) == PREVIOUS, "231 protocol changed")
    order, seeds, originals, controls = prev._registry()
    rows = archive(231, 216)
    prior = prev._points(rows, order, seeds, originals, controls)
    prev._summaries(prior, order)
    # The runner reads controls at the published precision of 231. Their
    # individual scores have already been checked against the paired fits.
    points = {}
    for row in table(231, "tasks", 972):
        t, m = key = row["task"], row["model"]
        if m in CONTROLS:
            points[key] = dict(task=t, model=m, panel=row["panel"],
                               **{k: float(row[k]) for k in METRICS})
    require(points.keys() == set(product(seeds, CONTROLS)), "232 control grid")
    return order, seeds, rows, points


def _registry():
    cfg = _protocol(232)
    paths = {"research/contrast232/run.py", "research/contrast232/plan.md",
             "results/231/manifest.json", "results/231/protocol.json",
             "results/231/runs.jsonl", "results/231/tasks.csv",
             "src/boostpaths/contrast_paths/__init__.py",
             "src/boostpaths/contrast_paths/model.py", "src/boostpaths/contrast_paths/integral.py"}
    require(cfg["files"].keys() == paths, "232 source coverage")
    order, seeds, rows, points = _references()
    design = dict(order=order, cap=768, modes=list(MODES), controls=list(CONTROLS),
                  position=3, depth=6, ridge=3., power=.5, rate=.16, prior=.65)
    require(cfg == dict(**design, files=cfg["files"]), "232 panels, settings or controls")
    return order, seeds, rows, points


def _points(rows, order, seeds, originals, controls):
    records, choices = {}, []
    for src, row in zip(originals, rows, strict=True):
        t, s = key = src["task"], src["seed"]
        require(set(row) == {"task", "seed", "records", "traces"} and (row["task"], row["seed"]) == key
                and set(row["records"]) == set(row["traces"]) == set(MODES), (key, "232 grid"))
        base = src["records"]["pure"]
        require(row["records"]["pure"] == base and row["traces"]["pure"] == src["traces"]["pure"],
                (key, "232 pure record or trace differs from 231"))
        for mode in MODES:
            job = t, s, mode
            r, trace = row["records"][mode], row["traces"][mode]
            prev._record(job, r, base)
            records[job] = r
            # All modes allow four children but generate thresholds one
            # at a time. These are precisely the 231 pure trace constraints.
            require(all(trace[phase]["proposals"] == 0 for phase in ("inner", "full")),
                    (job, "unexpected joint threshold search"))
            try:
                choice = prev._choice((t, s, "pure"), r, trace)
            except ValueError as exc:
                raise ValueError((job, "invalid four-child trace")) from exc
            choices.append(dict(choice, model=mode))
        for a, b in combinations(MODES, 2):
            _paired((*key, a, b), records[t, s, a], records[t, s, b])
    require(len(records) == len(choices) == 1080, "232 fit coverage")
    _table(232, "choices", "task seed model", choices)
    points = dict(controls)
    for panel, tasks in order.items():
        for t, m in product(tasks, MODES):
            points[t, m] = _point([records[t, s, m] for s in seeds[t]], m, panel)
    require(len(points) == 1404 and points.keys() == set(product(seeds, (*CONTROLS, *MODES))),
            "232 task grid")
    _table(232, "tasks", "task model", list(points.values()))
    return points


def _summaries(points, order):
    means, effects = [], {}
    for panel, tasks in {**order, "all": order["develop"]+order["transfer"]}.items():
        n = len(tasks)
        factors = [student(n-1, 1.-.025/tests)/sqrt(n) for tests in (1, 4)]
        for model in (*CONTROLS, *MODES):
            means.append(dict(panel=panel, model=model, **{
                k: mean(points[t, model][k] for t in tasks) for k in METRICS}))
        for metric, rival in product(METRICS, MODES[1:]):
            d = [points[t, "pure"][metric]-points[t, rival][metric] for t in tasks]
            center, sd = mean(d), stdev(d)
            half, adjusted = (factor*sd for factor in factors)
            effects[panel, metric, rival] = dict(
                panel=panel, metric=metric, rival=rival, n=n, delta=center,
                low=center-half, high=center+half, adjlow=center-adjusted, adjhigh=center+adjusted,
                less=sum(x < -1e-12 for x in d), more=sum(x > 1e-12 for x in d))
    require(len(means) == 39 and len(effects) == 72, "232 summary grid")
    _table(232, "means", "panel model", means)
    primary = [effects["all", "logloss", m] for m in MODES[1:]]
    for row in table(232, "effects", len(effects)):
        key = row["panel"], row["metric"], row["rival"]
        require(key in effects, (key, "duplicate or unexpected comparison"))
        expected = effects.pop(key)
        require(row.keys() == expected.keys(), (key, "contrast columns"))
        for k, v in expected.items():
            if type(v) is float:
                # The CSVs have twelve significant digits. Allow for distinct
                # implementations of the t quantiles and cancellation near zero.
                prefix = "adj" if k.startswith("adj") else ""
                width = expected[prefix+"high"]-expected[prefix+"low"] if k != "delta" else 0.
                ok = isclose(float(row[k]), v, abs_tol=1e-10*width+2e-15, rel_tol=8e-12)
            else:
                ok = row[k] == str(v)
            require(ok, (key, k, row[k], v))
    require(not effects, "232 missing contrasts")
    return primary


def check_runs():
    """Verify every 232 job and recompute all four CSVs."""
    order, seeds, originals, controls = _registry()
    points = _points(archive(232, 216), order, seeds, originals, controls)
    results = _summaries(points, order)
    print("232 verified 216 pure replicas, 1080 choices, 1404 task rows, "
          "39 means and 72 paired comparisons with both intervals.")
    for r in results:
        print(f'Pure minus {r["rival"]} across {r["n"]} tasks, log loss {r["delta"]:+.9g} '
              f'[{r["low"]:+.9g}, {r["high"]:+.9g}], '
              f'adjusted [{r["adjlow"]:+.9g}, {r["adjhigh"]:+.9g}]. '
              f'Lower on {r["less"]}, higher on {r["more"]}.')


if __name__ == "__main__":
    check_runs()
