"""Audit 174 and the CatBoost trajectory links to 169/172 with standard Python.

Recompute horizon choices from archived curves and scores from signed triples.
The separately executed model replay validates the underlying prediction hashes.
"""
from hashlib import sha256
from itertools import product
from math import exp, fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev
from struct import pack
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import SIGNS, _csv, _rank
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.joint115.verify import RESULTS, archive, require, student
from research.suite169 import check as suite
from research.horizon172 import check as horizon


ARMS = {"cat1": 1, "cat10": 10}
CATS = (*ARMS, "cat169", "cat172")
OURS = ("calibrated", "surface")
MODELS = (*CATS, *OURS)
RIVALS = [*product(OURS, CATS), *product(ARMS, CATS[2:]), ("cat1", "cat10")]
PROTOCOL = "52e5ab374db8fe2994877435147a6d63d613e2fc4a61ad95801fc19aa75c214d"


def _registry():
    require(sha256((RESULTS / "174/protocol.json").read_bytes()).hexdigest() == PROTOCOL,
            "174 frozen protocol")
    cfg = _protocol(174)
    parent, prior = horizon._registry()
    require(cfg["seeds"] == list(suite.SEEDS) and cfg["order"] == parent["order"]
            and cfg["methods"] == list(MODELS) and cfg["arms"] == ARMS and cfg["cap"] == 768
            and cfg["env"] == parent["env"] and cfg["env"]["packages"]["catboost"] == "1.2.10"
            and cfg["rivals"] == list(map(list, RIVALS)) and cfg["slack"] == .0005, "174 settings")
    return cfg, parent, prior


def _digest(curves):
    result = sha256()
    for c in curves:
        result.update(str(((len(c),), "<f8")).encode())
        result.update(pack(f"<{len(c)}d", *c))
    return result.hexdigest()


def _select(curves, n_valid):
    # The within-path posterior median is unchanged by any normalization.
    rounds, losses = [], []
    for c in curves:
        require(1 <= len(c) <= 768 and all(0 <= z < float("inf") for z in c), "174 curve")
        best = min(c)
        mass = [exp((best-z)*n_valid)/(20+i) for i, z in enumerate(c, 1)]
        half, total = fsum(mass)/2, 0.
        for j, v in enumerate(mass, 1):
            total += v
            if total >= half:
                rounds.append(j)
                losses.append(c[j-1])
                break
    return rounds, losses, weights(losses, .0005)


def _fit(key, r, meta):
    task, seed, name = key
    require(key == (r["task"], r["seed"], r["model"]) and all(r[k] == v for k, v in meta.items())
            and r["geometry"] is None and r["correction"] == {}
            and 0 <= r["auc"] <= 1 and 0 <= r["brier"] <= 1
            and all(isfinite(x) and x >= 0 for x in (r["logloss"], r["cpu"], r["predict"],
                                                      r["explain"]["seconds"])), (key, "174 fit"))
    suite._hashes(r, "curves_hash prefix_hash pred_hash data_hash design_hash split_hash groups_hash", key)
    # Use the shared library validator with the same metrics and no native oracle.
    suite._attribution(dict(r, attribution=dict(r["attribution"], method="catboost")),
                       (task, seed, "catboost"))
    require(r["attribution"]["method"] == name, (key, "174 attribution identity"))
    c = r["curves"]
    require(len(c) == 6 and list(map(len, c)) == r["evaluated"] and _digest(c) == r["curves_hash"]
            and _digest([v[:96] for v in c]) == r["prefix_hash"], (key, "174 curve hash"))
    steps, selected, mixture = _select(c, meta["n_valid"])
    require(steps == r["rounds"] and selected == r["path_losses"]
            and all(0 <= w <= 1 and isclose(w, z, rel_tol=1e-10, abs_tol=1e-14)
                    for w, z in zip(r["weights"], mixture, strict=True)), (key, "174 mixture"))
    expected = [dict(method="Newton", stage="search" if j < 6 else "refit",
                     steps=ARMS[name], requested=n) for j, n in enumerate([768]*6 + steps)]
    require(r["params"] == expected, (key, "174 effective leaf steps"))


def _links(records):
    rows = []
    for t, seed in product(suite.REAL, suite.SEEDS):
        one, ten, a, b = [records[t, seed, m] for m in CATS]
        narrow = b["features"] < 20
        old_curves = [c[:96] for c in (one if narrow else ten)["curves"]]
        steps, losses, probs = _select(old_curves, a["n_valid"])
        require(steps == a["rounds"] and losses == a["path_losses"]
                and all(isclose(w, z, rel_tol=1e-10, abs_tol=1e-14)
                        for w, z in zip(a["weights"], probs, strict=True)), (t, seed, "174 prefix"))
        changes = sum(n < 200 for n in b["rounds"]) if narrow else 0
        row = dict(task=t, seed=seed, narrow=narrow, prefix169=_digest(old_curves) == a["curves_hash"],
                   curves172=_digest(ten["curves"]) == b["curves_hash"],
                   selection172=all(ten[k] == b[k] for k in ("path_losses", "weights", "rounds", "evaluated")),
                   refits_switched=changes, expect_match=not changes,
                   raw_match=ten["attribution"]["raw_hash"] == b["attribution"]["raw_hash"],
                   predictions_match=ten["pred_hash"] == b["pred_hash"],
                   attribution_match=dict(ten["attribution"], method="catboost") == b["attribution"])
        require(row["prefix169"] and row["curves172"] and row["selection172"]
                and (changes or (row["raw_match"] and row["predictions_match"] and row["attribution_match"])),
                (t, seed, "174 matched fits"))
        rows.append(row)
    return rows


def _records():
    cfg, parent, prior = _registry()
    high, low = horizon._records(parent, prior)
    linked = {}
    for t, seed in product(suite.REAL, suite.SEEDS):
        linked[t, seed, "cat169"] = low[t, seed, "catboost"]
        linked[t, seed, "cat172"] = high[t, seed, "catboost"]
        for m in OURS:
            linked[t, seed, m] = high[t, seed, m]
    jobs = [(t, s, m) for i, t in enumerate(cfg["order"]) for s in suite.SEEDS
            for m in (tuple(ARMS) if i % 2 == 0 else tuple(reversed(ARMS)))]
    for key, row in zip(jobs, archive(174, 56), strict=True):
        _fit(key, row, prior["data"][key[0]])
        linked[key] = row
    require(len(linked) == 168, "174 missing comparisons")
    return linked


def _scores(linked):
    scores = {}
    for task, model in product(suite.REAL, MODELS):
        pair = [linked[task, s, model] for s in suite.SEEDS]
        result = suite._pair(*(dict(r, model="catboost" if model in CATS else model) for r in pair))
        cap = 96 if model == "cat169" else 768
        result.update(model=model, at_cap=sum(n == cap for r in pair for n in r["evaluated"]),
                      selected=mean(n for r in pair for n in r["rounds"]),
                      evaluated=mean(n for r in pair for n in r["evaluated"]))
        scores[task, model] = result
    _rank(scores, suite.REAL, MODELS)
    return scores


def _tables(scores):
    panels = {"real": suite.REAL, "narrow": [t for t in suite.REAL if scores[t, "cat10"]["features"] < 20]}
    require(len(panels["narrow"]) == 12, "174 width threshold")
    means, effects, sensitivity = [], [], []
    for panel, tasks in panels.items():
        n = len(tasks)
        for model in MODELS:
            summary = dict(panel=panel, model=model)
            for k in scores[tasks[0], model].keys() - {"task", "model"}:
                vals = [scores[t, model][k] for t in tasks if scores[t, model][k] is not None]
                summary[k] = mean(vals) if vals else None
            means.append(summary)
        for metric, direction in {"logloss": 1, **SIGNS}.items():
            pred = metric == "logloss"
            factor = student(n-1, 1-(.025/3 if pred else .05/9))/sqrt(n)
            for a, b in RIVALS:
                d = {t: direction*(scores[t, a][metric]-scores[t, b][metric]) for t in sorted(tasks)}
                delta, radius = mean(d.values()), stdev(d.values())*factor
                effects.append(dict(panel=panel, model=a, rival=b, metric=metric, delta=delta,
                                    low=delta-radius if pred else None, high=delta+radius,
                                    passed=delta+radius < (0. if pred else .03),
                                    wins=sum(v < -1e-12 for v in d.values()),
                                    losses=sum(v > 1e-12 for v in d.values())))
                if pred:
                    leave = {t: mean(v for k, v in d.items() if k != t) for t in d}
                    sensitivity.append(dict(panel=panel, model=a, rival=b, median=median(d.values()),
                                            min_loo=min(leave.values()), max_loo=max(leave.values()),
                                            most_favorable_to_us=max(leave, key=leave.get),
                                            most_unfavorable_to_us=min(leave, key=leave.get)))
    return means, effects, sensitivity


def check174():
    """Verify all 56 new fits and all paired rows derived from 169/172."""
    linked = _records()
    links = _links(linked)
    scores = _scores(linked)
    means, effects, sensitivity = _tables(scores)
    _csv(174, "linkage", "task seed", links)
    _csv(174, "tasks", "task model", list(scores.values()))
    _csv(174, "means", "panel model", means)
    _csv(174, "effects", "panel metric model rival", effects)
    _csv(174, "sensitivity", "panel model rival", sensitivity)
    total = sum(v["refits_switched"] for v in links)
    unchanged = sum(v["predictions_match"] for v in links)
    print(f"174 verified 56 fits, 336 validation curves and 336 refit settings. "
          f"{total}/168 default refits switched steps in 172. "
          f"{unchanged}/28 test prediction hashes unchanged with 10 steps.")


if __name__ == "__main__":
    check174()
