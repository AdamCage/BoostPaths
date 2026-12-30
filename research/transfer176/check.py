"""Reconstruct study 176 and cross-check controls with study 143, offline.

This standard-library audit verifies saved hashes and statistics. The original
predictions, validation curves and masked rows require the separate replay.
"""
from itertools import product
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.anchor175 import check as ladder
from research.confirm143 import check_bench as old
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.joint115.verify import archive, close, require, student, table
from research.suite169 import check as suite


PROTOCOL = "3869d583539708ae6f2c7671e6d55df4bb26c2f2c3248be7c33417868a21c902"
MODELS = ("ladder", *old.MODELS)
METRICS = (*old.PRED, "cpu", *old.SIGNS)


def _registry():
    require(old._sha(176) == PROTOCOL, "176 changed registration")
    current, previous = _protocol(176), old._json(143)
    # Verify both the six-path profile and its transitive code dependencies.
    parent, _ = ladder.horizon._registry()
    source = ladder._registry(173, parent)
    require(current["order"] == sorted(previous["tasks"], key=lambda t: -previous["rows"][t])
            and len(current["order"]) == 34 and current["models"] == list(MODELS)
            and current["outers"] == previous["seeds"] == list(old.OUTERS)
            and current["env"] == previous["environment"]
            and current["params"] == {"profile": "ladder", "random_state": 0, "n_estimators": 768}
            and current["params"]["n_estimators"] == source["cap"] == previous["defaults"]["n_estimators"]
            and previous["defaults"]["repeats"] == 3, "176 transfer contract")
    return current, previous


def _check_components(row, key, meta, controls):
    seed = key[2]
    require(len(row["components"]) == 3, (key, "repetition count"))
    for i, unit in enumerate(row["components"]):
        expected_seed = seed + 1000*i
        stamp = meta["splits"][str(expected_seed)]
        require(unit["seed"] == expected_seed and unit["split_hash"] == stamp
                and all(r["components"][i]["split_hash"] == stamp for r in controls)
                and all(len(unit[k]) == 6 for k in ("path_losses", "weights", "evaluated", "rounds"))
                and all(0 <= z < float("inf") for z in unit["path_losses"]), (key, i, "inner split"))
        suite._hashes(unit, "split_hash curves_hash raw_hash", (key, i))
        close(sum(unit["weights"]), 1.)
        for j, target in enumerate(weights(unit["path_losses"], .0005)):
            n, stop, w = unit["rounds"][j], unit["evaluated"][j], unit["weights"][j]
            require(type(n) is type(stop) is int and 1 <= n <= stop <= 768 and stop >= 51
                    and 0 <= w <= 1 and isclose(w, target, rel_tol=1e-10, abs_tol=1e-14),
                    (key, i, j, "path length or entropy weight"))


def _records(cfg, previous):
    rows = old._records(143)
    for (task, outer, seed, method), r in rows.items():
        suite._attribution(dict(r, attribution=r["explain"]), (task, seed, method))
    jobs = ((t, outer, s, "ladder") for t, outer in product(cfg["order"], old.OUTERS)
            for s in (outer, outer+3))
    for key, row in zip(jobs, archive(176, 204), strict=True):
        task, outer, seed, method = key
        meta = previous["splits"][task][str(outer)]
        controls = [rows[task, outer, seed, m] for m in old.MODELS]
        require(key == tuple(row[k] for k in ("task", "outer", "seed", "model")) and key not in rows
                and all(row[k] == meta[k] == controls[0][k] for k in meta.keys()-{"splits", "counts"})
                and 0 <= row["logloss"] < float("inf") and 0 <= row["cpu"] < float("inf")
                and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1, (key, "outer split or score"))
        suite._hashes(row, "rows_hash native_hash data_hash design_hash groups_hash pred_hash", key)
        _check_components(row, key, meta, controls)
        suite._attribution(row, (task, seed, method))
        for unit in ("groups", "columns"):
            require(row["attribution"]["oracle"][unit]["changed"]
                    == controls[0]["explain"]["oracle"][unit]["changed"], (key, unit, "coalition design"))
        rows[key] = dict(row, explain=row["attribution"])
    require(len(rows) == 1020, "176 panel size")
    return rows


def _pair(a, b):
    # All rows count, including zero explanations and incomplete triples.
    first, second = a["explain"], b["explain"]
    n, g = a["n"], a["groups"]
    require(n == b["n"] == 32 and g == b["groups"] and a["seed"]+3 == b["seed"]
            and a["design_hash"] == b["design_hash"], "176 explanation pair")
    point = {k: (a[k]+b[k])/2 for k in (*old.PRED, "cpu")}
    point.update(fraction90=(first["size_sum"]+second["size_sum"])/(2*n*g),
                 top3=sum(old._hits(first["top"], second["top"]))/(3*n),
                 mask_win=(first["mask_points"]+second["mask_points"])/(256*n))
    return point


def _compare_controls(name, keys, expected):
    def index(r):
        return tuple(r[k] for k in keys.split())

    controls = {index(r): r for r in expected if r["model"] != "ladder"}
    for row in table(143, name, len(controls)):
        point = controls.pop(index(row))
        for field in METRICS:
            require(isclose(float(row[field]), point[field], rel_tol=1e-12, abs_tol=1e-15),
                    ("143 reused control", name, index(row), field))
    require(not controls, ("143 incomplete controls", name))


def _effects(tasks, points):
    output = []
    for metric, direction in {"logloss": 1, **old.SIGNS}.items():
        pred = metric == "logloss"
        q = student(len(tasks)-1, 1-(.025/3 if pred else .05/9)) / sqrt(len(tasks))
        for rival in old.MODELS:
            d = [direction * (points[t, "ladder"][metric]-points[t, rival][metric]) for t in tasks]
            delta, width = mean(d), q*stdev(d)
            output.append(dict(panel="small", model="ladder", metric=metric, rival=rival,
                               delta=delta, low=delta-width if pred else None, high=delta+width,
                               passed=delta+width < (0. if pred else .03),
                               wins=sum(z < -1e-12 for z in d), losses=sum(z > 1e-12 for z in d)))
    return output


def check176():
    """Verify all 612 new component fits and four summaries against both journals."""
    cfg, previous = _registry()
    rows = _records(cfg, previous)
    tasks = previous["tasks"]
    splits, points = [], {}
    for task, model in product(tasks, MODELS):
        current = []
        for outer in old.OUTERS:
            score = _pair(rows[task, outer, outer, model], rows[task, outer, outer+3, model])
            current.append(score)
            splits.append(dict(task=task, outer=str(outer), model=model, **score))
        points[task, model] = dict(task=task, model=model,
                                  **{k: mean(r[k] for r in current) for k in METRICS})
    old._rank(points, tasks, MODELS)
    means = [dict(model=m, **{k: mean(points[t, m][k] for t in tasks) for k in (*METRICS, "rank")})
             for m in MODELS]
    for name, keys, values in (("splits", "task outer model", splits),
                               ("tasks", "task model", list(points.values())), ("means", "model", means)):
        _compare_controls(name, keys, values)
        ladder._compare(176, name, keys, values)
    ladder._compare(176, "effects", "panel metric model rival", _effects(tasks, points))
    print("176 verified 204 new repeated predictions (612 components), 816 controls from 143, "
          "510 split pairs, 170 task averages, 5 means and 16 contrasts.")


if __name__ == "__main__":
    check176()
