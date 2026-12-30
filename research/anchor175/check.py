"""Independent arithmetic checks of studies 173 and 175. Standard library only.

Replay is needed to reconstruct the full validation curves, predictions,
coalitions and deleted row indices. The journals supply selected statistics,
checksums, and the paired measurements used to build the six published CSVs.
"""

from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, SIGNS, _rank, _sha
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.horizon172 import check as horizon
from research.joint115.verify import archive, close, require, student, table
from research.suite169 import check as suite


TASKS, SEEDS = suite.REAL, suite.SEEDS
ARMS = ("rate", "ladder", "local")
ANCHOR = ("anchor", "ladder", *LIBS)
TAGS = ("full", "drop")
PROTOCOL = {
    173: "66006896b1a9c4cc872e4cdedc4316a039b48d1f899564cc06d6a60c4074ecc0",
    175: "49ce24457c188327abf48bbd52544f7f1205590cf3f10611a52f68997f25c611",
}


def _registry(tag, prior):
    require(_sha(tag) == PROTOCOL[tag], (tag, "changed protocol"))
    cfg = _protocol(tag)
    require(cfg["seeds"] == list(SEEDS) and cfg["cap"] == prior["cap"] == 768
            and cfg["order"] == prior["order"] and set(cfg["order"]) == set(TASKS),
            (tag, "panel, seeds or cap"))
    if tag == 175:
        require(cfg["methods"] == list(ANCHOR) and cfg["env"] == prior["env"],
                (tag, "methods or environment"))
    else:
        paths = cfg["paths"]
        require(set(paths) == set(ARMS) and all(len(paths[m]) == 6 for m in ARMS),
                "173 profiles")
        for j, (rate, ladder, local) in enumerate(zip(*(paths[m] for m in ARMS), strict=True)):
            if j in (0, 1, 5):
                require(rate == ladder == local, ("173 control path", j))
            else:
                size, step = (([2, 2], .10), ([4, 4], .08), ([4, 4, 2], .07))[j-2]
                require(rate[2] == step and ladder == [size, *rate[1:]]
                        and local == [*ladder[:4], False, *ladder[5:]], ("173 ablation", j))
    return cfg


def _check_fit(row, key, reference):
    task, seed, model = key
    expected = ("data_hash", "split_hash", "design_hash", "groups_hash", "eligible", "features",
                "n", "groups", "n_test", "n_train", "n_inner", "n_valid", "positives", "test_positives")
    require((row["task"], row["seed"], row["model"]) == key
            and all(row[k] == reference[k] for k in expected), (key, "panel or attribution design"))
    suite._hashes(row, "data_hash split_hash design_hash groups_hash pred_hash curves_hash", key)
    suite._attribution(row, key)
    if model not in LIBS:
        for unit, info in row["attribution"]["oracle"].items():
            require(info["changed"] == reference["attribution"]["oracle"][unit]["changed"],
                    (key, "different coalition design", unit))
    require(all(len(row[k]) == 6 for k in ("path_losses", "evaluated", "rounds", "weights"))
            and all(0 <= z < float("inf") for z in (*row["path_losses"], row["cpu"], row["predict"],
                                                    row["logloss"], row["explain"]["seconds"]))
            and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1, (key, "scores and timings"))
    close(sum(row["weights"]), 1.)
    for j, weight in enumerate(weights(row["path_losses"], .0005)):
        n, length, w = row["rounds"][j], row["evaluated"][j], row["weights"][j]
        require(type(n) is type(length) is int and 1 <= n <= length <= 768
                and (model in LIBS or length >= 51) and 0 <= w <= 1
                and isclose(w, weight, rel_tol=1e-10, abs_tol=1e-14), (key, "trajectory", j))


def _same(a, b, indices):
    """The journal hashes entire curves jointly, so compare the archived per-path values."""
    for j in indices:
        require(all(a[k][j] == b[k][j] for k in ("path_losses", "evaluated", "rounds")),
                (a["task"], a["seed"], a["model"], b["model"], "shared path", j))
        if a["geometry"] is not None and b["geometry"] is not None:
            require(a["geometry"]["paths"][j] == b["geometry"]["paths"][j],
                    (a["task"], a["seed"], "shared geometry", j))


def _structure(row, paths):
    # The 173 variants only reduce parent counts versus the 169 surface tree.
    suite._structure(row, (row["task"], row["seed"], "surface"))
    for j, (path, params) in enumerate(zip(row["geometry"]["paths"], paths, strict=True)):
        fanout, n = params[0], row["rounds"][j]
        width, parents = 1, 0
        for radix in fanout:
            parents += width
            width *= radix
        routed = sum(path[k] for k in ("axis", "grid", "three", "four", "sum", "difference",
                                       "product", "radius"))
        require(routed <= parents*n and path["levels"] <= len(fanout)*n
                and path["mixed"] <= (len(fanout)-1)*path["uses_two"]
                and path["fields"] <= n*min(5, row["features"])
                and (params[-1] or path["joint"] == 0),
                (row["task"], row["model"], j, "path-specific geometry"))


def _ladder():
    prior, parent = horizon._registry()
    cfg = _registry(173, prior)
    records, _ = horizon._records(prior, parent)
    for key, row in zip(product(cfg["order"], SEEDS, ARMS), archive(173, 84), strict=True):
        task, seed, model = key
        reference = records[task, seed, "surface"]
        _check_fit(row, key, reference)
        _structure(row, cfg["paths"][model])
        _same(row, reference, (0, 1, 5))
        require(key not in records, (key, "duplicate 173 fit"))
        records[key] = row
    for task, seed in product(TASKS, SEEDS):
        a, b, c = (records[task, seed, name] for name in ARMS)
        _same(a, b, (0, 1, 5))
        _same(b, c, (0, 1, 3, 5))
    return prior, records


def _anchor(prior, earlier):
    cfg = _registry(175, prior)
    data = {(t, s, m, "full"): r for (t, s, m), r in earlier.items() if m in ANCHOR}
    jobs = ((t, s, m, tag) for t, s in product(cfg["order"], SEEDS)
            for tag in ("drop", "full") for m in (ANCHOR if tag == "drop" else ("anchor",)))
    for key, row in zip(jobs, archive(175, 168), strict=True):
        task, seed, model, tag = key
        _check_fit(row, key[:3], earlier[task, seed, "ladder"])
        suite._hashes(row, "training_hash", key)
        count = row["retained"]
        require(key not in data and row["panel"] == tag and row["geometry"] is None
                and type(count) is int and row["n_valid"] < count <= row["n_train"] <= 131072
                and row["features"] <= 24 and (count == row["n_train"]) == (tag == "full"),
                (key, "175 training panel"))
        data[key] = row
    for task in TASKS:
        a, b = (data[task, s, "anchor", "full"] for s in SEEDS)
        _same(a, b, (0, 2, 4))
        require(a["training_hash"] == b["training_hash"]
                and len({a["training_hash"], *(data[task, s, "anchor", "drop"]["training_hash"]
                                                 for s in SEEDS)}) == 3, (task, "175 distinct draws"))
        for seed in SEEDS:
            reduced = [data[task, seed, m, "drop"] for m in ANCHOR]
            require(len({(r["training_hash"], r["retained"]) for r in reduced}) == 1,
                    (task, seed, "175 unpaired perturbation"))
            for tag in TAGS:
                _same(data[task, seed, "anchor", tag], data[task, seed, "ladder", tag], (1, 3, 5))
    require(len(data) == 280, "175 missing archived controls")
    return data


def _pair(rows):
    point = suite._pair(*rows)
    del point["predict"], point["explain"]
    return point


def _aggregate(scores, panel, models, comparisons):
    _rank(scores, TASKS, models)
    means, effects = [], []
    for model in models:
        rows = [scores[t, model] for t in TASKS]
        summary = dict(model=model)
        if panel in TAGS:
            summary["panel"] = panel
        for field in rows[0].keys() - {"task", "model", "panel"}:
            values = [r[field] for r in rows if r[field] is not None]
            summary[field] = mean(values) if values else None
        means.append(summary)
    for metric, direction in {"logloss": 1, **SIGNS}.items():
        pred = metric == "logloss"
        q = student(len(TASKS)-1, 1-(.025/3 if pred else .05/9)) / sqrt(len(TASKS))
        for model, rival in comparisons:
            d = [direction * (scores[t, model][metric]-scores[t, rival][metric]) for t in TASKS]
            delta, width = mean(d), q*stdev(d)
            effects.append(dict(panel=panel, metric=metric, model=model, rival=rival, delta=delta,
                                low=delta-width if pred else None, high=delta+width,
                                passed=delta+width < (0. if pred else .03),
                                wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d)))
    return means, effects


def _compare(tag, name, keys, expected):
    def index(row):
        return tuple(row[k] for k in keys.split())

    actual = {index(r): r for r in table(tag, name, len(expected))}
    fields = set().union(*(row.keys() for row in expected))
    require(len(actual) == len(expected), (tag, name, "duplicate key"))
    for row in expected:
        key = index(row)
        found = actual.pop(key)
        require(found.keys() == fields, (tag, name, "schema"))
        for field, cell in found.items():
            value = row.get(field)
            if type(value) in (float, int):
                # Full relative precision for reconstruction errors. Quantiles
                # use a separate numerical implementation in the original run.
                tol = 1e-10 if field in ("high", "low") else 0. if field.endswith("error") else 1e-15
                ok = bool(cell) and isfinite(value) and isclose(float(cell), value, rel_tol=8e-12, abs_tol=tol)
            else:
                ok = cell == ("" if value is None else str(value))
            require(ok, (tag, name, key, field, cell, value))


def check173():
    """Check all short-table ablations alongside the six archived 172 methods."""
    _, records = _ladder()
    models = (*ARMS, *horizon.MODELS)
    scores = {}
    for task, model in product(TASKS, models):
        pair = [records[task, seed, model] for seed in SEEDS]
        point = _pair(pair)
        point.update(middle_weight=mean(sum(r["weights"][2:5]) for r in pair),
                     selected=mean(n for r in pair for n in r["rounds"]))
        scores[task, model] = point
    comparisons = [*product(ARMS, ("surface", "entropy", *LIBS)), ("ladder", "rate"), ("local", "ladder")]
    means, effects = _aggregate(scores, "real", models, comparisons)
    _compare(173, "tasks", "task model", list(scores.values()))
    _compare(173, "means", "model", means)
    _compare(173, "effects", "panel metric model rival", effects)
    print("173 verified 84 new fits and 168 controls, 126 task pairs, 9 means and 68 contrasts.")


def check175():
    """Check seed stability, both independent perturbations and all reused controls."""
    data = _anchor(*_ladder())
    tasks, means, effects = [], [], []
    for tag in TAGS:
        scores = {}
        for task, model in product(TASKS, ANCHOR):
            pair = [data[task, seed, model, tag] for seed in SEEDS]
            point = _pair(pair)
            point.update(panel=tag, retained=mean(r.get("retained", r["n_train"]) for r in pair))
            if model == "anchor":
                point["joint_mass"] = mean(sum(r["weights"][1::2]) for r in pair)
            scores[task, model] = point
        summary, comparisons = _aggregate(scores, tag, ANCHOR, [("anchor", m) for m in ANCHOR[1:]])
        tasks.extend(scores.values())
        means.extend(summary)
        effects.extend(comparisons)
    _compare(175, "tasks", "panel task model", tasks)
    _compare(175, "means", "panel model", means)
    _compare(175, "effects", "panel metric model rival", effects)
    print("175 verified 168 new fits and 112 controls, 140 task pairs, 10 means and 32 contrasts.")


if __name__ == "__main__":
    check173()
    check175()
