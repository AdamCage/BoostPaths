"""Reconstruct the archived field trial 182 using the standard library only.

The two registries bind the code, held-out tasks and fifty training subset
checksums. Raw masks, curves, fitted values and coalition predictions are not
stored in the journal. Recovering those arrays requires the separate replay.
"""
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.anchor175 import check as ladder
from research.confirm143.check_bench import LIBS, SIGNS, _rank, _sha
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.joint115.verify import archive, close, require, student
from research.suite169 import check as suite


PROTOCOLS = {
    181: "6ef7c7c9f87f7241af3808657c8ed65c049345c8b79c7d1c6ae0f59c3918a706",
    182: "13f65b9dddde2d1a642ba11df845adfdf549e8ff2121fed839656602e07b7a8c",
}
PRIMARY = "adaptive"
METHODS = (PRIMARY, "plain", *LIBS)
SEEDS = (182011, 182014)
SOURCES = ("us", "world", "nature")
POWERS = {"plain": [0.]*6, "half": [.5]*6, "mixed": [0., .5, 0., 1., .5, 0.], "nested": [1.]*6}
# Each item gives the arities and whether the path admits joint predicates.
PATHS = (((4, 4, 4), False), ((4, 4, 4, 4), True), ((2, 2), False),
         ((4, 4), True), ((4, 4, 2), False), ((8, 4, 4, 4), True))


def _registry():
    for tag, digest in PROTOCOLS.items():
        require(_sha(tag) == digest, (tag, "changed protocol"))
    lock, cfg = _protocol(181), _protocol(182)
    require(lock["models"] == cfg["models"] == list(METHODS)
            and lock["primary"] == cfg["primary"] == PRIMARY
            and lock["seeds"] == cfg["seeds"] == list(SEEDS)
            and lock["panels"] == list(SOURCES) and lock["cap"] == 768 and lock["patience"] == 50
            and lock["slack"] == .0005 and lock["catboost_leaf_steps"] == 10
            and lock["paths"] == POWERS and lock["params"] == {
                k: dict(schedule=k, n_estimators=768, random_state=0, allowance=1.5, threshold=.65)
                for k in METHODS[:2]}, "182 method or controls")
    panels, meta = cfg["panels"], cfg["data"]
    tasks = [t for p in SOURCES for t in panels[p]]
    require(set(panels) == {"all", *SOURCES} and panels["all"] == tasks
            and [len(panels[p]) for p in SOURCES] == [9, 8, 8]
            and len(set(tasks)) == len({v["data_hash"] for v in meta.values()}) == 25
            and set(tasks) == set(meta) == set(cfg["train"])
            and cfg["order"] == sorted(tasks, key=lambda t: -meta[t]["n_train"]*meta[t]["features"]),
            "182 panel composition or fit order")
    for t, m in meta.items():
        suite._hashes(m, "data_hash split_hash design_hash groups_hash", t)
        require(m["eligible"] is True and m["n"] == 32 <= m["n_test"]
                and 1500 <= m["n_train"] + m["n_test"] <= 35000
                and 4 <= m["groups"] <= min(32, m["features"]) and m["features"] <= 80
                and m["n_train"] == m["n_inner"] + m["n_valid"] and min(m["n_inner"], m["n_valid"]) >= 2
                and 2 <= m["positives"] <= m["n_train"]-2 and 0 < m["test_positives"] < m["n_test"],
                (t, "182 split shape"))
        draws = cfg["train"][t]
        require(set(draws) == set(map(str, SEEDS))
                and len({d["training_hash"] for d in draws.values()}) == 2, (t, "182 distinct draws"))
        for seed, d in draws.items():
            suite._hashes(d, "training_hash", (t, seed))
            require(set(d) == {"retained", "training_hash"} and type(d["retained"]) is int
                    and m["n_valid"] + 2 <= d["retained"] < m["n_train"], (t, seed, "182 deletion"))
            # These two panels have unique profiles. At most eight protected
            # background/reserve rows fall in the inner training portion.
            if t not in panels["world"]:
                removed = m["n_train"] - d["retained"]
                require((m["n_inner"]-8)//10 <= removed <= m["n_inner"]//10,
                        (t, seed, "182 unique-profile count"))
    return cfg


def _subtree(row, key):
    t, seed, method = key
    n = row["retained"]
    schedule = ("half" if n <= 4096 else "mixed") if method == PRIMARY else "plain"
    require(row["schedule"] == schedule and len(row["gates"]) == 6 and abs(row["drift"]) <= 1e-10
            and 0 <= row["shift"] < float("inf") and isclose(
                row["cutoff"], .65 * min(1., sqrt(1500/n)), rel_tol=1e-14), (key, "182 stabilization"))
    ladder._structure(dict(row, geometry=row["structure"]), PATHS)
    for j, (power, gate) in enumerate(zip(POWERS[schedule], row["gates"], strict=True)):
        count, mass, suppressed, evidence = gate
        # The suppressed gates have weight < 1/2. All others lie in [1/2,1].
        require(all(map(isfinite, gate)) and int(count) == count and int(suppressed) == suppressed
                and 0 <= suppressed <= count and 0 <= mass <= count+1e-8
                and .5*(count-suppressed)-1e-8 <= mass <= count-.5*suppressed+1e-8
                and (power != 0. or gate == [0.]*4), (t, seed, method, j, "182 pruning gates"))


def _fit(row, key, cfg):
    task, seed, model = key
    expected = {**cfg["data"][task], **cfg["train"][task][str(seed)]}
    require(tuple(row[k] for k in ("task", "seed", "model")) == key
            and all(row[k] == v for k, v in expected.items()) and row["geometry"] is None,
            (key, "182 unpaired fit"))
    suite._hashes(row, "pred_hash curves_hash training_hash", key)
    suite._attribution(row, key)
    require(all(len(row[k]) == 6 for k in ("weights", "evaluated", "rounds", "path_losses"))
            and all(0 <= z < float("inf") for z in (*row["path_losses"], row["logloss"], row["cpu"],
                                                    row["predict"], row["explain"]["seconds"]))
            and 0 <= row["brier"] <= 1 and 0 <= row["auc"] <= 1, (key, "182 measurements"))
    slack = max(.0005, 1.5/row["n_valid"])
    require(row["slack"] == slack, (key, "182 entropy allowance"))
    close(sum(row["weights"]), 1.)
    for j, target in enumerate(weights(row["path_losses"], slack)):
        n, stop, w = row["rounds"][j], row["evaluated"][j], row["weights"][j]
        require(type(n) is type(stop) is int and 1 <= n <= stop <= 768 and stop >= 51
                and 0 <= w <= 1 and isclose(w, target, rel_tol=1e-10, abs_tol=1e-14),
                (key, j, "182 path budget or Gibbs solution"))
    if model in LIBS:
        stages = ["search"]*6 + ["refit"]*6 if model == "catboost" else []
        require(row["stages"] == stages and not ({"structure", "gates", "schedule", "cutoff"} & row.keys()),
                (key, "182 control fit sequence"))
    else:
        _subtree(row, key)


def _records(cfg):
    jobs = [(t, s, m) for i, t in enumerate(cfg["order"]) for s in SEEDS
            for m in (METHODS if i % 2 == 0 else METHODS[::-1])]
    data, oracles = {}, {}
    for key, row in zip(jobs, archive(182, len(jobs)), strict=True):
        t, _, model = key
        require(key not in data, (key, "182 duplicate"))
        _fit(row, key, cfg)
        if model not in LIBS:
            counts = {k: v["changed"] for k, v in row["attribution"]["oracle"].items()}
            require(oracles.setdefault(t, counts) == counts, (key, "182 exact game"))
        data[key] = row
    for t, s in product(cfg["order"], SEEDS):
        a, b = [data[t, s, m] for m in METHODS[:2]]
        # Three paths of the large-sample schedule are literally the plain
        # control. Weights can change because they normalize over all six.
        if a["schedule"] == "mixed":
            ladder._same(a, b, (0, 2, 5))
            for j in (0, 2, 5):
                require(a["structure"]["paths"][j] == b["structure"]["paths"][j],
                        (t, s, j, "182 shared control structure"))
    return data


def _points(data, tasks):
    points = {}
    for t, m in product(tasks, METHODS):
        pair = [data[t, s, m] for s in SEEDS]
        point = suite._pair(*pair)
        point["retained"] = mean(row["retained"] for row in pair)
        if m not in LIBS:
            for field in ("continued", "joint", "uses_two"):
                point[field] = mean(row["structure"][field] for row in pair)
        points[t, m] = point
    _rank(points, tasks, METHODS)
    return points


def _summaries(points, panels):
    means, effects, sensitivity = [], [], []
    for panel, tasks in panels.items():
        for model in METHODS:
            rows = [points[t, model] for t in tasks]
            summary = dict(panel=panel, model=model)
            for field in rows[0].keys() - {"task", "model"}:
                cells = [r[field] for r in rows if r[field] is not None]
                summary[field] = mean(cells) if cells else None
            means.append(summary)
        for metric, direction in {"logloss": 1, **SIGNS}.items():
            pred = metric == "logloss"
            scale = student(len(tasks)-1, 1-(.025/3 if pred else .05/9)) / sqrt(len(tasks))
            for rival in METHODS[1:]:
                d = {t: direction*(points[t, PRIMARY][metric] - points[t, rival][metric])
                     for t in sorted(tasks)}
                delta, radius = mean(d.values()), scale * stdev(d.values())
                effects.append(dict(panel=panel, metric=metric, model=PRIMARY, rival=rival,
                                    delta=delta, low=delta-radius if pred else None, high=delta+radius,
                                    passed=delta+radius < (0. if pred else .03),
                                    wins=sum(v < -1e-12 for v in d.values()),
                                    losses=sum(v > 1e-12 for v in d.values())))
                if pred:
                    leave = {t: mean(v for name, v in d.items() if name != t) for t in d}
                    sensitivity.append(dict(panel=panel, rival=rival, median=median(d.values()),
                                            min_loo=min(leave.values()), max_loo=max(leave.values()),
                                            most_favorable_to_us=max(leave, key=leave.get),
                                            most_unfavorable_to_us=min(leave, key=leave.get)))
    return means, effects, sensitivity


def verify():
    """Audit the journal and all four CSVs. Only the pooled library tests are primary."""
    cfg = _registry()
    data = _records(cfg)
    points = _points(data, cfg["order"])
    means, effects, sensitivity = _summaries(points, cfg["panels"])
    ladder._compare(182, "tasks", "task model", list(points.values()))
    ladder._compare(182, "means", "panel model", means)
    ladder._compare(182, "effects", "panel metric model rival", effects)
    ladder._compare(182, "sensitivity", "panel rival", sensitivity)
    primary = [r for r in effects if r["panel"] == "all" and r["rival"] in LIBS]
    prediction = sum(r["passed"] for r in primary if r["metric"] == "logloss")
    attribution = sum(r["passed"] for r in primary if r["metric"] != "logloss")
    role = "confirmatory" if prediction == 3 else "diagnostic"
    print(f"182 verified {len(data)} fits, {len(points)} pairs and four panels. "
          f"Prediction {prediction}/3, explanation {attribution}/9 ({role}), "
          f"joint={prediction == 3 and attribution == 9}.")


if __name__ == "__main__":
    verify()
