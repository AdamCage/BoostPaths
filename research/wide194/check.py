"""Audit 193 selection and 194 figures using only Python's standard library.

The archived measurements suffice to reconstruct all task pairs, figures in
the four CSVs and simultaneous gates. Recreating predictions, masks, the
individual validation curves or oracle values from inputs requires replay.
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
from research.joint115.verify import archive, close, require, student, table
from research.suite169 import check as suite


PROTOCOLS = {
    181: "6ef7c7c9f87f7241af3808657c8ed65c049345c8b79c7d1c6ae0f59c3918a706",
    192: "5ed6a58d392bd30964b14651e750444972062299a4b6ddf9594544c8f0aa6e72",
    193: "d7de1f3b6d9541f6279c148fb6f0c7ae36664a750d8c90fca5c6d1c7aae2d25d",
    194: "84c86bae2301c5f924fb8866789b55152f36cdd328b509fb15abc05b84ecb620",
}
SOURCES = ("america", "globaldata", "science")
SEEDS = (194011, 194014)
PRIMARY = "evidence"
METHODS = (PRIMARY, "uniform", *LIBS)
CANDIDATES = ("balanced", "shared")
PATHS = (((4, 4, 4), False), ((4, 4, 4, 4), True), ((2, 2), False),
         ((4, 4), True), ((4, 4, 2), False), ((8, 4, 4, 4), True))


def _fixed(tag):
    require(_sha(tag) == PROTOCOLS[tag], (tag, "changed protocol"))
    return _protocol(tag)


def _selection():
    """Rebuild the four quantities used for selection from both historical journals."""
    cfg = _fixed(192)
    old = _protocol(189)
    for tag in (187, 185, 183, 182):
        _protocol(tag)
    panels = cfg["order"]
    require(panels == old["order"] and [len(panels[p]) for p in ("field", "small")] == [25, 34]
            and old["outer"] == 143011 and set(cfg["profiles"]) == set(CANDIDATES),
            "192 enrollment")
    models = (*CANDIDATES, *LIBS)
    rows = {}
    for tag, count in [(182, 250), (183, 1020), (192, 236)]:
        for r in archive(tag, count):
            t, s, m = key = r["task"], r["seed"], r["model"]
            if tag != 192 and (m not in LIBS or r.get("outer", 0) not in (0, 143011)):
                continue
            require(key not in rows and m in (CANDIDATES if tag == 192 else LIBS),
                    (tag, key, "192 source"))
            rows[key] = r
    require(len(rows) == 590, "192 input count")
    source = table(192, "tasks", 590)
    published = {(r["panel"], r["task"], r["model"]): r for r in source}
    require(len(published) == len(source), "192 duplicate tasks")
    scores = []
    for panel, seeds in (("field", (182011, 182014)), ("small", (143011, 143014))):
        points = {}
        for task in panels[panel]:
            for seed in seeds:
                paired = [rows[task, seed, m] for m in models]
                for field in ("data_hash", "split_hash", "design_hash", "groups_hash",
                              "training_hash", "retained", "slack"):
                    require(len({r[field] for r in paired}) == 1, (task, seed, field, "192 pairing"))
            for m in models:
                a = suite._pair(*(rows[task, s, m] for s in seeds))
                for metric in ("logloss", *SIGNS):
                    close(published[panel, task, m][metric], a[metric])
                points[task, m] = a
        averages = {(m, k): mean(points[t, m][k] for t in panels[panel])
                    for m, k in product(models, ("logloss", *SIGNS))}
        for m in CANDIDATES:
            gap = averages[m, "logloss"] - min(averages[b, "logloss"] for b in LIBS)
            harm = sum(max(0., direction*averages[m, k] -
                           min(direction*averages[b, k] for b in LIBS) - .01)
                       for k, direction in SIGNS.items())
            scores.append(dict(panel=panel, model=m, gap=gap, harm=harm, value=gap+.05*harm,
                               selected=False))
    combined = {m: mean(r["value"] for r in scores if r["model"] == m) for m in CANDIDATES}
    winner = min(CANDIDATES, key=combined.get)
    scores.extend(dict(panel="mean", model=m, value=combined[m], selected=(m == winner))
                  for m in CANDIDATES)
    ladder._compare(192, "selection", "panel model", scores)
    lock = _fixed(193)
    baseline = _fixed(181)
    require(lock["profile"] == winner == "shared" and lock["rules"] == cfg["profiles"][winner]
            and len(lock["rules"]) == 6 and all(not r["second"] for r in lock["rules"])
            and [r["strategy"] for r in lock["rules"]] ==
            ["gaussian", "gaussian", "reuse", "gaussian", "gaussian", "gaussian"]
            and [r["fraction"] for r in lock["rules"]] == [0., .5, 0., 0., 0., .5]
            and [r["period"] for r in lock["rules"]] == [1, 4, 1, 1, 1, 4]
            and [r["prior"] for r in lock["rules"]] == [.65, .5, .5, .65, .65, .5]
            and all(r["scale"] == 1 for r in lock["rules"]), "193 selected profile")
    require(lock["models"] == list(METHODS) and lock["primary"] == PRIMARY
            and lock["seeds"] == list(SEEDS) and lock["panels"] == list(SOURCES)
            and lock["controls"] == baseline["models"][2:] == list(LIBS)
            and lock["cap"] == baseline["cap"] == 768 and lock["patience"] == baseline["patience"] == 50
            and lock["catboost_leaf_steps"] == baseline["catboost_leaf_steps"] == 10
            and lock["env"] == baseline["env"] and baseline["slack"] == .0005
            and lock["params"] == dict(allowance=1.5, threshold=.65, n_estimators=768,
                                        schedule="half", random_state=0), "193 conditions")
    return lock


def _registry():
    lock, cfg = _selection(), _fixed(194)
    panels, meta = cfg["panels"], cfg["data"]
    tasks = [t for p in SOURCES for t in panels[p]]
    require(all(cfg[k] == lock[k] for k in ("models", "seeds", "primary"))
            and set(panels) == {"all", *SOURCES} and panels["all"] == tasks
            and all(len(panels[s]) == 8 for s in SOURCES)
            and not set(tasks).intersection(set().union(*_protocol(192)["order"].values()))
            and len(set(tasks)) == len({v["data_hash"] for v in meta.values()}) == len(tasks)
            and set(tasks) == set(meta) == set(cfg["train"])
            and cfg["order"] == sorted(tasks, key=lambda t: -meta[t]["n_train"]*meta[t]["features"]),
            "194 task registration and order")
    require(set(cfg["files"]) == {"results/193/protocol.json", *(
        f"research/wide194/{p}{suffix}" for p in SOURCES for suffix in (".py", ".md", "_plan.md"))},
        "194 signed sources")
    for t, m in meta.items():
        suite._hashes(m, "data_hash split_hash design_hash groups_hash", t)
        require(m["eligible"] is True and m["n"] == 32 <= m["n_test"]
                and 1800 <= m["n_train"] + m["n_test"] <= 40000
                and 8 <= m["groups"] <= min(32, m["features"]) and m["features"] <= 96
                and m["n_train"] == m["n_inner"] + m["n_valid"] and min(m["n_inner"], m["n_valid"]) >= 2
                and 2 <= m["positives"] <= m["n_train"]-2 and 0 < m["test_positives"] < m["n_test"],
                (t, "194 split shape"))
        draws = cfg["train"][t]
        require(set(draws) == set(map(str, SEEDS))
                and len({d["training_hash"] for d in draws.values()}) == 2, (t, "194 distinct draws"))
        for seed, d in draws.items():
            suite._hashes(d, "training_hash", (t, seed))
            require(set(d) == {"retained", "training_hash"} and type(d["retained"]) is int
                    and m["n_valid"] + 2 <= d["retained"] < m["n_train"], (t, seed, "194 deletion"))
    return cfg

def _routes(row, key):
    _, _, method = key
    n = row["retained"]
    require(len(row["gates"]) == 6 and abs(row["drift"]) <= 1e-10
            and 0 <= row["shift"] < float("inf") and isclose(
                row["cutoff"], .65 * min(1., sqrt(1500/n)), rel_tol=1e-14), (key, "194 stabilization"))
    ladder._structure(dict(row, geometry=row["structure"]), PATHS)
    for j, (path, gate, (widths, _)) in enumerate(zip(
            row["structure"]["paths"], row["gates"], PATHS, strict=True)):
        count, mass, suppressed, evidence = gate
        places, width = 0, 1
        for b in widths:
            places += width
            width *= b
        require(all(map(isfinite, gate)) and int(count) == count and int(suppressed) == suppressed
                and 0 <= suppressed <= count <= places * path["trees"] and 0 <= mass <= count+1e-8
                and .5*(count-suppressed)-1e-8 <= mass <= count-.5*suppressed+1e-8
                and (count or evidence == 0.), (key, j, "194 gate aggregation"))
        if method == PRIMARY:
            require(path["uses_two"] == path["mixed"] == 0, (key, j, "194 shared rules"))


def _fit(row, key, cfg):
    task, seed, model = key
    expected = {**cfg["data"][task], **cfg["train"][task][str(seed)]}
    require(tuple(row[k] for k in ("task", "seed", "model")) == key
            and all(row[k] == v for k, v in expected.items()) and row["geometry"] is None,
            (key, "194 unpaired fit"))
    suite._hashes(row, "pred_hash curves_hash training_hash", key)
    suite._attribution(row, key)
    require(all(len(row[k]) == 6 for k in ("weights", "evaluated", "rounds", "path_losses"))
            and all(0 <= z < float("inf") for z in (*row["path_losses"], row["logloss"], row["cpu"],
                                                    row["predict"], row["explain"]["seconds"]))
            and 0 <= row["brier"] <= 1 and 0 <= row["auc"] <= 1, (key, "194 measurements"))
    slack = max(.0005, 1.5/row["n_valid"])
    require(row["slack"] == slack, (key, "194 entropy allowance"))
    close(sum(row["weights"]), 1.)
    for j, target in enumerate(weights(row["path_losses"], slack)):
        n, stop, w = row["rounds"][j], row["evaluated"][j], row["weights"][j]
        require(type(n) is type(stop) is int and 1 <= n <= stop <= 768 and stop >= 51
                and 0 <= w <= 1 and isclose(w, target, rel_tol=1e-10, abs_tol=1e-14),
                (key, j, "194 path budget or Gibbs solution"))
    if model in LIBS:
        stages = ["search"]*6 + ["refit"]*6 if model == "catboost" else []
        require(row["stages"] == stages and not ({"structure", "gates", "cutoff"} & row.keys()),
                (key, "194 control sequence"))
    else:
        _routes(row, key)


def _records(cfg):
    jobs = [(t, s, m) for i, t in enumerate(cfg["order"]) for s in SEEDS
            for m in (METHODS if i % 2 == 0 else METHODS[::-1])]
    data, oracles = {}, {}
    for key, row in zip(jobs, archive(194, len(jobs)), strict=True):
        t, _, model = key
        require(key not in data, (key, "194 duplicate"))
        _fit(row, key, cfg)
        if model not in LIBS:
            counts = {unit: v["changed"] for unit, v in row["attribution"]["oracle"].items()}
            require(oracles.setdefault(t, counts) == counts, (key, "194 exact game"))
        data[key] = row
    return data


def _points(data, tasks):
    points = {}
    for t, m in product(tasks, METHODS):
        pair = [data[t, s, m] for s in SEEDS]
        point = suite._pair(*pair)
        point["retained"] = mean(row["retained"] for row in pair)
        point["rounds"] = mean(n for row in pair for n in row["rounds"])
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
    """Only pooled library comparisons enter the two-stage decision."""
    cfg = _registry()
    data = _records(cfg)
    points = _points(data, cfg["order"])
    means, effects, sensitivity = _summaries(points, cfg["panels"])
    ladder._compare(194, "tasks", "task model", list(points.values()))
    ladder._compare(194, "means", "panel model", means)
    ladder._compare(194, "effects", "panel metric model rival", effects)
    ladder._compare(194, "sensitivity", "panel rival", sensitivity)
    tests = [r for r in effects if r["panel"] == "all" and r["rival"] in LIBS]
    require(len(tests) == 12, "194 decision family")
    prediction = sum(r["passed"] for r in tests if r["metric"] == "logloss")
    attribution = sum(r["passed"] for r in tests if r["metric"] != "logloss")
    role = "confirmatory" if prediction == 3 else "diagnostic"
    print(f"193 shared profile verified. 194 verified {len(data)} fits, {len(points)} pairs "
          f"and {len(effects)} intervals. Prediction {prediction}/3, "
          f"explanation {attribution}/9 ({role}), joint={prediction == 3 and attribution == 9}.")


if __name__ == "__main__":
    verify()
