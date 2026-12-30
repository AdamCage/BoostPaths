"""Independent, standard-library audit of the post hoc horizon study 172.

The journal contains scores and hashes, not the underlying prediction vectors.
This audit verifies consistency and recomputes all four CSVs. The separate
training replay is needed to reproduce the prediction and explanation hashes.
"""

from hashlib import sha256
from itertools import product
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, SIGNS, _csv, _rank
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.joint115.verify import RESULTS, archive, close, require, student, table
from research.suite169 import check as previous


OURS = ("calibrated", "surface", "entropy")
MODELS = (*OURS, *LIBS)
TASKS, SEEDS = previous.REAL, previous.SEEDS
CAP = 768
PROTOCOL = "47c0a9dd788bca9a3438eaa04d0e5f14265ad451987aa9a7016fc3817779adb8"


def _registry():
    require(sha256((RESULTS / "172/protocol.json").read_bytes()).hexdigest() == PROTOCOL,
            "172 changed frozen protocol")
    cfg, prior = _protocol(172), previous._registry()
    require(cfg["cap"] == CAP and prior["cap"] == 96
            and cfg["methods"] == list(MODELS) and cfg["seeds"] == list(SEEDS)
            and cfg["order"] == [t for t in prior["order"] if t in TASKS]
            and cfg["env"] == prior["env"] and len(TASKS) == 14, "172 pairing registry")
    return cfg, prior


def _check_fit(row, key, meta, before):
    task, seed, method = key
    require((row["task"], row["seed"], row["model"]) == key and row["geometry"] is None
            and all(row[k] == before[k] == v for k, v in meta.items()), (key, "172 paired inputs"))
    previous._hashes(row, "data_hash split_hash design_hash groups_hash pred_hash curves_hash", key)
    previous._attribution(row, key)
    if method in OURS:
        for unit in ("groups", "columns"):
            old = before["attribution"]["oracle"][unit]
            current = row["attribution"]["oracle"][unit]
            require(old["changed"] == current["changed"], (key, "172 changed exact game", unit))
    require(all(0 <= v < float("inf") for v in (row["cpu"], row["predict"], row["logloss"],
                                                 row["explain"]["seconds"], *row["path_losses"]))
            and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1
            and len(row["weights"]) == len(row["path_losses"]) == len(row["rounds"])
            == len(row["evaluated"]) == 6 and all(0 <= w <= 1 for w in row["weights"]),
            (key, "172 loss, timing or path count"))
    close(sum(row["weights"]), 1.)
    for j, expected in enumerate(weights(row["path_losses"], .0005)):
        n, used = row["rounds"][j], row["evaluated"][j]
        require(type(n) is type(used) is int and 1 <= n <= used <= CAP
                and isclose(row["weights"][j], expected, rel_tol=1e-10, abs_tol=1e-14),
                (key, "172 validation selection", j))
        # Compare lengths only when the validation learner's defaults persist.
        # CatBoost 1.2.10 switches the default number of Newton updates from
        # 1 to 10 on narrow matrices between iterations=96 and iterations=768.
        # See catboost/libs/train_lib/options_helper.cpp, UpdateLeavesEstimationIterations.
        old = before["evaluated"][j]
        if method != "catboost" or meta["features"] >= 20:
            require(used >= old and (old == 96 or (used == old and n == before["rounds"][j]
                    and row["path_losses"][j] == before["path_losses"][j])),
                    (key, "172 early stop", j))
    if row["evaluated"] == before["evaluated"]:
        require(all(row[k] == before[k] for k in ("curves_hash", "rounds", "path_losses",
                "weights", "pred_hash", "attribution", "logloss", "brier", "auc")),
                (key, "172 unchanged horizon"))
    if method != "calibrated":
        require(row["correction"] == {}, (key, "172 unexpected calibration"))


def _check_calibration(a, b):
    key = a["task"], a["seed"]
    c = a["correction"]
    require(all(a[k] == b[k] for k in ("curves_hash", "path_losses", "weights", "rounds", "evaluated"))
            and abs(c["drift"]) <= 1e-10 and 0 <= c["rms"] < float("inf")
            and len(c["signal"]) == len(c["retention"]) == len(c["scatter"]) == a["groups"]
            and all(0 <= x < float("inf") for x in c["signal"] + c["scatter"]),
            (key, "172 post-fit adjustment"))
    scale = sqrt(mean(c["signal"]))
    for s, w in zip(c["signal"], c["retention"], strict=True):
        close(w, 1. if scale <= 1e-14 else min(1., sqrt(s) / (.65 * scale)))


def _records(cfg, prior):
    past = previous._journal(prior)
    jobs = [(t, s, m) for i, t in enumerate(cfg["order"]) for s in SEEDS
            for m in (MODELS if i % 2 == 0 else MODELS[::-1])]
    current = {}
    for key, row in zip(jobs, archive(172, 168), strict=True):
        require(key not in current, (key, "172 duplicate fit"))
        _check_fit(row, key, prior["data"][key[0]], past[key])
        current[key] = row
    for task, seed in product(TASKS, SEEDS):
        _check_calibration(current[task, seed, "calibrated"], current[task, seed, "surface"])
    return current, past


def _summaries(current, past):
    scores = {}
    for task, model in product(TASKS, MODELS):
        pair = [current[task, s, model] for s in SEEDS]
        point = previous._pair(*pair)
        # 172 publishes the fitting clock only.
        del point["predict"], point["explain"]
        baseline = mean(past[task, s, model]["logloss"] for s in SEEDS)
        point.update(change=point["logloss"] - baseline,
                     at_cap=sum(n == CAP for row in pair for n in row["evaluated"]),
                     selected=mean(n for row in pair for n in row["rounds"]))
        scores[task, model] = point
    _rank(scores, TASKS, MODELS)
    means = []
    for model in MODELS:
        records = [scores[t, model] for t in TASKS]
        summary = dict(model=model)
        for k in records[0].keys() - {"model", "task"}:
            values = [r[k] for r in records if r[k] is not None]
            summary[k] = mean(values) if values else None
        means.append(summary)
    return scores, means


def _comparisons(scores):
    effects, sensitivity = [], []
    n = len(TASKS)
    for metric, direction in {"logloss": 1, **SIGNS}.items():
        pred = metric == "logloss"
        q = student(n-1, 1 - (.025/3 if pred else .05/9)) / sqrt(n)
        limit = 0. if pred else .03
        for model, rival in product(OURS, LIBS):
            d = {t: direction * (scores[t, model][metric] - scores[t, rival][metric])
                 for t in sorted(TASKS)}
            delta, width = mean(d.values()), q * stdev(d.values())
            effects.append(dict(panel="real", model=model, rival=rival, metric=metric,
                                delta=delta, low=delta-width if pred else None, high=delta+width,
                                passed=delta+width < limit, wins=sum(z < -1e-12 for z in d.values()),
                                losses=sum(z > 1e-12 for z in d.values())))
            if pred:
                leave = {t: mean(z for k, z in d.items() if k != t) for t in d}
                sensitivity.append(dict(model=model, rival=rival, median=median(d.values()),
                                        min_loo=min(leave.values()), max_loo=max(leave.values()),
                                        most_favorable_to_us=max(leave, key=leave.get),
                                        most_unfavorable_to_us=min(leave, key=leave.get)))
    return effects, sensitivity


def _check_table(name, keys, expected):
    _csv(172, name, keys, expected)
    # Tighten near-zero comparisons for native reconstruction errors. The
    # published 12-significant-digit cells must also distinguish 0 from 1e-16.
    fields = set().union(*(row.keys() for row in expected))
    def key(row):
        return tuple(row[k] for k in keys.split())

    indexed = {key(row): row for row in expected}
    for actual in table(172, name):
        target = indexed[key(actual)]
        require(actual.keys() == fields, (name, "172 schema"))
        for field in ("max_error", "group_error"):
            if field in target:
                require(isclose(float(actual[field]), target[field], rel_tol=8e-12, abs_tol=0.),
                        (name, key(actual), field, "172 reconstruction"))


def check172():
    """Verify all 168 fits at the raised cap and the paired changes against 169."""
    current, past = _records(*_registry())
    scores, means = _summaries(current, past)
    effects, sensitivity = _comparisons(scores)
    _check_table("tasks", "task model", list(scores.values()))
    _check_table("means", "model", means)
    _check_table("effects", "panel metric model rival", effects)
    _check_table("sensitivity", "model rival", sensitivity)
    total = sum(v["at_cap"] for v in scores.values())
    # Pin the source of the validation/refit mismatch to this frozen environment.
    # At refit the requested length is the selected horizon, not the ceiling.
    narrow = [(past[k], r, j) for k, r in current.items()
              if r["model"] == "catboost" and r["features"] < 20 for j in range(6)]
    short = sum(r["rounds"][j] < 200 for _, r, j in narrow)
    early = [(a, b, j) for a, b, j in narrow if a["evaluated"][j] < 96]
    changed = sum(any(a[field][j] != b[field][j] for field in ("rounds", "evaluated", "path_losses"))
                  for a, b, j in early)
    print(f"172 verified 168 fits, 84 paired changes from 169, 36 descriptive contrasts "
          f"and nine sensitivity checks. {total}/1008 validation paths reached the cap of 768.")
    print(f"172 CatBoost on fewer than 20 columns: {changed}/{len(early)} previously stopped "
          f"paths changed, {short}/{len(narrow)} refits below the 200-iteration default switch.")


if __name__ == "__main__":
    check172()
