"""Audit 169 from its archived measurements with the standard library only.

This reconstructs all four CSVs from the journal, including every explanation
pair, without relying on model code or accessing any external data. Prediction
and coalition hashes identify recorded measurements. Recomputing them from raw
arrays, as opposed to auditing their summaries, requires the separate replay.
"""

from hashlib import sha256
from itertools import product
from math import isclose, isfinite, sqrt
from statistics import mean, median, stdev
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, PRED, SIGNS, _hits, _rank
from research.confirm143.check_scale import _protocol
from research.duo157.verify import weights
from research.joint115.verify import RESULTS, archive, close, require, student, table


SEEDS = (169011, 169014)
FORK = ("calibrated", "surface", "shared_surface", "axis")
METHODS = (*FORK, "entropy", *LIBS)
OPENML = ("electricity", "cpu_act", "wind", "numerai", "runwalk", "shipping")
BLOCKS = ("solarplant", "exotransit", "quarry", "railgate", "ukfrost")
TEMPORAL = ("sncfcancel", "roughsea", "ifaflow")
SIM = ("2dplanes", "ailerons", "puma32h", "kin8nm", "bank32nh")
REAL = OPENML + BLOCKS + TEMPORAL
TASKS = REAL + SIM
PANELS = dict(real=REAL, openml=OPENML, blocks=BLOCKS, temporal=TEMPORAL,
              non_temporal=OPENML + BLOCKS, simulation=SIM)
PROTOCOL = "dfe91def62ab52dbcbc87593ffce26883371926ba04f0216aff3a03c0e78e8cb"


def _registry():
    require(sha256((RESULTS / "169/protocol.json").read_bytes()).hexdigest() == PROTOCOL,
            "169 changed frozen registry")
    cfg = _protocol(169)
    parent = _protocol(168)
    _protocol(167)
    a = cfg["params"]["calibrated"]
    require([r["model"] for r in table(168, "means") if r["selected"] == "True"] == ["amplitude"]
            and parent["arms"]["amplitude"] == [a["strength"], a["threshold"]] == [0., .65]
            and cfg["primary"] == "calibrated" and cfg["methods"] == list(METHODS)
            and cfg["panels"] == {k: list(v) for k, v in PANELS.items()}
            and cfg["cap"] == 96 and cfg["slack"] == .0005 and cfg["seeds"] == list(SEEDS),
            "169 selection rule or method grid")
    data = cfg["data"]
    require(set(data) == set(TASKS) and cfg["order"] == sorted(
        TASKS, key=lambda t: -data[t]["n_train"] * data[t]["features"]), "169 task order")
    for task, m in data.items():
        require(m["n"] == 32 <= m["n_test"] and m["eligible"] is True
                and 4 <= m["groups"] <= m["features"] <= 128
                and m["n_train"] == m["n_inner"] + m["n_valid"] and min(m["n_inner"], m["n_valid"]) > 0
                and 0 < m["positives"] < m["n_train"] and 0 < m["test_positives"] < m["n_test"],
                (task, "169 shape"))
    return cfg


def _hashes(row, fields, key):
    require(all(re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in fields.split()), (key, "digest"))


def _structure(row, key):
    _, _, method = key
    geometry = row["geometry"]
    if method not in FORK:
        require(geometry is None, (key, "unexpected geometry"))
        return
    kinds = ("axis", "grid", "three", "four", "sum", "difference", "product", "radius")
    fields = (*kinds, "trees", "fields", "levels", "mixed", "continued", "joint", "uses_two")
    paths = geometry["paths"]
    require(len(paths) == 6 and set(geometry) == {*fields, "paths"}, (key, "tree paths"))
    # Per-depth parent counts follow the six frozen mixed-radix specifications.
    limits = ((3, 21), (4, 85), (4, 329), (3, 41), (4, 169), (4, 169))
    for j, (p, n, (depth, parents)) in enumerate(zip(paths, row["rounds"], limits, strict=True)):
        joint = sum(p[k] for k in kinds[1:])
        routed = p["axis"] + joint
        require(set(p) == set(fields) and all(type(v) is int and v >= 0 for v in p.values())
                and p["trees"] == n and p["fields"] <= 5*n
                and p["levels"] <= depth*n and p["levels"] + p["mixed"] <= routed <= parents*n
                and p["continued"] <= p["joint"] <= min(joint, n) and bool(joint) == bool(p["joint"])
                and (not joint or method != "axis" and j in (1, 3, 5))
                and p["uses_two"] <= n and p["uses_two"] <= p["mixed"] <= (depth-1)*p["uses_two"]
                and (not p["mixed"] or method != "shared_surface"), (key, "route structure", j))
    for field in fields:
        close(geometry[field], sum(w*p[field]/p["trees"]
                                   for w, p in zip(row["weights"], paths, strict=True)))


def _attribution(row, key):
    _, seed, method = key
    e, g = row["attribution"], row["groups"]
    require((e["method"], e["seed"]) == (method, seed)
            and all(e[k] == row[k] for k in ("design_hash", "eligible", "n", "groups"))
            and 0 <= e["error"] <= 1e-8 and 0 <= e["half_hits"] <= 96
            and all(0 <= e[k] < float("inf") for k in ("mask_change", "random_change")),
            (key, "paired attribution"))
    _hashes(e, "raw_hash scores_hash mask_hash", key)
    own = method not in LIBS
    for exact in ((False, True) if own else (False,)):
        triples = e["exact_top" if exact else "top"]
        active = e["exact_active" if exact else "active"]
        count = e["exact_size" if exact else "size_sum"]
        points = e["exact_points" if exact else "mask_points"]
        require(type(active) is int and 0 <= active <= 32 and type(count) is int
                and active + (32-active)*g <= count <= 32*g
                and type(points) is int and 0 <= points <= 4096 and len(triples) == 32,
                (key, "compactness or masking", exact))
        for triple in triples:
            ids = [abs(v) for v in triple if v]
            require(len(triple) == 3 and all(type(v) is int and abs(v) <= g for v in triple)
                    and len(ids) == len(set(ids)) and all(triple[:len(ids)]),
                    (key, "signed triple", exact))
    if not own:
        require(not ({"oracle", "group_error", "exact_top", "exact_hash"} & e.keys()),
                (key, "unexpected native attribution"))
        return
    _hashes(e, "exact_hash", key)
    require(0 <= e["group_error"] <= 1e-8 and set(e["oracle"]) == {"groups", "columns"}
            and all(0 <= e[k] < float("inf") for k in ("exact_mass", "column_gap", "permutation_gap")),
            (key, "exact attribution"))
    for unit, total in (("columns", row["features"]), ("groups", g)):
        oracle = e["oracle"][unit]
        d = oracle["changed"]
        require(type(d) is int and 0 <= d <= total and ("error" in oracle) == (d <= 10)
                and 0 <= oracle.get("error", 0.) <= 1e-8, (key, unit, "exact oracle"))
    require(e["oracle"]["groups"]["changed"] <= e["oracle"]["columns"]["changed"],
            (key, "changed fields"))


def _journal(cfg):
    jobs = [(t, s, m) for i, t in enumerate(cfg["order"]) for s in SEEDS
            for m in (METHODS if i % 2 == 0 else METHODS[::-1])]
    data, changed = {}, {}
    for key, row in zip(jobs, archive(169, 304), strict=True):
        task, _, method = key
        require(tuple(row[k] for k in ("task", "seed", "model")) == key and key not in data
                and all(row[k] == v for k, v in cfg["data"][task].items()), (key, "169 pairing"))
        _hashes(row, "data_hash design_hash split_hash groups_hash pred_hash curves_hash", key)
        require(all(0 <= v < float("inf") for v in (row["cpu"], row["predict"], row["logloss"],
                                                     row["explain"]["seconds"], *row["path_losses"]))
                and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1
                and len(row["weights"]) == len(row["path_losses"]) == len(row["rounds"])
                == len(row["evaluated"]) == 6 and all(0 <= v <= 1 for v in row["weights"])
                and all(type(i) is type(j) is int and 1 <= i <= j <= 96
                        for i, j in zip(row["rounds"], row["evaluated"], strict=True)),
                (key, "169 fit"))
        close(sum(row["weights"]), 1.)
        for actual, expected in zip(row["weights"], weights(row["path_losses"], cfg["slack"]), strict=True):
            require(isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-14), (key, "Gibbs weights"))
        _structure(row, key)
        _attribution(row, key)
        if method not in LIBS:
            counts = {k: v["changed"] for k, v in row["attribution"]["oracle"].items()}
            require(changed.setdefault(task, counts) == counts, (key, "oracle design"))
        if method != "calibrated":
            require(row["correction"] == {}, (key, "unexpected correction"))
        data[key] = row
    for task, seed in product(TASKS, SEEDS):
        a, b = [data[task, seed, m] for m in FORK[:2]]
        c = a["correction"]
        require(all(a[k] == b[k] for k in ("curves_hash", "rounds", "evaluated", "geometry",
                                           "weights", "path_losses"))
                and abs(c["drift"]) <= 1e-10 and 0 <= c["rms"] < float("inf")
                and len(c["signal"]) == len(c["scatter"]) == len(c["retention"]) == a["groups"]
                and all(0 <= z < float("inf") for z in c["signal"] + c["scatter"]),
                (task, seed, "169 projection"))
        scale = sqrt(mean(c["signal"]))
        for signal, keep in zip(c["signal"], c["retention"], strict=True):
            close(keep, min(1., sqrt(signal) / scale / .65) if scale > 1e-14 else 1.)
    return data


def _pair(a, b):
    pair = a, b
    u, v = ex = a["attribution"], b["attribution"]
    hits = _hits(u["top"], v["top"])
    valid = [h for h, x, y in zip(hits, u["top"], v["top"], strict=True) if all(x) and all(y)]
    n, g = a["n"], a["groups"]
    count = sum(r["size_sum"] for r in ex)
    active = sum(r["active"] for r in ex)
    zero = 2*n - active
    point = {k: a[k] for k in ("task", "model", "n", "eligible", "n_test", "n_train", "features", "groups")}
    point.update({k: mean(r[k] for r in pair) for k in (*PRED, "cpu", "predict")})
    point.update(explain=mean(r["explain"]["seconds"] for r in pair),
                 paths=mean(1/sum(w*w for w in r["weights"]) for r in pair),
                 zero_rows=zero, count90=count/(2*n), fraction90=count/(2*n*g),
                 active_fraction90=(count-zero*g)/(active*g) if active else None,
                 max_error=max(r["error"] for r in ex), top3=mean(hits)/3,
                 signed_top3=mean(_hits(u["top"], v["top"], True))/3,
                 full_pairs=len(valid), full_top3=mean(valid)/3 if valid else None,
                 half_top3=mean(r["half_hits"] for r in ex)/(3*n),
                 mask_win=mean(r["mask_points"] for r in ex)/(128*n),
                 mask_change=mean(r["mask_change"] for r in ex),
                 random_change=mean(r["random_change"] for r in ex))
    if a["model"] not in LIBS:
        nonzero = [e for e in ex if e["exact_mass"] > 1e-10]
        point.update(group_error=max(r["group_error"] for r in ex),
                     exact_fraction90=mean(r["exact_size"] for r in ex)/(n*g),
                     exact_top3=mean(_hits(u["exact_top"], v["exact_top"]))/3,
                     exact_agree=mean(mean(_hits(e["top"], e["exact_top"])) for e in ex)/3,
                     exact_mask_win=mean(r["exact_points"] for r in ex)/(128*n),
                     l1_fits=len(nonzero))
        for name in ("permutation", "column"):
            point[name+"_l1"] = mean(e[name+"_gap"]/e["exact_mass"] for e in nonzero) if nonzero else None
    return point


def _summary(scores):
    means, effects, sensitivity = [], [], []
    for panel, tasks in PANELS.items():
        n = len(tasks)
        for model in METHODS:
            rows = [scores[t, model] for t in tasks]
            summary = dict(panel=panel, model=model)
            for k in rows[0].keys() - {"task", "model"}:
                cells = [r[k] for r in rows if r[k] is not None]
                summary[k] = mean(cells) if cells else None
            means.append(summary)
        for metric, direction in {"logloss": 1, **SIGNS}.items():
            pred = metric == "logloss"
            q = 1 - (.025/3 if pred else .05/9)
            scale = student(n-1, q) / sqrt(n)
            for rival in METHODS[1:]:
                d = {t: direction*(scores[t, "calibrated"][metric] - scores[t, rival][metric])
                     for t in sorted(tasks)}
                delta, radius = mean(d.values()), scale * stdev(d.values())
                high = delta + radius
                effects.append(dict(panel=panel, metric=metric, model="calibrated", rival=rival,
                                    delta=delta, low=delta-radius if pred else None, high=high,
                                    passed=high < (0. if pred else .03),
                                    wins=sum(v < -1e-12 for v in d.values()),
                                    losses=sum(v > 1e-12 for v in d.values())))
                if pred:
                    # Recompute the mean of the remaining tasks directly.
                    leave = {t: mean(v for name, v in d.items() if name != t) for t in d}
                    sensitivity.append(dict(panel=panel, rival=rival, median=median(d.values()),
                                            min_loo=min(leave.values()), max_loo=max(leave.values()),
                                            most_favorable_to_us=max(leave, key=leave.get),
                                            most_unfavorable_to_us=min(leave, key=leave.get)))
    return means, effects, sensitivity


def _compare(name, keys, expected):
    def index(row):
        return tuple(str(row[k]) for k in keys.split())

    actual = {index(r): r for r in table(169, name, len(expected))}
    fields = set().union(*(row.keys() for row in expected))
    require(len(actual) == len(expected), (name, "duplicate rows"))
    for row in expected:
        key = index(row)
        found = actual.pop(key)
        require(found.keys() == fields, (name, key, "schema"))
        for field, cell in found.items():
            value = row.get(field)
            if type(value) in (float, int):
                # CSV uses 12 significant digits. Preserve near-zero reconstruction
                # errors. Student quantiles use a different numerical algorithm.
                tol = 1e-10 if field in ("high", "low") else 0. if field.endswith("error") else 1e-15
                ok = bool(cell) and isfinite(value) and isclose(float(cell), value, rel_tol=8e-12, abs_tol=tol)
            else:
                ok = cell == ("" if value is None else str(value))
            require(ok, ("169", name, key, field, cell, value))


def check169():
    """Reconstruct and check 304 fits, 152 task pairs and all six panels."""
    data = _journal(_registry())
    scores = {(t, m): _pair(*(data[t, seed, m] for seed in SEEDS)) for t, m in product(TASKS, METHODS)}
    _rank(scores, TASKS, METHODS)
    _compare("tasks", "task model", list(scores.values()))
    means, effects, sensitivity = _summary(scores)
    _compare("means", "panel model", means)
    _compare("effects", "panel metric model rival", effects)
    _compare("sensitivity", "panel rival", sensitivity)
    primary = [r for r in effects if r["panel"] == "real" and r["rival"] in LIBS and r["passed"]]
    predictive = sum(r["metric"] == "logloss" for r in primary)
    explanation = len(primary) - predictive
    print(f"169 verified 304 fits, 152 pairs and six panels. On 14 real tasks "
          f"{predictive}/3 predictive, {explanation}/9 explanation, joint={len(primary) == 12}.")


if __name__ == "__main__":
    check169()
