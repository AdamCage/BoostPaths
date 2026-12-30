"""Audit 223 against the archived 212 and 218 paths, using only the standard library.

The records permit recomputing the selection decision and matching hashes on
the refitted subset. Verifying raw data, proposal optimization or transfer of
physical split positions from scratch still requires the separate replay.
"""
from itertools import product
from math import isfinite, log, log1p, sqrt
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _csv, _sha
from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, close, require, table
from research.ratio188.verify import validate
from research.scaled212.check import DESIGN, PATH, SEEDS
from research.suite169.check import _hashes, _pair


PLAN = "0be9205fa0d9ca9ad8db5d3350a44fa866e834f3a870c4a397d978cedb9ac4b5"
MODELS = ("scaled", *LIBS, "switch")
METRICS = ("logloss", "auc", "brier", "fraction90", "top3", "mask_win")
HASHES = "data_hash split_hash design_hash groups_hash training_hash curves_hash pred_hash"
EXTRAS = {"initial", "common", "structure", "joint_loss", "joint_prior", "margins",
          "cpu", "predict", "explain"}


def _inputs():
    require(_sha(223) == PLAN, "223 frozen protocol")
    cfg = _protocol(223)
    _protocol(222)
    dev, transfer, prior = _protocol(212), _protocol(218), _protocol(203)
    seeds = {t:SEEDS[k] for k, tasks in dev["order"].items() for t in tasks}
    rows = archive(212, 166)
    # Index the development panel by first appearance in the job stream.
    # The registration's individual panel keys are sorted when serialized.
    develop = list(dict.fromkeys(r["task"] for r in rows))
    order = {"develop":develop, "transfer":prior["order"]}
    require(cfg["step"] == 5 and cfg["order"] == order and len(develop) == 83
            and set(develop) == seeds.keys() and develop == _protocol(211)["order"]
            and len(prior["order"]) == 25 and prior["order"] == transfer["order"]
            and transfer["seeds"] == prior["seeds"] == [203011, 203014]
            and len(set(develop + prior["order"])) == 108, "223 sources, order or seeds")
    seeds.update({t:tuple(prior["seeds"]) for t in prior["order"]})
    base = {}
    for block, ref in zip(rows, archive(200, 166), strict=True):
        t, s = key = block["task"], block["seed"]
        r = block["records"]["scaled"]
        require(key == (ref["task"], ref["seed"]) and key not in base
                and all((k in r) == (k in ref) and r.get(k) == ref.get(k) for k in DESIGN),
                (key, "212 vs 200"))
        base[key] = r
    for r in archive(218, 250):
        if r["model"] != "scaled":
            continue
        t, s = key = r["task"], r["seed"]
        require(key not in base and all(r[k] == v for k,v in prior["data"][t].items())
                and all(r[k] == v for k,v in prior["train"][t][str(s)].items()),
                (key, "218 vs 203"))
        base[key] = r
    require(len(base) == 216 and base.keys() == {(t,s) for t, pair in seeds.items() for s in pair},
            "223 reference coverage")
    for (t,s), r in base.items():
        key = t,s,"scaled"
        validate(r, key)
        _hashes(r, HASHES, key)
        require(r["weights"] == r["initial"] and r["n"] == 32 and r["eligible"]
                and 0 < r["n_valid"] < r["retained"] <= r["n_train"] == r["n_inner"]+r["n_valid"]
                and (r["retained"] == r["n_train"]) == (t in dev["order"]["small"])
                and all(0 <= v < float("inf") for v in r["path_losses"])
                and all(len(r[k]) == 6 for k in PATH), (key, "reference paths"))
    for t, (s1,s2) in seeds.items():
        # The small panel varies its internal split; all others drop profiles
        # from a fixed train/validation partition independently per seed.
        a,b = base[t,s1],base[t,s2]
        small = t in dev["order"]["small"]
        require(all(a[k] == b[k] for k in ("data_hash", "n_train", "design_hash",
                                           "groups_hash", "n_test", "features", "groups"))
                and a["training_hash"] != b["training_hash"]
                and (a["split_hash"] != b["split_hash"]) == small
                and (small or a["n_valid"] == b["n_valid"]), (t, "unpaired tasks"))
    return order, seeds, base


def _rule(rule, features, key):
    l, r = rule["left"], rule["right"]
    cols, cuts = rule["columns"], rule["cuts"]
    require(set(rule) == {"columns", "cuts", "orientation", "left", "right"}
            and set(l) == set(r) == {"column", "cut", "direction"}
            and 1 <= len(cols) == len(cuts) <= 4, (key, "rule schema"))
    support = (*cols, l["column"], r["column"])
    signs = rule["orientation"], l["direction"], r["direction"]
    require(len(support) == len(set(support))
            and all(type(x) is int and 0 <= x < features for x in support)
            and all(type(x) is int and abs(x) == 1 for x in signs)
            and all(type(x) is int and 1 <= x < 96 for x in (*cuts,l["cut"],r["cut"])),
            (key, "rule support, direction or cuts"))
    return support, signs


def _decision(info, base, key):
    fields = {"proposal", "passed", "selected"}
    proposed = info["proposal"] is not None
    passed = selected = False
    if proposed:
        fields.update(("loss", "disagree", "threshold", "norm", "statistic"))
        nval = base["n_valid"]
        nfit = base["retained"]-nval
        rule = _rule(info["proposal"], base["features"], key)
        n, q, z = (info[k] for k in ("disagree", "norm", "statistic"))
        # Centered signs in either disagreement stratum have sum of squares
        # equal to sum of absolute values. Laplace smoothing bounds log loss.
        require(nfit >= 128 and type(n) is int and 0 <= n <= nval and 0. <= q <= n+1e-10
                and abs(z) <= q+1e-10 and log1p(1./(nfit+1))-1e-12 <= info["loss"] <= log(nfit+2)+1e-12,
                (key, "holdout statistics"))
        threshold = sqrt(2*q*log(100.))
        close(info["threshold"], threshold)
        passed = q > 0. and z > threshold
        if passed:
            fields.add("refit")
            require(_rule(info["refit"], base["features"], key) == rule, (key, "transferred rule"))
            selected = info["loss"]+1./nval < min(base["path_losses"])
    require(set(info) == fields and info["passed"] is passed and info["selected"] is selected,
            (key, "conditional test or one-nat selection"))
    return proposed, passed, selected


def _refit(r, base, info, key):
    t, s = key
    validate(r, (t,s,"switch"))
    _hashes(r, HASHES, key)
    require(r.keys() == base.keys()-EXTRAS and all(r.get(k) == base.get(k) for k in DESIGN)
            and all(r["attribution"]["oracle"][unit]["changed"] ==
                    base["attribution"]["oracle"][unit]["changed"] for unit in ("groups","columns")),
            (key, "refit design or schema"))
    if not info["selected"]:
        # Every recorded output, down to signed top-three lists, should be identical.
        expected = {k:v for k,v in base.items() if k not in EXTRAS}
        expected.update(model="switch", attribution=dict(base["attribution"], method="switch"))
        require(r == expected, (key, "fallback differed", [k for k in expected if r[k] != expected[k]]))
    else:
        worst = base["path_losses"].index(max(base["path_losses"]))
        for k, changed in (("path_losses", info["loss"]), ("rounds", 1), ("evaluated", 1),
                           ("aligned", 1), ("gates", [0.]*4)):
            expected = list(base[k])
            expected[worst] = changed
            require(r[k] == expected, (key, k, "replacement of worst path"))
    return r


def _point(records, model, panel):
    pair = [dict(r, model=model, cpu=0., predict=0., explain={"seconds":0.}) for r in records]
    v = _pair(*pair)
    return dict(task=v["task"], model=model, panel=panel, **{k:v[k] for k in METRICS})


def _controls(order):
    points = {}
    for panel, source, total, ancestor, previous_count in (
            ("develop",212,747,200,415), ("transfer",218,400,203,200)):
        previous = {(r["task"],r["model"]):r for r in table(ancestor,"tasks",previous_count)
                    if r.get("phase","fixed") == "fixed" and r["model"] in LIBS}
        for r in table(source,"tasks",total):
            t, model = key = r["task"], r["model"]
            if r.get("phase","fixed") != "fixed" or model not in MODELS[:-1]:
                continue
            require(t in order[panel] and key not in points, (key, "control coverage"))
            scores = {k:float(r[k]) for k in METRICS}
            require(all(isfinite(v) and v >= 0. and (k == "logloss" or v <= 1.)
                        for k,v in scores.items()), (key, "control scores"))
            if model in LIBS:
                for k,v in scores.items():
                    close(v,previous[key][k])
            points[key] = dict(task=t, model=model, panel=panel, **scores)
    require(len(points) == 432, "223 reference points")
    return points


def check223():
    order, seeds, base = _inputs()
    points = _controls(order)
    checks, fits = [], {}
    panels = {t:(p,i) for p,tasks in order.items() for i,t in enumerate(tasks)}
    for key, row in zip(base, archive(223,216), strict=True):
        t, s = key
        p, index = panels[t]
        ref = base[key]
        require(set(row) == {"task","seed","panel","training_hash","info","full","record"}
                and (row["task"],row["seed"],row["panel"]) == (t,s,p)
                and row["training_hash"] == ref["training_hash"], (key, "order or training hash"))
        proposed, passed, selected = _decision(row["info"],ref,key)
        full = selected or index % 5 == 0
        require(row["full"] is full and (row["record"] is not None) == full, (key,"audit subset"))
        r = _refit(row["record"],ref,row["info"],key) if full else ref
        fits[key] = r
        checks.append(dict(task=t, seed=s, panel=p, proposed=int(proposed), passed=int(passed),
                           selected=int(selected), full=int(full), delta=r["logloss"]-ref["logloss"]))
    _csv(223, "checks", "task seed", checks)
    for t, (p, _) in panels.items():
        ref = _point([base[t,s] for s in seeds[t]], "scaled", p)
        for k in METRICS:
            close(ref[k], points[t,"scaled"][k])
        points[t,"switch"] = _point([fits[t,s] for s in seeds[t]], "switch", p)
    require(points.keys() == set(product(panels,MODELS)), "223 task/model coverage")
    _csv(223,"tasks","task model",list(points.values()))
    means = []
    for p,tasks in {**order, "all":list(panels)}.items():
        for m in MODELS:
            avg = {k:mean(points[t,m][k] for t in tasks) for k in METRICS}
            means.append(dict(panel=p, model=m, **avg))
    _csv(223,"means","panel model",means)
    proposed, passed, selected, full = (sum(r[k] for r in checks)
                                       for k in ("proposed","passed","selected","full"))
    print(f"223 verified 216 matched inputs, {proposed} proposed, {passed} passed, "
          f"{selected} selected, {full-selected} fully refitted fallbacks, 540 points and 15 means.")


if __name__ == "__main__":
    check223()
