"""Reconstruct study 243 from the protocol, JSONL and six CSVs using Python -BS.

This checks recorded curves, resource decisions, count identities and reductions.
Recomputing individual predictions, attribution vectors, CPU use and the actual
row edits inside each tree requires the data and the separate training replay.
"""
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from struct import pack


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/243"
NEW = ("year", "sgemm", "cook")
SEEDS = (243011, 243029)
CASES = [(t, s) for t in NEW for s in SEEDS] + [("jannis", s) for s in range(239011, 239021)]
OWN = ("axis", "free", "corner", "canopy")
LIBS = ("catboost", "lightgbm", "xgboost")
MODELS = OWN + LIBS
SETTINGS = [dict(max_depth=6, learning_rate=.12), dict(max_depth=8, learning_rate=.09)]
CAP = 384
STATS = "axis corner xor offered anchor_rows edits rebuild margin".split()
METRICS = "logloss auc brier fraction90 half_top3 mask_win cpu predict explain rounds".split()
# Compact sorted JSON of the six source summaries in CASES order, then the
# separate digest of ten Jannis summaries from study 239.
INPUTS = "7ea817ca7aaacde0b6002008679134436bdd6b72dbf83a1df42fd1fc438f670e"
JANNIS = "16c65d770e813f8ece6ec6278a8a0c426c8606bb6af99b2fa4669caad8ad2fdc"
PROTOCOL = "53cda446fe2e23f136d0e30d81f3b8847f954b5524dbf30af507bca66d9c0fd7"
# Recreated after the run from the 48 search lengths and the frozen proposal
# function. No recorded configuration values enter this reference digest.
PROPOSALS = "8cc1a8e54fb9e5c0e4cc7f0fb533c846c5be1a9aa9fcfe9ca11d5bdedb2605cc"


def _require(test, *where):
    if not test:
        raise ValueError(where)


def _keys(d, names, key):
    _require(d.keys() == set(names.split()), key, "schema", tuple(d))


def _nat(z):
    return type(z) is int and z >= 0


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sorted(entries):
    d = dict(entries)
    _require(len(d) == len(entries) and list(d) == sorted(d), "Repeated or unordered JSON key")
    return d


def _protocol():
    raw = (OUT / "protocol.json").read_bytes()
    _require(sha256(raw).hexdigest() == PROTOCOL, "Registration changed")
    cfg = json.loads(raw, object_pairs_hook=_sorted)
    files = {
        "research/shift239/panel.py", "research/shift239/inputs.py",
        "research/cpu202/search.py", "research/hybrid071/baselines.py",
        "research/search083/run.py", "research/validation078/bench.py",
        "research/holdout100/bench.py", "research/time073/budget.py",
        "research/joint115/run.py", "research/hybrid071/run.py",
        "research/external101/run.py", "research/explain079/attribution.py",
        "results/242/manifest.json", "env/regularization/uv.lock",
        "src/boostpaths/direction_kernel.py", "research/canopy243/plan.md",
        *(f"research/canopy243/{m}.py" for m in ("run", "data", "race")),
        *(f"src/boostpaths/canopy_paths/{m}.py" for m in ("__init__", "kernel", "model", "explain")),
    }
    _require(cfg["files"].keys() == files and cfg == dict(
        cases=list(map(list, CASES)), models=list(MODELS), settings=SETTINGS,
        cap=CAP, primary="canopy", statistics=STATS, files=cfg["files"]), "Protocol")
    for path in files:
        blob = (ROOT / path).read_bytes()
        if path.endswith((".py", ".md")):
            blob = blob.replace(b"\r\n", b"\n")
        _require(sha256(blob).hexdigest() == cfg["files"][path], "Source", path)
    return cfg


def _stream(rows, proposal=None):
    """Reference uses race.proposal with n_inner=50000, equivalent for n_inner>=400.

    Only the numbers of trials, never their settings, come from the journal
    when generating the reference. The audit itself imports no training code.
    """
    return _hash([[proposal(r["model"], 50000, r["seed"], i) if proposal else trial["params"]
                   for i, trial in enumerate(r["details"]["trials"])]
                  for r in rows if r["model"] in LIBS])


def _params(key, i, p):
    _, s, m = key
    if m in OWN:
        _require(p == dict(**SETTINGS[i], n_estimators=CAP, min_leaf=16, l2=2.,
                           max_bins=128, mode=m, patience=50), key, i, "candidate settings")
        return
    # Two numeric starts and the six fixed slots from 202, then random draws
    # from that stream starting at slot seven.
    fixed = i < 8
    eta = (.12, .09, .07, .07, .05, .10, .04, .12)[i] if fixed else p["learning_rate"]
    expected = dict(learning_rate=eta)
    if m == "catboost":
        names = "depth l2_leaf_reg rsm random_seed subsample".split()
        sizes = (6, 8, 6, 4, 8, 3, 5, 7)
        expected.update(loss_function="Logloss", boost_from_average=True, thread_count=1,
                        allow_writing_files=False, verbose=False, leaf_estimation_iterations=10)
        if not fixed:
            _require(p["random_strength"] in (0., .5, 1., 2.), key, i, "random strength")
            expected.update(bootstrap_type="Bernoulli", random_strength=p["random_strength"])
    elif m == "lightgbm":
        names = "num_leaves lambda_l2 feature_fraction seed bagging_fraction".split()
        sizes = (31, 127, 31, 7, 63, 5, 15, 31)
        expected.update(objective="binary", metric="binary_logloss", min_data_in_leaf=20,
                        num_threads=1, deterministic=True, force_col_wise=True, verbosity=-1)
        if i == 3:
            expected.update(feature_fraction=.85)
        if not fixed:
            _require(p["min_data_in_leaf"] in (5, 10, 20, 40, 80), key, i, "minimum leaf")
            expected.update(bagging_freq=1, min_data_in_leaf=p["min_data_in_leaf"])
    else:
        names = "max_depth reg_lambda colsample_bytree seed subsample".split()
        sizes = (6, 8, 6, 3, 8, 3, 5, 7)
        expected.update(objective="binary:logistic", eval_metric="logloss", tree_method="hist", nthread=1)
        if i == 3:
            expected.update(subsample=.9, colsample_bytree=.9)
        if not fixed:
            _require(p["min_child_weight"] in (1., 2., 4., 8., 16.), key, i, "child weight")
            expected.update(min_child_weight=p["min_child_weight"])
    dim, reg, frac, seed, row = names
    if fixed:
        ridges = (3, 3, 3, 6, 6, 1, 12, 3) if m == "catboost" else (1, 1, 1, 3, 6, 1, 12, 3)
        expected.update({dim: sizes[i], reg: ridges[i], seed: s})
        if i >= 4:
            expected[frac] = 1. if i < 6 else .85
    else:
        allowed = (5, 7, 15, 31, 63, 127) if m == "lightgbm" else range(3, 10)
        _require(p[dim] in allowed and .25 <= p[reg] <= 32. and .025 <= eta <= .2
                 and p[frac] in (.6, .8, 1.) and p[row] in (.65, .85, 1.)
                 and type(p[seed]) is int and 1 <= p[seed] < 2**30, key, i, "search support")
        expected.update({k: p[k] for k in names})
    _require(p == expected, key, i, "library settings")


def _trials(key, d):
    own = key[2] in OWN
    fields = "trials indices refits rounds weights evaluated path_losses curves_hash"
    _keys(d, fields + (" stats structure_hash" if own else ""), key)
    trials = d["trials"]
    _require(2 <= len(trials) <= (2 if own else 32), key, "trial count")
    _require(len({_hash(t["params"]) for t in trials}) == len(trials), key, "repeated configuration")
    for i, t in enumerate(trials):
        _keys(t, "params curve curve_hash evaluated rounds loss", (key, i))
        _params(key, i, t["params"])
        curve = t["curve"]
        n = len(curve)
        _require(_nat(t["evaluated"]) and _nat(t["rounds"]) and 1 <= n == t["evaluated"] <= CAP
                 and all(type(z) is float and 0 <= z < float("inf") for z in curve), key, i, "curve")
        blob = str(((n,), "<f8")).encode() + pack(f"<{n}d", *curve)
        _require(sha256(blob).hexdigest() == t["curve_hash"], key, i, "curve digest")
        first = 0
        for j, loss in enumerate(curve):
            if loss < curve[first]:
                first = j
            _require(j - first < 50 or j == n-1, key, i, "training past patience")
        _require(t["rounds"] == first+1 and t["loss"] == curve[first]
                 and n == min(CAP, first+51), key, i, "first minimum or early stop")
    winner = min(range(len(trials)), key=lambda j: trials[j]["loss"])
    best = trials[winner]
    _require(all(_nat(v) for k in ("indices", "rounds", "evaluated", "refits") for v in d[k])
             and d["indices"] == [winner] and d["weights"] == [1.] and d["rounds"] == [best["rounds"]]
             and d["evaluated"] == [best["evaluated"]] and d["curves_hash"] == best["curve_hash"]
             and d["path_losses"] == [best["loss"]]
             and (not own or d["refits"] == [1]), key, "winner")


def _budget(key, r, target):
    """Reconstruct every prefix using exact integer nanoseconds."""
    c, d, z = r["cpu"], r["details"], r["meta"]
    trials, clocks = d["trials"], c["clock"]
    _require(len(clocks) == len(trials) and c["target_ns"] == target
             and c["n_train"] == z["n_train"], key, "CPU target or coverage")
    refits, costs, selected = [], {}, []
    search = 0
    for i, tick in enumerate(clocks):
        _keys(tick, "search_ns refit_ns", key)
        _require(all(_nat(v) for v in tick.values()), key, i, "timer")
        search += tick["search_ns"]
        best = min(range(i+1), key=lambda j: trials[j]["loss"])
        w = trials[best]
        # The estimate gates a refit only. The stopping time always uses the
        # actual final refit, even if a different winner was trained earlier.
        predicted = clocks[best]["search_ns"] * z["n_train"] * w["rounds"]
        need = (target - search) * z["n_inner"] * w["evaluated"]
        if i >= 1 and best not in costs and (predicted >= need or i == 31):
            refits.append(i)
            costs[best] = tick["refit_ns"]
        else:
            _require(tick["refit_ns"] == 0, key, i, "unscheduled refit")
        if best in costs and search + costs[best] >= target:
            selected.append(i)
    paid = search + costs[best] if best in costs else -1
    _require(d["refits"] == refits and paid == c["cost_ns"]
             and c["full_ns"] >= search + sum(costs.values())
             and (selected == [len(trials)-1] or (not selected and len(trials) == 32)),
             key, "refit order, CPU or first crossing")
    return dict(task=key[0], seed=key[1], model=key[2], trials=len(trials), refits=len(refits),
                target=target/1e9, cost=paid/1e9, ratio=paid/target, met=paid >= target, full=c["full_ns"]/1e9)


def _gates(key, r):
    t, s, m = key
    d, e, c = r["details"], r["attribution"], r["cpu"]
    a = d["stats"]
    _keys(a, " ".join(STATS) + " below roots continued", key)
    _require(_hex(d["structure_hash"]) and all(_nat(a[k]) for k in a if k != "margin")
             and isfinite(a["margin"]), key, "tree totals")
    depth = SETTINGS[d["indices"][0]]["max_depth"]
    n, rounds = r["meta"]["n_train"], d["rounds"][0]
    joint = a["corner"] + a["xor"]
    nodes = joint + a["axis"]
    _require(joint == a["roots"] + a["below"] and a["roots"] <= rounds
             and nodes <= rounds * (2**depth - 1) and a["below"] <= rounds * (2**depth - 2)
             and a["continued"] <= min(joint, nodes-a["roots"], rounds * (2**(depth-1)-1))
             and joint-a["continued"] <= rounds * 2**(depth-1)
             and (m != "axis" or joint == 0) and (m != "corner" or a["xor"] == 0),
             key, "below-root splits, continuations or family")
    _require(16*nodes <= a["anchor_rows"] <= a["offered"]//2 and a["offered"] <= n*rounds*depth
             and 16*joint <= a["rebuild"] <= a["offered"]//2 - 16*a["axis"]
             and a["edits"] <= a["rebuild"] and (not nodes or a["offered"] >= n)
             and (a["margin"] > 0 if joint else a["margin"] == a["rebuild"] == 0),
             key, "histogram or correction totals")
    return dict(task=t, seed=s, model=m, **a, native_error=e["native_error"],
                native_time=c["exact_ns"]/1e9, native_size=e["native_size"]/(32*r["meta"]["groups"]))


def _triples(key, table, groups):
    _require(len(table) == 32, key, "sample size")
    for row in table:
        _require(len(row) == 3 and all(type(v) is int and abs(v) <= groups for v in row)
                 and len(set(abs(v) for v in row if v)) == sum(bool(v) for v in row)
                 and all(a or not b for a, b in zip(row, row[1:])), key, "ranked fields")


def _record(key, r):
    t, s, m = key
    _keys(r, "task seed model meta details attribution logloss brier auc pred_hash cpu", key)
    _require((r["task"], r["seed"], r["model"]) == key, key, "job order")
    e, d, z, c = r["attribution"], r["details"], r["meta"], r["cpu"]
    own = m in OWN
    timers = "full_ns predict_ns explain_ns "
    _keys(c, timers + ("exact_ns" if own else "n_train target_ns cost_ns clock"), key)
    _require(c["full_ns"] > 0 and all(_nat(v) for k, v in c.items() if k != "clock"), key, "CPU")
    groups = z["groups"]
    _require((z["task"], z["seed"]) == (t, s) and z["overlap"] == 0 and z["n_inner"] >= 400
             and z["n_train"] == z["n_inner"] + z["n_valid"] and z["features"] == groups >= 4
             and z["train_positive"] == z["inner_positive"] + z["valid_positive"]
             and all(0 < z[k+"_positive"] < z["n_"+k] for k in ("test", "inner", "valid")),
             key, "partition")
    pairs = 2*z["test_positive"]*(z["n_test"]-z["test_positive"])
    numerator = pairs*r["auc"]
    _require(_hex(r["pred_hash"]) and 0 <= r["auc"] <= 1 and 0 <= r["brier"] <= 1
             and r["brier"] <= r["logloss"] + 1.e-12 and r["logloss"] <= 35.
             and abs(numerator-round(numerator)) <= 1.e-6 + 2.e-15*pairs, key, "metric bounds")
    _trials(key, d)
    fields = "size_sum active top half_hits mask_points hash design error"
    _keys(e, fields + (" native_size native_hash native_error native_top" if own else ""), key)
    _triples(key, e["top"], groups)
    _require(all(_nat(e[k]) for k in ("active", "size_sum", "half_hits", "mask_points"))
             and sum(bool(row[0]) for row in e["top"]) <= e["active"] <= 32
             and e["active"] + groups*(32-e["active"]) <= e["size_sum"] <= 32*groups
             and e["half_hits"] <= 96 and e["mask_points"] <= 4096
             and _hex(e["hash"]) and _hex(e["design"]) and 0 <= e["error"] <= 1.e-8,
             key, "permutation game")
    if own:
        _triples(key, e["native_top"], groups)
        _require(_nat(e["native_size"]) and 32 <= e["native_size"] <= 32*groups
                 and _hex(e["native_hash"]) and 0 <= e["native_error"] <= 1.e-8,
                 key, "native reconstruction")
    return dict(task=t, seed=s, model=m, logloss=r["logloss"], brier=r["brier"], auc=r["auc"],
                fraction90=e["size_sum"]/(32*groups), half_top3=e["half_hits"]/96,
                mask_win=e["mask_points"]/4096, cpu=c["full_ns"]/1.e9, predict=c["predict_ns"]/1.e9,
                explain=c["explain_ns"]/1.e9, rounds=d["rounds"][0], choice=d["indices"][0])


def _stability(t, m, rows):
    a, b = rows
    _require(a["meta"]["data_hash"] == b["meta"]["data_hash"]
             and a["meta"]["split_hash"] != b["meta"]["split_hash"]
             and a["attribution"]["design"] == b["attribution"]["design"], t, m, "paired splits")
    if m in OWN:
        # Refitting uses only the winning depth, learning rate, rounds and full data.
        da, db = a["details"], b["details"]
        if (da["indices"], da["rounds"]) == (db["indices"], db["rounds"]):
            _require(da["structure_hash"] == db["structure_hash"] and da["stats"] == db["stats"]
                     and all(a[k] == b[k] for k in ("logloss", "brier", "auc", "attribution", "pred_hash")),
                     t, m, "non-reproducible identical refits")
    for label in (("top", "native_top") if m in OWN else ("top",)):
        hits = signed = 0
        for u, v in zip(a["attribution"][label], b["attribution"][label], strict=True):
            unsigned = set(map(abs, u)) & set(map(abs, v))
            hits += len(unsigned - {0})
            signed += len((set(u) & set(v)) - {0})
        yield dict(task=t, model=m, kind=label, top3=hits/96, signed=signed/96)


def _summaries(rows):
    keys = [(t, s, m) for t, s in CASES for m in MODELS]
    archive = dict(zip(keys, rows, strict=True))
    folds, budgets, gates, stable = [], [], [], []
    streams = {}
    meta = [archive[t, s, "canopy"]["meta"] for t, s in CASES]
    _require(_hash(meta[:6]) == INPUTS and _hash(meta[6:]) == JANNIS, "Data or partition hashes")
    for key, r in archive.items():
        t, s, m = key
        own = archive[t, s, "canopy"]
        _require(r["meta"] == own["meta"] and r["attribution"]["design"] == own["attribution"]["design"],
                 key, "inputs or explanation design")
        folds.append(_record(key, r))
        if m in LIBS:
            for i, trial in enumerate(r["details"]["trials"]):
                p = trial["params"]
                _require(streams.setdefault((s, m, i), p) == p, key, i, "different stream at same seed")
            budgets.append(_budget(key, r, own["cpu"]["full_ns"]))
        else:
            gates.append(_gates(key, r))
        if t in NEW and s == SEEDS[1]:
            stable.extend(_stability(t, m, [archive[t, k, m] for k in SEEDS]))
    _require(_stream(rows) == PROPOSALS, "Configuration stream digest")
    tasks, means = [], []
    for t in sorted((*NEW, "jannis")):
        scores = []
        for m in sorted(MODELS):
            sample = [r for r in folds if (r["task"], r["model"]) == (t, m)]
            scores.append(dict(task=t, model=m, **{k: mean(r[k] for r in sample) for k in METRICS}))
        for row in scores:
            losses = [r["logloss"] for r in scores]
            row["rank"] = sum(z < row["logloss"] for z in losses) + (losses.count(row["logloss"])+1)/2
        tasks.extend(scores)
    for m in sorted(MODELS):
        subset = [r for r in tasks if r["task"] in NEW and r["model"] == m]
        means.append(dict(model=m, **{k: mean(r[k] for r in subset) for k in (*METRICS, "rank")}))
    return dict(folds=folds, tasks=tasks, means=means, gates=gates, budget=budgets, stability=stable)


def _table(name, expected):
    """Every record in file order. Numbers are saved with twelve significant digits."""
    with (OUT / (name+".csv")).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        _require(len(reader.fieldnames) == len(expected[0]) and
                 set(reader.fieldnames) == expected[0].keys(), name, "columns")
        for i, (actual, wanted) in enumerate(zip(reader, expected, strict=True), 1):
            _require(actual.keys() == wanted.keys(), name, i, "extra cell")
            for k, value in wanted.items():
                cell = actual[k]
                if type(value) is float:
                    same = isfinite(value) and isclose(float(cell), value, rel_tol=6.e-12)
                else:
                    same = cell == str(value)
                _require(same, name, i, k, cell, value)


def check_runs():
    """Check all 112 fits and return the registration, task scores and 48 budgets."""
    try:
        cfg = _protocol()
        rows = [json.loads(line, object_pairs_hook=_sorted)
                for line in (OUT / "runs.jsonl").read_bytes().splitlines()]
        tables = _summaries(rows)
        for name, records in tables.items():
            _table(name, records)
        return cfg, tables["tasks"], tables["budget"]
    except (OSError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError, csv.Error) as exc:
        raise ValueError(f"Invalid study 243 archive: {exc}") from exc


if __name__ == "__main__":
    _, tasks, budgets = check_runs()
    print(f"243 verified 112 fits, {len(tasks)} task scores, {len(budgets)} budgets and six tables.")
