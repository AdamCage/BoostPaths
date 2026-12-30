"""Standard-library audit of 239. No raw samples, ML libraries or fits required.

The journal lets us reconstruct validation winners and CPU stopping points,
not the unlogged scores of individual rows. The pre-fit metadata digest
includes the exact input, train/test orders and inner splits. Verifying their
construction or the trial stream from raw inputs still requires replay.
"""
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from statistics import mean
from struct import pack
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _rank, _sha
from research.confirm143.check_scale import _protocol, _table
from research.cpu202.check import PHASES, ledger
from research.joint115.verify import archive, close, require
from research.ratio188.verify import validate
from research.refit238 import check as ref
from research.refit238.verify import STAMP as PREVIOUS
from research.start230.check import _paired
from research.suite169.check import _hashes


START = 239011
TASKS = ("jannis", "fires", "trees")
CANDIDATES = ("axis", "shrink")
MODELS = (*CANDIDATES, *LIBS)
METRICS = ("logloss", "brier", "auc", "fraction90", "half_top3", "mask_win",
           "cpu", "paths", "predict", "explain")
SOURCES = {
    "jannis": "534e0d3cf995798d6639e8ec45e59b2e6a4d6978830e656f33d4ba1a6f23ac64",
    "fires": "dc2535afea5155ebd728c4b11fd3a974524fa8916ff424953c114d49322847c0",
    "trees": "91818c053177c5a2832db70f298aff1c8106b0e8644d6904a16cd3236e7cbce2",
    "jannis_splits": "2beef5a2f36185ab990f63cedf916c11ffbbfaac5c8642ba7793ada6c60fc2ad",
}
METADATA = "3169b749e967b72a654a99a76c4fcf379f9f21a950d851f4c52907a4f065fb71"
# Source block, rows and positives counted directly from the ARFFs.
BLOCKS = {
    "jannis": tuple((i, 5758, k) for i, k in enumerate(
        (2858, 2937, 2828, 2902, 2844, 2906, 2832, 2868, 2908, 2907))),
    "fires": ((306, 287, 138), (326, 450, 150), (329, 304, 150), (395, 450, 150)),
    "trees": (("NE", 1464, 330), ("NW", 1563, 55), ("S", 2929, 289)),
}
SIZES = {"jannis": (57580, 54), "fires": (1491, 46), "trees": (5956, 21)}
HASHES = "data_hash split_hash train_order_hash test_order_hash"


def _registry():
    require(_sha(238) == PREVIOUS, "239 parent registration")
    cfg = _protocol(239)
    paths = {"research/shift239/" + s for s in ("run.py", "panel.py", "plan.md")}
    paths.update({"results/238/protocol.json", "results/238/manifest.json",
                  "research/refit238/run.py", "research/routes167/run.py",
                  "research/external101/run.py", "research/seal201/locked.py",
                  "research/cpu202/search.py", "research/cpu202/bench.py",
                  "results/201/protocol.json", "research/hybrid071/baselines.py",
                  "research/sparse072/controls.py", "research/search083/run.py",
                  "research/external161/run.py", "research/matched164/run.py",
                  "research/validation078/bench.py", "research/suite169/check.py"})
    blocks = {t: [a for a, _, _ in BLOCKS[t]] for t in TASKS}
    require(cfg["files"].keys() == paths and cfg == dict(
        order=list(TASKS), start=START, blocks=blocks, cap=768, libraries=list(LIBS),
        candidates=list(CANDIDATES), sources=SOURCES, files=cfg["files"]),
        "239 protocol, methods or sources")
    return cfg


def _metadata(task, fold, meta):
    blocks = BLOCKS[task]
    total, d = SIZES[task]
    test, nt, pt = blocks[fold]
    valid, nv, pv = blocks[(fold+1) % len(blocks)]
    n = total-nt
    pos = sum(k for _, _, k in blocks)-pt
    prefix = str(((d,), "<i8")).encode()
    groups = sha256(prefix + pack(f"<{d}q", *range(d))).hexdigest()
    fixed = dict(task=task, seed=START+fold, fold=fold, test_block=test, valid_block=valid,
                 n_train=n, n_test=nt, features=d, groups=d, n_inner=n-nv, n_valid=nv,
                 train_positive=pos, test_positive=pt, inner_positive=pos-pv, valid_positive=pv,
                 missing_train=0, missing_test=0, profiles_train=n, profiles_test=nt,
                 overlap=0, source_sha256=SOURCES[task], groups_hash=groups)
    require(meta.keys() == fixed.keys() | set(HASHES.split()) and
            all(type(meta[k]) is type(v) and meta[k] == v for k, v in fixed.items()) and
            0 < pt < nt and 0 < pv < nv and 0 < pos-pv < n-nv and n-nv >= 400,
            (task, fold, "source, block assignment, classes or group map"))
    _hashes(meta, HASHES, (task, fold))


def _coverage(rows):
    meta = [r["meta"] for r in rows]
    raw = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == METADATA, "239 pre-fit inputs, permutations or splits")
    for task in TASKS:
        group = [m for m in meta if m["task"] == task]
        total = SIZES[task][0]
        require(len(group) == len(BLOCKS[task]) and
                sum(m["n_test"] for m in group) == sum(m["n_valid"] for m in group) == total and
                sum(m["n_inner"] for m in group) == (len(group)-2)*total and
                all(len({m[k] for m in group}) == len(group) for k in HASHES.split()),
                (task, "incomplete coverage or repeated fold"))


def _record(key, row, clock, meta):
    model = key[2]
    own = model in CANDIDATES
    common = "attribution auc brier curves_hash design_hash eligible evaluated geometry logloss model n"
    common += " path_losses pred_hash rounds slack weights"
    extra = "aligned cutoff drift gates shift trace" if own else "indices stages"
    require(row.keys() == meta.keys() | set(common.split()) | set(extra.split()) and
            all(row[k] == v for k, v in meta.items()) and row["model"] == model and
            row["n"] == 32 and row["eligible"] is True and row["geometry"] is None and
            clock.keys() == {"cpu", "predict", "explain"} and clock["explain"].keys() == {"seconds"} and
            all(type(z) is float and 0 <= z < float("inf") for z in
                (clock["cpu"], clock["predict"], clock["explain"]["seconds"])),
            (key, "data, timer or schema"))
    _hashes(row, "design_hash curves_hash pred_hash", key)
    require(all(len(row[k]) == 6 for k in ("path_losses", "weights", "rounds", "evaluated"))
            and all(type(z) is int for z in row["rounds"]+row["evaluated"])
            and all(0 <= z < float("inf") for z in row["path_losses"])
            and all(0 <= w <= 1 for w in row["weights"]), (key, "six paths"))
    close(fsum(row["weights"]), 1.)
    # The half-credit AUC numerator must be an integer for this test fold.
    p = meta["test_positive"]
    pairs = row["auc"] * (2*p*(meta["n_test"]-p))
    require(abs(pairs-round(pairs)) < 1e-6 and row["logloss"]+1e-12 >= row["brier"]
            and type(row["attribution"]["half_hits"]) is int, (key, "score bounds"))
    validate(row, key)
    if not own:
        require(all(type(i) is int for i in row["indices"]) and
                (model == "catboost" or row["stages"] == []), (key, "control details"))
        return
    e = row["attribution"]
    require(e["oracle"]["groups"]["changed"] == e["oracle"]["columns"]["changed"]
            and e["column_gap"] <= 1e-8, (key, "singleton groups"))
    close(row["cutoff"], .65*min(1., sqrt(1500./row["n_train"])))


def _paths(key, rows):
    axis, shrink = (rows[m] for m in CANDIDATES)
    identical = True
    for m in CANDIDATES:
        job = (*key, m)
        r = rows[m]
        require(all(len(r[k]) == 6 and all(r[k][i] == axis[k][i] for i in (0, 2, 4, 5))
                    for k in ("rounds", "evaluated", "aligned", "path_losses", "gates")) and
                all(type(c) is int and end >= 51 and 0 <= c <= n
                    for n, end, c in zip(r["rounds"], r["evaluated"], r["aligned"], strict=True)) and
                0 <= r["shift"] < float("inf") and
                r["attribution"]["oracle"]["groups"]["changed"] ==
                axis["attribution"]["oracle"]["groups"]["changed"],
                (job, "unchanged paths, alignment or attribution contrast"))
        require(r["trace"].keys() == ref.SLOTS.keys(), (job, "refined slots"))
        for path, index in ref.SLOTS.items():
            ref._gate(job, r, index)
            trace = r["trace"][path]
            require(trace.keys() == set(ref.PHASES), (job, path, "trace phases"))
            for stage in ref.PHASES:
                ref._phase(job, path, stage, dict(r, retained=r["n_train"]), trace[stage])
    for path, i in ref.SLOTS.items():
        first, second = axis["trace"][path], shrink["trace"][path]
        for stage, fields in (("inner", ("path_losses", "rounds", "evaluated")),
                              ("full", ("gates", "aligned"))):
            left, right = first[stage], second[stage]
            unchanged = left["n"] == right["n"] and not right["accepted"]
            if unchanged or (stage == "full" and left["n"] == right["n"] == 1):
                require(all(axis[k][i] == shrink[k][i] for k in fields),
                        (key, path, stage, "inconsistent identical structures or validation"))
            identical &= unchanged
    if identical:
        expected = dict(axis, model="shrink", trace=shrink["trace"],
                        attribution=dict(axis["attribution"], method="shrink"))
        require(shrink == expected, (key, "different models with no corrections"))


def _proposal(seed, lib, i, p):
    """Check all six fixed configurations and the support of subsequent draws.

    As every inner training set has at least 400 rows, the six initial
    parameter sets depend only on the seed and library, never the domain.
    """
    fixed = i < 6
    eta = (.07, .07, .05, .10, .04, .12)[i] if fixed else p["learning_rate"]
    size = ((31, 7, 63, 5, 15, 31) if lib == "lightgbm" else
            (6, 4 if lib == "catboost" else 3, 8, 3, 5, 7))
    reg = (3, 6, 6, 1, 12, 3) if lib == "catboost" else (1, 3, 6, 1, 12, 3)
    frac = (1., 1., 1., 1., .85, .85)
    if lib == "catboost":
        keys = ("depth", "l2_leaf_reg", "rsm", "random_seed", "subsample")
        z = dict(loss_function="Logloss", learning_rate=eta, boost_from_average=True,
                 thread_count=1, allow_writing_files=False, verbose=False, leaf_estimation_iterations=10)
        if not fixed:
            require(p["random_strength"] in (0., .5, 1., 2.), (lib, i, "random strength"))
            z.update(bootstrap_type="Bernoulli", random_strength=p["random_strength"])
    elif lib == "lightgbm":
        keys = ("num_leaves", "lambda_l2", "feature_fraction", "seed", "bagging_fraction")
        z = dict(objective="binary", metric="binary_logloss", learning_rate=eta,
                 min_data_in_leaf=20, num_threads=1, deterministic=True, force_col_wise=True, verbosity=-1)
        if i == 1:
            z.update(feature_fraction=.85)
        if not fixed:
            require(p["min_data_in_leaf"] in (5, 10, 20, 40, 80), (lib, i, "leaf count"))
            z.update(bagging_freq=1, min_data_in_leaf=p["min_data_in_leaf"])
    else:
        keys = ("max_depth", "reg_lambda", "colsample_bytree", "seed", "subsample")
        z = dict(objective="binary:logistic", eval_metric="logloss", learning_rate=eta,
                 tree_method="hist", nthread=1)
        if i == 1:
            z.update(subsample=.9, colsample_bytree=.9)
        if not fixed:
            require(p["min_child_weight"] in (1., 2., 4., 8., 16.), (lib, i, "child weight"))
            z.update(min_child_weight=p["min_child_weight"])
    if fixed:
        z.update({keys[0]: size[i], keys[1]: reg[i], keys[3]: seed})
        if i >= 2:
            z[keys[2]] = frac[i]
    else:
        z.update({k: p[k] for k in keys})
        allowed = (5, 7, 15, 31, 63, 127) if lib == "lightgbm" else range(3, 10)
        depth, ridge, fraction, rng, sample = (p[k] for k in keys)
        require(depth in allowed and .25 <= ridge <= 32. and .025 <= eta <= .2
                and fraction in (.6, .8, 1.) and type(rng) is int and 1 <= rng < 2**30
                and sample in (.65, .85, 1.), (seed, lib, i, "search support"))
    require(z == p, (seed, lib, i, "parameters"))


def _control(r, lib, streams):
    key = r["task"], r["seed"], lib
    entry, cpu = r["search"][lib], r["cpu"]
    z = cpu["ledger"][lib]
    require(entry.keys() == {"blocks", "trials"} and entry["blocks"] == [] and
            z.keys() == {"cost_ns", "full_ns", "fixed_ns", "clock"} and
            all(type(z[k]) is int and z[k] >= 0 for k in ("cost_ns", "full_ns", "fixed_ns")) and
            all(u.keys() == {"search_ns", "refit_ns"} for u in z["clock"]), (key, "ledger"))
    for i, t in enumerate(entry["trials"]):
        require(t.keys() == {"params", "native", "rounds", "evaluated", "loss", "curve"} and
                t["native"] is False and type(t["rounds"]) is type(t["evaluated"]) is int,
                (key, i, "trial or encoding"))
        _hashes(t, "curve", (*key, i))
        _proposal(r["seed"], lib, i, t["params"])
        require(streams.setdefault((r["seed"], lib, i), t["params"]) == t["params"],
                (key, i, "different proposals with the same seed"))
    # Rebuild the six lowest validation losses, stable in trial order.
    # Check every prefix, search costs, retained refits and actual CPU.
    budget = ledger(r, lib, 768, r["meta"])
    a, b = "fixed_"+lib, "tuned_"+lib
    fixed, tuned = r["records"][a], r["records"][b]
    if fixed["indices"] == tuned["indices"]:
        require(fixed == tuned and all(cpu["rows"][a][k] == cpu["rows"][b][k]
                for k in ("predict", "explain")), (key, "identical six-model selection"))
    return budget


def _job(row, task, fold, streams):
    seed = START+fold
    key = task, seed
    require(row.keys() == {"task", "seed", "records", "search", "cpu", "meta"}
            and (row["task"], row["seed"]) == key, (key, "job order"))
    meta, records, cpu = row["meta"], row["records"], row["cpu"]
    _metadata(task, fold, meta)
    ns = cpu["candidate_ns"]
    names = {m: m for m in CANDIDATES}
    names.update({phase+"_"+lib: lib for phase, lib in product(PHASES, LIBS)})
    require(records.keys() == names.keys() == cpu["rows"].keys()
            and cpu.keys() == {"target_ns", "candidate_ns", "rows", "ledger"}
            and cpu["ledger"].keys() == row["search"].keys() == set(LIBS)
            and ns.keys() == set(CANDIDATES) and all(type(v) is int and v > 0 for v in ns.values())
            and type(cpu["target_ns"]) is int and cpu["target_ns"] == max(ns.values()),
            (key, "methods or common maximum CPU budget"))
    for m in CANDIDATES:
        close(cpu["rows"][m]["cpu"], ns[m]/1e9)
    for k, model in names.items():
        _record((*key, model), records[k], cpu["rows"][k], meta)
    require(len({v["design_hash"] for v in records.values()}) == 1, (key, "explanation design"))
    for a, b in combinations(records, 2):
        _paired((*key, a, b), records[a], records[b])
    _paths(key, records)
    return [_control(row, lib, streams) for lib in LIBS]


def _summaries(rows):
    folds, tasks, means = [], [], []
    for phase in PHASES:
        scores = {}
        for r, m in product(rows, MODELS):
            name = m if m in CANDIDATES else phase+"_"+m
            v, clock = r["records"][name], r["cpu"]["rows"][name]
            e = v["attribution"]
            folds.append(dict(task=r["task"], seed=r["seed"], model=m, phase=phase, n_test=v["n_test"],
                              logloss=v["logloss"], brier=v["brier"], auc=v["auc"],
                              fraction90=e["size_sum"]/(32*e["groups"]),
                              half_top3=e["half_hits"]/96, mask_win=e["mask_points"]/4096,
                              cpu=clock["cpu"], paths=1/fsum(w*w for w in v["weights"]),
                              predict=clock["predict"], explain=clock["explain"]["seconds"]))
        for t, m in product(TASKS, MODELS):
            part = [r for r in folds if (r["phase"], r["task"], r["model"]) == (phase, t, m)]
            require(len(part) == len(BLOCKS[t]), (phase, t, m, "fold count"))
            scores[t, m] = dict(task=t, model=m, phase=phase,
                                **{k: mean(v[k] for v in part) for k in METRICS})
        # Rank the unweighted fold means within source, then weight sources
        # equally. The 17 held-out blocks are not independent datasets.
        _rank(scores, TASKS, MODELS)
        tasks.extend(scores.values())
        for m in MODELS:
            means.append(dict(model=m, phase=phase, **{
                k: mean(scores[t, m][k] for t in TASKS) for k in (*METRICS, "rank")}))
    _table(239, "folds", "task seed model phase", folds)
    _table(239, "tasks", "task model phase", tasks)
    _table(239, "means", "model phase", means)
    return tasks


def check_runs():
    """Verify 17 jobs and all four summaries, including 51 CPU ledgers."""
    cfg = _registry()
    rows = archive(239, 17)
    grid = [(t, fold) for t in TASKS for fold in range(len(BLOCKS[t]))]
    budgets, streams = [], {}
    for (task, fold), row in zip(grid, rows, strict=True):
        budgets.extend(_job(row, task, fold, streams))
    _coverage(rows)
    _table(239, "budget", "task seed model", budgets)
    return cfg, _summaries(rows), budgets


if __name__ == "__main__":
    _, tasks, budgets = check_runs()
    print(f"239 verified 17 jobs, {len(budgets)} budgets, 170 fold scores, {len(tasks)} source scores and 10 means.")
