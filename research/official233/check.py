"""Rebuild 233 from the protocol and the six archived jobs with Python -BS.

The journal contains scores and hashes, not per-example labels and logits.
Check the arithmetic and necessary score bounds here. Replaying the fits is
required to regenerate the predictions, threshold decisions and hashes.
"""
from hashlib import sha256
from itertools import product
from math import fsum, log, log1p, sqrt
from pathlib import Path
from statistics import mean
from struct import pack
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _rank, _sha
from research.confirm143.check_scale import _protocol, _table
from research.contrast232.verify import STAMP as PREVIOUS
from research.cpu202.check import FIELDS, PHASES, ledger
from research.joint115.verify import archive, close, require
from research.lattice231.check import _choice
from research.ratio188.verify import validate
from research.suite169.check import _hashes, _pair


TASKS = ("dota", "scania", "cellquality")
SEEDS = (233011, 233021)
MODELS = ("pure", *LIBS)
EXTRA = ("cost", "fp", "fn")
SOURCES = {
    "dota": "5bf3d2fe75c55ffba506f4aaee0d88684aa8e651f622ff32a0ec7928ae476717",
    "scania": "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89",
    "cellquality": "69d9aed0bd25f8614d622287ea49d3f18fc898e838b3bcefdf9dca52deb1e249",
}
# Published train and test sizes, width, positives on each side, missing values.
SIZES = {"dota": (92650, 10294, 113, 48782, 5502, 0, 0),
         "scania": (60000, 16000, 170, 1000, 375, 850015, 228680),
         "cellquality": (1009, 1010, 56, 373, 346, 0, 0)}


def _registry():
    require(_sha(233) == "99b85f88ec9528ea11423ea781db0509cd981e5a756a3e2d681db29c26e972d5",
            "233 launch hash")
    require(_sha(232) == PREVIOUS, "233 changed parent registration")
    cfg = _protocol(233)
    paths = {"research/official233/" + s for s in ("run.py", "panel.py", "plan.md")}
    paths.update({"results/232/protocol.json", "results/232/manifest.json",
                  "research/routes167/run.py", "research/external101/run.py",
                  "research/seal201/locked.py", "research/cpu202/search.py",
                  "research/cpu202/bench.py", "results/201/protocol.json",
                  "research/hybrid071/baselines.py", "research/sparse072/controls.py",
                  "research/search083/run.py", "research/external161/run.py",
                  "research/matched164/run.py", "research/validation078/bench.py",
                  "research/suite169/check.py"})
    require(cfg["files"].keys() == paths and cfg == dict(
        order=list(TASKS), seeds=list(SEEDS), cap=768, libraries=list(LIBS),
        candidate=dict(mode="pure", n_estimators=768, random_state=0),
        sources=SOURCES, files=cfg["files"]), "233 frozen methods, inputs or code")
    return cfg


def _metadata(meta, task, seed):
    n, m, d, pos, test_pos, missing, test_missing = SIZES[task]
    nv = (n+4)//5
    valid_pos = round(pos*nv/n)  # two classes, no exact half ties for this panel
    prefix = str(((d,), "<i8")).encode()
    groups = sha256(prefix + pack(f"<{d}q", *range(d))).hexdigest()
    expected = dict(task=task, seed=seed, n_train=n, n_test=m, features=d, groups=d,
                    n_inner=n-nv, n_valid=nv, train_positive=pos, test_positive=test_pos,
                    inner_positive=pos-valid_pos, valid_positive=valid_pos, missing_train=missing,
                    missing_test=test_missing, profiles_train=n, profiles_test=m, overlap=0,
                    source_sha256=SOURCES[task], groups_hash=groups)
    hashes = "data_hash split_hash test_order_hash"
    require(meta.keys() == expected.keys() | set(hashes.split()) and
            all(type(meta[k]) is type(v) and meta[k] == v for k, v in expected.items()),
            (task, seed, "published data, groups or inner stratification"))
    _hashes(meta, hashes, (task, seed))


def _errors(row, key):
    task, _, _ = key
    fp, fn, cost = row["fp"], row["fn"], row["cost"]
    n, pos = row["n_test"], row["test_positive"]
    neg = n-pos
    require(type(fp) is type(fn) is type(cost) is int and 0 <= fp <= neg and 0 <= fn <= pos
            and cost == (10*fp+500*fn if task == "scania" else 0), (key, "confusion counts or cost"))
    # raw > -log(50) corresponds to p > 1/51. Every error incurs
    # at least the loss at the threshold. Correct calls bound the Brier score above.
    p = 1/51 if task == "scania" else .5
    low = (fp*p*p + fn*(1-p)**2)/n
    high = (fp+fn+(neg-fp)*p*p+(pos-fn)*(1-p)**2)/n
    require(low-1e-12 <= row["brier"] <= high+1e-12 and
            row["logloss"]+1e-12 >= (-fp*log1p(-p)-fn*log(p))/n,
            (key, "scores inconsistent with threshold errors"))


def _record(key, row, clock, meta):
    _, _, model = key
    require(all(row[k] == v for k, v in meta.items()) and row["model"] == model
            and row["n"] == 32 and row["eligible"] is True and row["geometry"] is None
            and clock.keys() == {"cpu", "predict", "explain"} and not row.keys() & clock.keys()
            and clock["explain"].keys() == {"seconds"} and
            all(0 <= z < float("inf") for z in (clock["cpu"], clock["predict"],
                                               clock["explain"]["seconds"])), (key, "data or timers"))
    _hashes(row, "design_hash curves_hash pred_hash", key)
    require(all(len(row[k]) == 6 for k in ("path_losses", "weights", "rounds", "evaluated"))
            and all(type(z) is int for z in row["rounds"]+row["evaluated"])
            and all(0 <= z < float("inf") for z in row["path_losses"])
            and all(0 <= w <= 1 for w in row["weights"]), (key, "six paths"))
    close(fsum(row["weights"]), 1.)
    validate(row, key)  # 188 entropy weights, score ranges, attribution games and gate bounds
    _errors(row, key)
    if model == "pure":
        close(row["cutoff"], .65*min(1., sqrt(1500./row["n_train"])))
        require(len(row["aligned"]) == 6 and all(type(c) is int and 0 <= c <= r
                for c, r in zip(row["aligned"], row["rounds"], strict=True))
                and all(v >= 51 for v in row["evaluated"])
                and 0 <= row["shift"] < float("inf"),
                (key, "candidate diagnostics"))
        _choice(key, row, row["trace"])  # pure uses exactly the 231 hierarchy on path 3
        e = row["attribution"]
        require(e["oracle"]["groups"]["changed"] == e["oracle"]["columns"]["changed"]
                and e["column_gap"] <= 1e-8, (key, "singleton group game"))


def _proposals(jobs):
    """Same trial stream for a given seed. All three inner samples have size >=400."""
    for seed, lib in product(SEEDS, LIBS):
        if lib == "catboost":
            names = ("depth", "l2_leaf_reg", "rsm", "random_seed")
            sizes, regs, fracs = (6, 4), (3, 6), (1., 1.)
        elif lib == "lightgbm":
            names = ("num_leaves", "lambda_l2", "feature_fraction", "seed")
            sizes, regs, fracs = (31, 7), (1, 3), (1., .85)
        else:
            names = ("max_depth", "reg_lambda", "colsample_bytree", "seed")
            sizes, regs, fracs = (6, 3), (1, 3), (1., .9)
        sizes += (63, 5, 15, 31) if lib == "lightgbm" else (8, 3, 5, 7)
        rates = (.07, .07, .05, .10, .04, .12)
        settings = list(zip(sizes, regs+(6, 1, 12, 3), fracs+(1., 1., .85, .85), rates, strict=True))
        shared = {}
        for task in TASKS:
            for i, trial in enumerate(jobs[task, seed]["search"][lib]["trials"]):
                p = trial["params"]
                key = (task, seed, lib, i)
                require(shared.setdefault(i, p) == p, (key, "changed trial stream"))
                size, reg, frac, eta = p[names[0]], p[names[1]], p.get(names[2], 1.), p["learning_rate"]
                if i < 6:
                    require((size, reg, frac, eta) == settings[i] and p[names[3]] == seed
                            and (lib != "lightgbm" or p["min_data_in_leaf"] == 20),
                            (key, "fixed path"))
                else:
                    allowed = (5, 7, 15, 31, 63, 127) if lib == "lightgbm" else range(3, 10)
                    require(size in allowed and .25 <= reg <= 32. and .025 <= eta <= .2
                            and frac in (.6, .8, 1.) and 1 <= p[names[3]] < 2**30
                            and p["bagging_fraction" if lib == "lightgbm" else "subsample"] in (.65, .85, 1.),
                            (key, "adaptive search space"))


def _job(r, task, seed, cap):
    key = task, seed
    require(r.keys() == {"task", "seed", "records", "search", "cpu", "meta"}
            and (r["task"], r["seed"]) == key, (key, "job order"))
    meta, rows, cpu = r["meta"], r["records"], r["cpu"]
    _metadata(meta, task, seed)
    names = {"pure": "pure", **{ph+"_"+lib: lib for ph, lib in product(PHASES, LIBS)}}
    require(rows.keys() == names.keys() == cpu["rows"].keys()
            and cpu.keys() == {"target_ns", "rows", "ledger"}
            and cpu["ledger"].keys() == r["search"].keys() == set(LIBS)
            and type(cpu["target_ns"]) is int and cpu["target_ns"] > 0, (key, "methods and CPU"))
    close(cpu["rows"]["pure"]["cpu"], cpu["target_ns"]/1e9)
    for k, name in names.items():
        _record((*key, name), rows[k], cpu["rows"][k], meta)
    require(len({v["design_hash"] for v in rows.values()}) == 1, (key, "unpaired explanation design"))
    out = []
    for lib in LIBS:
        entry = r["search"][lib]
        timing = cpu["ledger"][lib]
        require(entry["blocks"] == [] and all(t["native"] is False for t in entry["trials"]),
                (key, lib, "unexpected indicator blocks"))
        require(all(type(timing[k]) is int and timing[k] >= 0 for k in ("cost_ns", "full_ns", "fixed_ns"))
                and all(u.keys() == {"search_ns", "refit_ns"} for u in timing["clock"]),
                (key, lib, "CPU accounting"))
        for trial in entry["trials"]:
            _hashes(trial, "curve", (*key, lib))
        out.append(ledger(r, lib, cap, meta))
        a, b = "fixed_"+lib, "tuned_"+lib
        if rows[a]["indices"] == rows[b]["indices"]:
            require(rows[a] == rows[b] and all(cpu["rows"][a][k] == cpu["rows"][b][k]
                    for k in ("predict", "explain")), (key, lib, "shared prefix"))
    return out


def check_runs():
    """Audit the six jobs and return the registration, 24 points and 18 budgets."""
    cfg = _registry()
    jobs, detail = {}, []
    for (task, seed), r in zip(product(TASKS, SEEDS), archive(233, 6), strict=True):
        detail.extend(_job(r, task, seed, cfg["cap"]))
        jobs[task, seed] = r
    _proposals(jobs)
    for task in TASKS:
        a, b = [jobs[task, s] for s in SEEDS]
        x, y = a["meta"], b["meta"]
        require(x["split_hash"] != y["split_hash"] and x["test_order_hash"] == y["test_order_hash"],
                (task, "inner splits or test order"))
        # APS missing codes depend on the inner training minima and may change with the seed.
        same = x["data_hash"] == y["data_hash"]
        require((same or task == "scania") and
                (not same or a["records"]["pure"]["design_hash"] == b["records"]["pure"]["design_hash"]),
                (task, "training inputs or attribution design"))
    _table(233, "budget", "task seed model", detail)
    points, means = [], []
    for phase in PHASES:
        scores = {}
        for task, model in product(TASKS, MODELS):
            name = model if model == "pure" else phase+"_"+model
            pair = [dict(**j["records"][name], **j["cpu"]["rows"][name])
                    for j in (jobs[task, s] for s in SEEDS)]
            view = _pair(*pair)
            point = dict(task=task, model=model, phase=phase, **{k: view[k] for k in FIELDS},
                         **{k: mean(v[k] for v in pair) for k in EXTRA})
            points.append(point)
            scores[task, model] = point.copy()
        _rank(scores, TASKS, MODELS)
        for model in MODELS:
            means.append(dict(model=model, phase=phase, **{
                k: mean(scores[t, model][k] for t in TASKS) for k in (*FIELDS, "rank")}))
    _table(233, "tasks", "task model phase", points)
    _table(233, "means", "model phase", means)
    return cfg, points, detail


if __name__ == "__main__":
    _, points, budgets = check_runs()
    print(f"233 verified 6 jobs, {len(budgets)} budgets, {len(points)} paired scores and 8 means.")
