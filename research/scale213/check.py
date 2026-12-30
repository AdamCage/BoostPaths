"""213. Independent journal audit and optional verification of the full 151 cache.

The 213 journal has all per-path losses, but no validation logit matrix.
The KL optimum of the final joint mixture requires the model replay.
Run with -BS and optionally --negative-tests. No NumPy import or writes.
"""
import argparse
from ast import literal_eval
from copy import deepcopy
from hashlib import sha256
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from struct import Struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import RESULTS, archive, close, require
from research.ratio188.verify import validate
from research.subtree177.verify import weights
from research.suite169.check import _hashes


LIBS = ("catboost", "lightgbm", "xgboost")
MODELS = ("aligned", "scaled", "joint", *LIBS)
CAPS = (144, 48)
SEED = 151011
DESIGN = ("task", "seed", "n_train", "n_inner", "n_valid", "n_test", "retained", "features",
          "groups", "n", "eligible", "positives", "test_positives", "data_hash", "split_hash",
          "groups_hash", "training_hash", "design_hash", "slack")
TRAJECTORIES = ("rounds", "evaluated", "path_losses", "aligned", "gates")
REGISTRY = {
    213: "937cfe3fbf0aa414e47ef25e6e799b2ab8103fb280897cb9dcd77a22974b34a4",
    204: "6ced41ab9952ef33c6e98620abd9bfb0170dd03449a9e5d784795d2500993bdf",
}


def _registration():
    for study, digest in REGISTRY.items():
        require(sha256((RESULTS/str(study)/"protocol.json").read_bytes()).hexdigest() == digest,
                (study, "frozen protocol"))
    cfg, paths, old, fast = map(_protocol, (213, 212, 195, 204))
    first, lock, lib = map(_protocol, (151, 193, 181))
    require(tuple(cfg["order"]) == MODELS and tuple(cfg["caps"]) == CAPS
            and cfg["seed"] == old["seed"] == SEED and old["cap"] == first["limit"] == 48
            and cfg["data"] == old["data"] == first["data"] and cfg["data"]["seed"] == SEED
            and old["order"] == ["evidence", "uniform", *LIBS] and fast["order"][0] == "mobility",
            "213 budget, task or method registration")
    # 213 calls 181.library via 193. This registered function checks the actual
    # fitted CatBoost parameters before recording each search and each refit.
    require(tuple(lock["controls"]) == tuple(paths["libraries"]) == LIBS
            and lib["catboost_leaf_steps"] == lock["catboost_leaf_steps"] == 10
            and lib["patience"] == lock["patience"] == 50 and lib["slack"] == .0005
            and lib["files"]["research/lock181/run.py"] ==
            "cbbe694afa8a6100c8597d9d1de572ff1f7c098f0dca99e350a459304a9db8d5",
            "213 CatBoost Newton policy")
    for mode in MODELS[:3]:
        recipes = [dict(slot=i, bins=96, draws=.5, nested=True, penalty=None, power=.5, prior=None,
                        rate=None, scale=mode != "aligned" and i in (1, 5)) for i in range(6)]
        require(paths["paths"][mode] == dict(recipes=recipes, strength=4. if mode=="joint" else None),
                (mode, "213 path profile"))
    design = cfg["data"]
    require((design["inner"], design["valid"], design["test"]) == (885320, 211089, 203591)
            and len(set(design["columns"])) == len(design["columns"]) == 16,
            "213 array dimensions")
    return design


def _arrays(design, ref):
    """Optionally reconstruct float64 matrices and int64 split hashes from the 151 cache."""
    cache = ROOT/"outputs/million151/profiles.npy"
    if not cache.exists():
        return False
    raw = cache.read_bytes()
    require(sha256(raw).hexdigest() == design["cache"] and raw[:8] == b"\x93NUMPY\x01\x00",
            "213 changed 151 cache")
    size, width = 1_300_000, 16
    end = 10 + int.from_bytes(raw[8:10], "little")
    require(literal_eval(raw[10:end].decode("ascii")) ==
            dict(descr="|u1", fortran_order=True, shape=(size, width+2))
            and len(raw)-end == size*(width+2), "213 cache layout")
    cols = [memoryview(raw)[i:i+size] for i in range(end, len(raw), size)]
    y, folds = cols[-2:]
    require(max(y) <= 1 and max(folds) < 25, "213 class or partition code")
    # Match the typed array digests of 071. A Fortran-order uint8 matrix of
    # profiles becomes two C-order float64 matrices in the original row order.
    mat, integer = Struct("<16d").pack, Struct("<q").pack
    data = sha256()
    for test, n in ((False, ref["n_train"]), (True, ref["n_test"])):
        data.update(str(((n, width), "<f8")).encode())
        labels = bytearray()
        positives = 0
        for row, label, fold in zip(zip(*cols[:width]), y, folds, strict=True):
            if (fold < 4) == test:
                data.update(mat(*row))
                labels.extend(integer(label))
                positives += label
        require(len(labels) == n*8 and positives == ref["test_positives" if test else "positives"],
                "213 cache counts")
        data.update(str(((n,), "<i8")).encode())
        data.update(labels)
    require(data.hexdigest() == ref["data_hash"], "213 feature and label arrays")
    index = sha256()
    for valid, n in ((False, design["inner"]), (True, design["valid"])):
        index.update(str(((n,), "<i8")).encode())
        count = train = 0
        for fold in folds:
            if fold >= 4:
                if (fold < 8) == valid:
                    index.update(integer(train))
                    count += 1
                train += 1
        require(count == n, "213 inner split sizes")
    groups = sha256(str(((width,), "<i8")).encode() + b"".join(map(integer, range(width))))
    require(index.hexdigest() == ref["training_hash"] == ref["split_hash"]
            and groups.hexdigest() == ref["groups_hash"], "213 training indices or field map")
    return True


def _references(design):
    old = archive(195, 5)
    refs = {r["model"]: r for r in old}
    require(list(refs) == ["evidence", "uniform", *LIBS], "195 methods")
    first = old[0]
    require(first["n_inner"] == design["inner"] and first["n_valid"] == design["valid"]
            and first["n_train"] == first["retained"] == 1_096_409
            and first["n_test"] == design["test"] and first["groups"] == first["features"] == 16
            and first["n"] == 32 and first["eligible"] and first["slack"] == .0005
            and first["training_hash"] == first["split_hash"]
            and 0 < first["positives"] < first["n_train"]
            and 0 < first["test_positives"] < first["n_test"], "195 split")
    for ref in old:
        validate(ref, ("mobility", SEED, ref["model"]))
        require(all(ref[k] == first[k] for k in DESIGN) and ref["evaluated"] == [48]*6,
                "195 training array or short-budget mismatch")
    snap = archive(204, 8)[0]
    require((snap["task"], snap["seed"], snap["cap"]) == ("mobility", SEED, 48)
            and all(snap[k] == first[k] for k in ("n_train", "n_test", "groups"))
            and snap["width"] == first["features"], "204 mobility snapshot")
    refs["aligned"] = snap
    return refs


def _fit(r, key, refs):
    cap, model = key
    ours = model not in LIBS
    require((r["cap"], r["model"]) == key and all(r[k] == refs["evidence"][k] for k in DESIGN),
            (key, "213 unpaired inputs or job"))
    _hashes(r, "data_hash split_hash design_hash groups_hash training_hash curves_hash pred_hash", key)
    require(all(len(r[k]) == 6 for k in ("rounds", "evaluated", "weights", "path_losses"))
            and all(type(n) is type(e) is int and 1 <= n <= e <= cap and e >= min(51, cap)
                    for n, e in zip(r["rounds"], r["evaluated"], strict=True))
            and all(0 <= v < float("inf") for v in (*r["path_losses"], r["cpu"], r["predict"],
                                                    r["explain"]["seconds"]))
            and 0 < r["rss"]["pre"] <= r["rss"]["fit"] <= r["rss"]["end"] < float("inf"),
            (key, "213 horizons, memory or times"))
    require(("initial" in r) == ours and all(0 <= w <= 1 for w in r["weights"])
            and abs(sum(r["weights"])-1.) <= 1e-12, (key, "213 final simplex"))
    initial = r["initial"] if ours else r["weights"]
    require(len(initial) == 6 and abs(sum(initial)-1.) <= 1e-12
            and all(0 <= v <= 1 and isclose(v, w, rel_tol=1e-10, abs_tol=1e-14)
                    for v, w in zip(initial, weights(r["path_losses"], .0005), strict=True)),
            (key, "213 entropy weights"))
    validate(dict(r, weights=initial), ("mobility", SEED, model))
    if ours:
        require((model == "joint" or initial == r["weights"])
                and len(r["aligned"]) == len(r["gates"]) == 6 and isfinite(r["shift"])
                and r["shift"] >= 0, (key, "213 assembly"))
        close(r["cutoff"], .65*sqrt(1500./r["retained"]))
        for i, (n, changes, gate, limit) in enumerate(zip(r["rounds"], r["aligned"], r["gates"],
                                                           (21, 85, 3, 5, 21, 169), strict=True)):
            count, total, low, z = gate
            require(type(changes) is int and 0 <= changes <= ((n+3)//4 if i in (1, 5) else 0)
                    and count == int(count) <= n*limit and low == int(low),
                    (key, i, "213 gate counts or aligned tables"))
    else:
        require(r["stages"] == (["search"]*6 + ["refit"]*6 if model == "catboost" else [])
                and r["correction"] == {}, (key, "213 library calls"))
    if cap == 48 and model in (*LIBS, "aligned"):
        prior = refs[model]
        require(r["pred_hash"] == prior["pred_hash"], (key, "213 reference prediction hash"))
        for k in ("logloss", "brier", "auc"):
            close(r[k], prior[k])
        if ours:
            require(sum(r["rounds"]) == prior["trees"] and sum(r["aligned"]) == prior["modified"]
                    and r["attribution"]["raw_hash"] == prior["raw"],
                    (key, "204 snapshot counts or raw logits"))
        else:
            require(all(r[k] == prior[k] for k in ("rounds", "evaluated", "weights", "path_losses",
                                                    "curves_hash", "stages"))
                    and r["attribution"] == prior["attribution"], (key, "195 library replay"))
    attr = r["attribution"]
    return dict(cap=cap, model=model, logloss=r["logloss"], auc=r["auc"], brier=r["brier"],
                cpu=r["cpu"], fit_mib=r["rss"]["fit"], predict=r["predict"],
                explain=r["explain"]["seconds"], selected=sum(r["rounds"]),
                at_cap=sum(n == cap for n in r["rounds"]),
                fraction90=attr["size_sum"]/(32*16), error=attr["error"])


def _reports(rows, refs):
    reports = [_fit(r, key, refs) for r, key in zip(rows, product(CAPS, MODELS), strict=True)]
    indexed = {(r["cap"], r["model"]): r for r in rows}
    for cap in CAPS:
        aligned, scaled, joint = (indexed[cap, m] for m in MODELS[:3])
        require(all(scaled[k] == joint[k] for k in (*TRAJECTORIES, "initial", "curves_hash")),
                (cap, "213 joint must reuse identical scaled paths"))
        require(all(scaled[k][i] == aligned[k][i] for k in TRAJECTORIES for i in (0, 2, 3, 4)),
                (cap, "213 four unchanged paths"))
    return reports


def _negative_tests(rows, refs):
    def rejects(key, change):
        altered = deepcopy(rows)
        r = next(r for r in altered if (r["cap"], r["model"]) == key)
        change(r)
        try:
            _reports(altered, refs)
        except ValueError:
            return
        raise AssertionError(f"Undetected perturbation in {key}")

    def redistribute(values):
        i = values.index(max(values))
        moved = .01*values[i]
        values[i] -= moved
        values[(i+1) % 6] += moved

    rejects((48, "aligned"), lambda r: r.update(pred_hash="0"*64))
    rejects((48, "xgboost"), lambda r: r.update(curves_hash="0"*64))
    rejects((144, "catboost"), lambda r: r["stages"].pop())
    rejects((144, "lightgbm"), lambda r: redistribute(r["weights"]))
    rejects((144, "scaled"), lambda r: redistribute(r["initial"]))
    rejects((144, "joint"), lambda r: r.update(curves_hash="0"*64))
    rejects((144, "aligned"), lambda r: r.update(training_hash="0"*64))
    rejects((48, "joint"), lambda r: r["evaluated"].__setitem__(0, 49))
    rejects((48, "scaled"), lambda r: r["attribution"].update(error=.01))
    rejects((144, "scaled"), lambda r: r["rss"].update(fit=0))
    print("213 rejected ten in-memory journal perturbations.")


def check213(*, negative_tests=False):
    design = _registration()
    refs = _references(design)
    from_cache = _arrays(design, refs["evidence"])
    rows = archive(213, 12)
    reports = _reports(rows, refs)
    _table(213, "means", "cap model", reports)
    if negative_tests:
        _negative_tests(rows, refs)
    print("213 verified 12 fits, 72 paths, four short-budget prediction references and 12 summaries.")
    print("213 full input and split digests reconstructed from cache." if from_cache else
          "213 cache absent. Input and split digests were checked against 195 only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-tests", action="store_true")
    check213(negative_tests=parser.parse_args().negative_tests)
