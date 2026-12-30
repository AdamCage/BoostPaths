"""Verify the three new 245 validation journals using Python -BS.

The 244 trials, final choices across configurations and outer refits are
separate checks. Curves and timings here are recorded observations. Proving
that a model produced the recorded losses requires the training replay.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import pack


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/245"
CAP, PATIENCE = 1536, 50
CASES = [(t, s) for t in ("year", "sgemm", "cook") for s in (243011, 243029)]
CASES += [("jannis", s) for s in range(239011, 239021)]
NEW = [("nino", 245011), ("video", 245011)]
# Independent pre-fit digest in sources.md and the raw-archive audit.
INPUTS = "70a4c324fa7283d37035e1f24958e618b1fbd217346fa63d0c67036f6b4c8f3e"
LEAF = ("axis", "canopy", "free")
BRANCH = ("jump", "flat", "open", "angle", "residual")
LIBS = ("catboost", "lightgbm", "xgboost")
GRID = {"A": (6, .12, 2.), "B": (8, .09, 2.), "C": (8, .09, 6.),
        "D": (8, .05, 2.), "E": (8, .05, 6.)}
KEYS = {
    "controls": [(t, s, m, c) for t, s in CASES for m in LEAF
                 for c in ("E" if m == "free" else "CDE")],
    "branches": [(t, s, m, c) for t, s in CASES for m in BRANCH
                 for c in ("E" if m == "residual" else "ABE")],
    "fresh": [(t, s, m, c) for t, s in NEW for m in LEAF + BRANCH + LIBS
              for c in ("01234" if m in LIBS else "E" if m == "residual" else "ABE")],
}
FILES = {
    "protocol": {"research/angle245/plan.md", "research/angle245/controls.py",
                 "research/horizon244/search.py",
                 *("results/244/" + f for f in ("manifest.json", "runs.jsonl", "exact.jsonl",
                                                "refit.json", "protocol.json", "decisions.json"))},
    "branch": {"research/angle245/branch.py", "results/245/protocol.json",
               *(f"src/boostpaths/angle_paths/{m}.py" for m in ("model", "kernel", "__init__")),
               *(f"src/boostpaths/horizon_paths/{m}.py"
                 for m in ("model", "radius", "__init__", "dual"))},
    "transfer": {"research/angle245/data.py", "research/angle245/sources.md",
                 "research/angle245/fresh.py", "results/245/branch.json"},
}


def _require(test, *where):
    if not test:
        raise ValueError(where)


def _sorted(entries):
    d = dict(entries)
    _require(len(d) == len(entries) and list(d) == sorted(d), "Repeated or unordered JSON key")
    return d


def _same(actual, expected):
    # Plain Python equality conflates True, 1 and 1.0.
    return (json.dumps(actual, sort_keys=True, allow_nan=False)
            == json.dumps(expected, sort_keys=True, allow_nan=False))


def _settings(key):
    _, seed, method, slot = key
    if method in LEAF + BRANCH:
        depth, eta, ridge = GRID[slot]
        return dict(n_estimators=CAP, max_depth=depth, learning_rate=eta, l2=ridge,
                    mode=method, min_leaf=16, max_bins=128, patience=PATIENCE)
    # Two numeric starts followed by the first three slots of the old stream.
    # Both new tasks have enough inner rows to reach the LightGBM leaf cap.
    i = int(slot)
    eta = (.12, .09, .07, .07, .05)[i]
    if method == "catboost":
        p = dict(learning_rate=eta, loss_function="Logloss", boost_from_average=True,
                 random_seed=seed, thread_count=1, allow_writing_files=False, verbose=False,
                 leaf_estimation_iterations=10, depth=(6, 8, 6, 4, 8)[i],
                 l2_leaf_reg=(3., 3., 3., 6., 6.)[i])
        if i == 4:
            p["rsm"] = 1.
        return p
    ridge = (1., 1., 1., 3., 6.)[i]
    if method == "lightgbm":
        p = dict(learning_rate=eta, objective="binary", metric="binary_logloss",
                 min_data_in_leaf=20, seed=seed, num_threads=1, deterministic=True,
                 force_col_wise=True, verbosity=-1, lambda_l2=ridge,
                 num_leaves=(31, 127, 31, 7, 63)[i])
        if i >= 3:
            p["feature_fraction"] = .85 if i == 3 else 1.
        return p
    _require(method == "xgboost", "Unknown method", key)
    p = dict(learning_rate=eta, objective="binary:logistic", eval_metric="logloss",
             tree_method="hist", seed=seed, nthread=1, max_depth=(6, 8, 6, 3, 8)[i],
             reg_lambda=ridge)
    if i == 3:
        p.update(subsample=.9, colsample_bytree=.9)
    if i == 4:
        p["colsample_bytree"] = 1.
    return p


def _registered():
    docs, hashes = {}, {}
    for stage, names in FILES.items():
        blob = (OUT / (stage + ".json")).read_bytes()
        hashes[stage] = sha256(blob).hexdigest()
        doc = json.loads(blob, object_pairs_hook=_sorted)
        _require(set(doc["files"]) == names, stage, "Source list")
        for path in names:
            raw = (ROOT / path).read_bytes()
            if path.endswith((".py", ".md")):
                raw = raw.replace(b"\r\n", b"\n")
            _require(sha256(raw).hexdigest() == doc["files"][path], stage, path, "File digest")
        docs[stage] = {k: v for k, v in doc.items() if k != "files"}
    expected = dict(branch=BRANCH, cap=CAP, cases=CASES, grid=GRID,
                    leaf=LEAF, primary="angle", slots="ABE")
    _require(_same(docs["protocol"], expected), "Control registration")
    _require(docs["branch"] == {"control": hashes["protocol"]}, "Branch registration")
    transfer = docs["transfer"]
    _require(set(transfer) == {"branch", "meta", "proposals"}
             and transfer["branch"] == hashes["branch"], "Transfer registration")
    meta_bytes = json.dumps(transfer["meta"], sort_keys=True, separators=(",", ":")).encode()
    _require(sha256(meta_bytes).hexdigest() == INPUTS, "Transfer input metadata")
    for (task, seed), meta in zip(NEW, transfer["meta"], strict=True):
        _require(meta["task"] == task and type(meta["seed"]) is int and meta["seed"] == seed
                 and type(meta["n_inner"]) is int and meta["n_inner"] >= 400
                 and meta["n_inner"] + meta["n_valid"] == meta["n_train"],
                 "Transfer panel", task)
    proposals = {t: {m: [_settings((t, s, m, i)) for i in "01234"] for m in LIBS}
                 for t, s in NEW}
    _require(_same(transfer["proposals"], proposals), "Transfer library proposals")


def _trial(key, record):
    _require(isinstance(record, dict) and set(record) == {"key", "ns", "trial"}
             and _same(record["key"], key), key, "Journal key or order")
    _require(type(record["ns"]) is int and record["ns"] >= 0, key, "Timing")
    r = record["trial"]
    _require(isinstance(r, dict) and set(r) == {"params", "curve", "curve_hash",
                                               "rounds", "evaluated", "loss"}, key, "Trial schema")
    _require(_same(r["params"], _settings(key)), key, "Configuration")
    curve = r["curve"]
    _require(isinstance(curve, list) and 1 <= len(curve) <= CAP
             and type(r["evaluated"]) is int and len(curve) == r["evaluated"]
             and all(type(v) is float and isfinite(v) and v >= 0. for v in curve),
             key, "Validation curve")
    n = len(curve)
    payload = str(((n,), "<f8")).encode() + pack(f"<{n}d", *curve)
    _require(sha256(payload).hexdigest() == r["curve_hash"], key, "Curve digest")

    # A later decrease cannot rescue a trial once patience was exhausted.
    first = 0
    for step, value in enumerate(curve):
        if value < curve[first]:
            first = step
        if step - first == PATIENCE:
            _require(step + 1 == n, key, "Continued past patience")
            break
    _require(n == CAP or n == first + 1 + PATIENCE, key, "Premature stop")
    _require(type(r["rounds"]) is int and r["rounds"] == first + 1
             and type(r["loss"]) is float and r["loss"] == curve[first],
             key, "First validation minimum")


def _journal(stage, raw):
    keys, lines = KEYS[stage], raw.splitlines()
    _require(len(lines) == len(keys), stage, "Record count")
    for key, line in zip(keys, lines):
        record = json.loads(line, object_pairs_hook=_sorted)
        _trial(key, record)
        yield key, record


def check_search():
    """Return all 394 newly computed trial records, indexed by four-part tuples."""
    try:
        _registered()
        rows = {}
        for stage in KEYS:
            rows.update(_journal(stage, (OUT / (stage + ".jsonl")).read_bytes()))
        _require(len(rows) == 394, "Incomplete validation search")
        return rows
    except (OSError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Invalid study 245 search archive: {exc}") from exc


if __name__ == "__main__":
    print(f"245 verified {len(check_search())} new validation trials.")
