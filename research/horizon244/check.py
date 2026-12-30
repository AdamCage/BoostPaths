"""Verify the primary 244 journal against the frozen short paths, using Python -BS.

The archive records complete validation curves. Test predictions and tree
arrays are represented by summaries and digests, so checking new predictions
from scratch still requires the separate model replay.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import pack
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.canopy243 import check as short


ROOT = Path(__file__).resolve().parents[2]
BEFORE = ROOT / "results/243/runs.jsonl"
ARCHIVE = ROOT / "results/244/runs.jsonl"
DECISIONS = ROOT / "results/244/decisions.json"
REFERENCE = "9cf140208ce9d870bb9e7416c71ded2cf82aed2a6cf467ab1025760ab1a090a3"
CAP, PATIENCE = 1536, 50
KEYS = [(t, s, m) for t, s in short.CASES for m in short.MODELS]
SCORES = ("logloss", "brier", "auc", "pred_hash", "attribution")
require = short._require


def _read(blob):
    rows = [json.loads(line, object_pairs_hook=short._sorted) for line in blob.splitlines()]
    require(len(rows) == len(KEYS), "Wrong journal length")
    return rows


def _before():
    raw = BEFORE.read_bytes()
    require(sha256(raw).hexdigest() == REFERENCE, "Changed 243 journal")
    return _read(raw)


def _digest(values):
    n = len(values)
    return sha256(str(((n,), "<f8")).encode() + pack(f"<{n}d", *values)).hexdigest()


def _trial(key, i, prior, trial):
    """Verify every point up to the old cap and the first legal stopping time."""
    where = (*key, i)
    short._keys(trial, "params curve curve_hash evaluated rounds loss", where)
    params = prior["params"].copy()
    if key[2] in short.OWN:
        params["n_estimators"] = CAP
    require(short._hash(params) == short._hash(trial["params"]), where, "Changed configuration")
    curve = trial["curve"]
    n, old = len(curve), len(prior["curve"])
    require(old <= n <= CAP and short._nat(trial["evaluated"]) and n == trial["evaluated"]
            and all(type(v) is float and 0. <= v < float("inf") for v in curve),
            where, "Invalid curve")
    require(curve[:old] == prior["curve"] and _digest(curve[:old]) == prior["curve_hash"],
            where, "Changed prefix")
    require(_digest(curve) == trial["curve_hash"], where, "Curve digest")
    first = 0
    for j in range(1, n):
        if curve[j] < curve[first]:
            first = j
        if j-first == PATIENCE:
            require(j+1 == n, where, "Continued past patience")
            break
    require(n == CAP or n-first-1 == PATIENCE, where, "Premature stop")
    require(short._nat(trial["rounds"]) and trial["rounds"] == first+1
            and type(trial["loss"]) is float and trial["loss"] == curve[first],
            where, "First validation minimum")
    return curve[first], i, first+1


def _selection(key, before, details):
    own = key[2] in short.OWN
    fields = "trials indices refits rounds weights evaluated path_losses curves_hash"
    short._keys(details, fields + (" stats structure_hash" if own else ""), key)
    old, trials = before["trials"], details["trials"]
    require(len(old) == len(trials), key, "Changed trial count")
    best = min(_trial(key, i, a, b) for i, (a, b) in enumerate(zip(old, trials, strict=True)))
    loss, index, length = best
    selected = trials[index]
    wanted = dict(indices=[index], rounds=[length], weights=[1.0], refits=[len(trials)-1],
                  evaluated=[len(selected["curve"])], curves_hash=selected["curve_hash"],
                  path_losses=[loss])
    require(short._hash({k: details[k] for k in wanted}) == short._hash(wanted),
            key, "Wrong winning trial or refit")
    # A new optimum can tie the old loss at an earlier trial index.
    previous = before["path_losses"][0], before["indices"][0], before["rounds"][0]
    require(best == previous or (best < previous and length > short.CAP),
            key, "Inconsistent change in winner")


def _clock(key, cpu, count):
    fields = "full_ns search_ns refit_ns predict_ns explain_ns"
    short._keys(cpu, fields + (" exact_ns" if key[2] in short.OWN else ""), key)
    search = cpu["search_ns"]
    require(isinstance(search, list) and len(search) == count and all(map(short._nat, search))
            and all(short._nat(t) for k, t in cpu.items() if k != "search_ns")
            and cpu["full_ns"] == sum(search) + cpu["refit_ns"] > 0, key, "CPU accounting")


def _scores(key, row, prior):
    z, e = row["meta"], row["attribution"]
    groups = z["groups"]
    own = key[2] in short.OWN
    # AUC is an integer number of half-wins over all positive-negative pairs.
    pairs = 2*z["test_positive"]*(z["n_test"] - z["test_positive"])
    numerator = row["auc"]*pairs
    require(all(type(row[k]) is float and isfinite(row[k]) for k in ("auc", "brier", "logloss"))
            and short._hex(row["pred_hash"]) and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1
            and row["brier"] <= row["logloss"] + 1.e-12 and 0 <= row["logloss"] <= 35.
            and abs(numerator-round(numerator)) <= 1.e-6 + 2.e-15*pairs, key, "Test scores")
    fields = "size_sum active top half_hits mask_points hash design error"
    short._keys(e, fields + (" native_size native_hash native_error native_top" if own else ""), key)
    require(e["design"] == prior["attribution"]["design"], key, "Explanation design")
    short._triples(key, e["top"], groups)
    require(short._hex(e["hash"]) and 0 <= e["error"] <= 1.e-8
            and all(short._nat(e[k]) for k in ("size_sum", "active", "half_hits", "mask_points"))
            and sum(bool(triple[0]) for triple in e["top"]) <= e["active"] <= 32
            and e["active"] + groups*(32-e["active"]) <= e["size_sum"] <= 32*groups
            and e["half_hits"] <= 96 and e["mask_points"] <= 4096,
            key, "Permutation attributions")
    if own:
        short._triples(key, e["native_top"], groups)
        require(short._hex(e["native_hash"]) and 0 <= e["native_error"] <= 1.e-8
                and short._nat(e["native_size"]) and 32 <= e["native_size"] <= 32*groups,
                key, "Exact attributions")
        short._gates(key, row)


def _refit(row):
    """An identical full-data refit has no dependence on the validation rows."""
    d = row["details"]
    p = d["trials"][d["indices"][0]]["params"].copy()
    p.pop("n_estimators", None)
    design = row["model"], row["meta"]["data_hash"], short._hash(p)
    return design, d["rounds"][0]


def _outputs(row):
    values = {k: row[k] for k in SCORES}
    if row["model"] in short.OWN:
        d = row["details"]
        values.update(stats=d["stats"], structure_hash=d["structure_hash"])
    return short._hash(values)


def _record(key, row, prior):
    short._keys(row, "task seed model meta details attribution logloss brier auc pred_hash cpu", key)
    require((row["task"], row["seed"], row["model"]) == key and type(row["seed"]) is int,
            key, "Journal order")
    require(short._hash(row["meta"]) == short._hash(prior["meta"]), key, "Input or split")
    d = row["details"]
    _selection(key, prior["details"], d)
    _clock(key, row["cpu"], len(d["trials"]))
    _scores(key, row, prior)


def _audit(rows, previous, decisions):
    outputs, predictions, forests = {}, {}, {}
    for key, row, prior, pick in zip(KEYS, rows, previous, decisions, strict=True):
        _record(key, row, prior)
        d = row["details"]
        expected = dict(key=list(key), winner=d["indices"][0], rounds=d["rounds"][0],
                        curves=[t["curve_hash"] for t in d["trials"]])
        require(short._hash(pick) == short._hash(expected), key, "Changed validation decision")
        for r in (prior, row):
            design, length = _refit(r)
            digest = _outputs(r)
            require(outputs.setdefault((design, length), digest) == digest, key, "Identical refit changed")
            # Distinct refits may genuinely make identical predictions.
            pred = r["meta"]["data_hash"], r["pred_hash"]
            scores = tuple(r[k] for k in ("logloss", "brier", "auc"))
            require(predictions.setdefault(pred, scores) == scores, key, "Identical predictions changed scores")
            if key[2] in short.OWN:
                forests.setdefault(design, {})[length] = r["details"]
    # Only Canopy's deterministic full-data tree sequence has these counters.
    for design, paths in forests.items():
        lengths = sorted(paths)
        for a, b in zip(lengths, lengths[1:]):
            u, v = paths[a]["stats"], paths[b]["stats"]
            require(paths[a]["structure_hash"] != paths[b]["structure_hash"]
                    and all(v[k] >= u[k] for k in v if k != "margin")
                    and v["margin"] >= u["margin"] - 1.e-12 * abs(u["margin"])
                    and v["roots"]-u["roots"] <= b-a
                    and v["edits"]-u["edits"] <= v["rebuild"]-u["rebuild"],
                    design, a, b, "Inconsistent forest extension")
    trials = [(p, q) for old, new in zip(previous, rows, strict=True)
              for p, q in zip(old["details"]["trials"], new["details"]["trials"], strict=True)]
    require(len(trials) == 293 and sum(p["evaluated"] < q["evaluated"] for p, q in trials) == 131,
            "Trial coverage")
    return rows


def check_runs():
    """Validate the 112 original fits, independently of timing-dependent trial budgets."""
    try:
        decisions = json.loads(DECISIONS.read_bytes(), object_pairs_hook=short._sorted)
        return _audit(_read(ARCHIVE.read_bytes()), _before(), decisions)
    except (OSError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Invalid study 244 archive: {exc}") from exc


if __name__ == "__main__":
    print(f"244 verified {len(check_runs())} final fits and 293 validation curves.")
