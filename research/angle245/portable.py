"""Two portable AnglePath models. Only --build and --refit need the ML environment.

At the project root set PYTHONPATH=src and run python -m research.angle245.portable
with --build once, or --refit to compare a fresh training run with the saved model.
python -BS research/angle245/portable.py checks the export using stdlib only.
"""
import argparse
from bisect import bisect_left
from gzip import compress, decompress
from hashlib import sha256
import json
from math import comb, fsum, isfinite, log
from pathlib import Path
from struct import pack


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/245"
MODEL = OUT / "angle.json.gz"
LOCK = OUT / "refit.json"
FITS = OUT / "fits.jsonl"
SEED = 245011
TASKS = ("nino", "video")
NAMES = {
    "nino": ["year", "day_of_year", "latitude", "longitude_east", "mer_winds",
             "humidity", "air_temperature", "sea_surface_temperature"],
    "video": ["duration", "bitrate", "bitrate(video)", "height", "width", "frame rate",
              "frame rate(est.)"],
}
# Hand-constructed illustrations, never selected by a prediction or observed label.
PROBES = {
    "nino": [
        [1992, 115, -2.317, 169.6, 1.5, 81, 27.1, 28.5],
        [1995, 252, 5.283, 235.7, -3.4, 76, 24.9, 25.8],
        [1989, 39, 0.427, 188.2, 4.1, 89, 29.1, 29.7],
        [1994, 194, -4.113, 204.4, -1.6, -999, 25.5, -999],
    ],
    "video": [
        [65, 451, 360, 640, 360, 25, 24.983],
        [242, 938, 810, 854, 480, 29.97, 29.943],
        [915, 2750, 2490, 1280, 720, 23.976, 23.967],
        [34, 182, 136, 320, 240, 15, 14.989],
    ],
}
# Slot and number of trees in refit.json, depth and training totals in sources.md.
SELECTED = {"nino": ("E", 68, 8, 122034, 17897), "video": ("A", 48, 6, 104622, 16334)}


def _check(condition, detail):
    if not condition:
        raise ValueError(detail)


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def winners():
    lock = json.loads(LOCK.read_bytes())
    keys = {}
    for task, (slot, count, *_) in SELECTED.items():
        key = [task, SEED, "angle", slot]
        decision, = (r for r in lock["decisions"] if r["key"][:3] == key[:3])
        fit, = (r for r in lock["refits"] if r["key"] == key)
        _check(decision["key"] == key and fit["origin"] == 245
               and decision["rounds"] == fit["rounds"] == count
               and fit["curve"] == decision["curves"][decision["slots"].index(slot)],
               f"Wrong validation choice for {task}")
        keys[task] = tuple(key)
    return keys


def _bins(doc, x):
    if len(x) != len(doc["names"]) or not all(_number(v) for v in x):
        raise ValueError("Expected one finite input per field")
    return [bisect_left(c, v) for c, v in zip(doc["thresholds"], x, strict=True)]


def _predict(doc, bins):
    total = doc["intercept"]
    for rules, values in zip(doc["rules"], doc["values"], strict=True):
        node = 0
        while node < len(rules) and rules[node][0] >= 0:
            a, u, b, v, code = rules[node]
            offset = 2*(bins[a] > u) + (bins[b] > v)
            node = 2*node + 1 + ((code >> offset) & 1)
        total += values[node]
    return total


def portable(doc, x):
    """Raw logit, preserving order of binary64 additions and strict thresholds."""
    return _predict(doc, _bins(doc, x))


def _coalitions(x, ref):
    for mask in range(1 << len(x)):
        yield [a if mask & (1 << j) else ref[j] for j, a in enumerate(x)]


def _game(doc, x, ref):
    return [_predict(doc, z) for z in _coalitions(_bins(doc, x), _bins(doc, ref))]


def _shapley(game, d):
    return [fsum((game[s | (1 << j)] - game[s]) / (d*comb(d-1, s.bit_count()))
                 for s in range(1 << d) if not s & (1 << j)) for j in range(d)]


def explain(doc, x, reference):
    """Single-reference Shapley values from all coalitions, in logit units."""
    game = _game(doc, x, reference)
    return game[0], _shapley(game, len(x))


def structure_hash(doc):
    """Recreate the registered digest of the C-contiguous arrays without NumPy."""
    h = sha256()

    def put(shape, dtype, code, blocks):
        h.update(str((shape, dtype)).encode())
        for row in blocks:
            h.update(pack(f"<{len(row)}{code}", *row))

    n, m = len(doc["rules"]), len(doc["rules"][0])
    put((n, m, 5), "<i4", "i", (r for tree in doc["rules"] for r in tree))
    put((n, 2*m+1), "<f8", "d", doc["values"])
    for c in doc["thresholds"]:
        put((len(c),), "<f8", "d", [c])
    return h.hexdigest()


def _probe_hash(blocks):
    h = sha256()
    for scores in blocks:
        h.update(pack(f"<{len(scores)}d", *scores))
    return h.hexdigest()


def _validate(task, doc, key):
    slot, n, depth, rows, positive = SELECTED[task]
    p, m = len(NAMES[task]), (1 << depth)-1
    _check(set(doc) == {"key", "names", "ranges", "probes", "thresholds", "rules", "values",
                        "intercept", "structure_hash", "probe_hash"}, "Unexpected export fields")
    _check(tuple(doc["key"]) == key and doc["key"][-1] == slot and doc["names"] == NAMES[task]
           and doc["probes"] == PROBES[task], "Wrong fields, model or synthetic probes")
    _check(_number(doc["intercept"]) and
           abs(doc["intercept"] - log(positive/(rows-positive))) < 1.e-14, "Bad intercept")
    _check(len(doc["thresholds"]) == len(doc["ranges"]) == p, "Wrong predictor width")
    for j, (c, bound) in enumerate(zip(doc["thresholds"], doc["ranges"], strict=True)):
        lo, hi = bound
        _check(_number(lo) and _number(hi) and lo < hi and 0 < len(c) <= 127 and
               all(_number(u) and (lo <= u < hi or
                   (task == "nino" and j >= 5 and u == -999)) for u in c)
               and c == sorted(set(c)), "Invalid cuts or training bounds")
    _check(len(doc["rules"]) == len(doc["values"]) == n, "Wrong tree count")
    for rules, values in zip(doc["rules"], doc["values"], strict=True):
        _check(len(rules) == m and len(values) == 2*m+1 and all(map(_number, values)),
               "Invalid node array")
        active = {0}
        for i, rule in enumerate(rules):
            _check(len(rule) == 5 and all(type(z) is int for z in rule), "Invalid node type")
            if rule == [-1]*5:
                continue
            a, u, b, v, mask = rule
            _check(i in active and 0 <= a < p and 0 <= b < p and
                   0 <= u < len(doc["thresholds"][a]) and 0 <= v < len(doc["thresholds"][b])
                   and ((mask == 12 and a == b and u == v) or
                        (mask in (1, 2, 4, 6, 8) and a != b)), "Invalid gate")
            active.update((2*i+1, 2*i+2))
        _check(all(i in active or y == 0 for i, y in enumerate(values)), "Unreachable value")
    _check(structure_hash(doc) == doc["structure_hash"], "Structure hash mismatch")
    probes = doc["probes"]
    games = [_game(doc, x, probes[0]) for x in probes]
    _check(_probe_hash(games) == doc["probe_hash"], "Synthetic coalition digest mismatch")
    for game in games:
        _check(abs(game[-1] - game[0] - fsum(_shapley(game, p))) < 1.e-12, "Shapley efficiency")


def _archive(models, keys):
    """Read only key, tree hash and count for the two designated models."""
    found = set()
    with FITS.open("rb") as stream:
        for line in stream:
            record = json.loads(line)
            key = tuple(record["key"])
            task = key[0]
            if key != keys.get(task):
                continue
            _check(task not in found and record["rounds"] == len(models[task]["rules"])
                   and record["tree"]["structure_hash"] == models[task]["structure_hash"],
                   f"Refit mismatch for {task}")
            found.add(task)
    _check(found == set(TASKS), "Missing registered model")


def check(models, *, require_journal=False):
    keys = winners()
    _check(set(models) == set(TASKS), "Unexpected model set")
    for task in TASKS:
        _validate(task, models[task], keys[task])
    if require_journal or FITS.exists():
        _archive(models, keys)


def load():
    models = json.loads(decompress(MODEL.read_bytes()))
    check(models)
    return models


def verify(*, require_journal=False):
    models = json.loads(decompress(MODEL.read_bytes()))
    check(models, require_journal=require_journal)
    return {t: len(models[t]["rules"]) for t in TASKS}


def refit():
    """Only these two preselected fits. No scoring on held-out rows."""
    import numpy as np
    from research.angle245 import run

    pool, _ = run.inputs()
    models = {}
    for task, key in winners().items():
        trial = pool[key]["trial"]
        x, y = run.fresh.registered(task, SEED)[:2]
        _check(tuple(NAMES[task]) == run.fresh.data.FIELDS[task] and
               trial["rounds"] == SELECTED[task][1], "Different trial or feature order")
        fitted, _, _ = run.refit("angle", trial, (x, y))
        bounds = []
        for column in x.T:
            obs = column[column != -999]
            bounds.append([float(obs.min()), float(obs.max())])
        probes = PROBES[task]
        _check(all(not np.any(np.all(x == v, axis=1)) for v in probes),
               "A constructed example duplicates a training profile")
        # No observed predictions are archived. The digest covers synthetic hybrids only.
        games = [fitted.decision_function(list(_coalitions(v, probes[0]))) for v in probes]
        doc = dict(key=list(key), names=NAMES[task], ranges=bounds, probes=probes,
                   thresholds=[c.tolist() for c in fitted.thresholds_],
                   rules=fitted.rules_.tolist(), values=fitted.values_.tolist(),
                   intercept=float(fitted.intercept_), structure_hash=run.structure(fitted)["structure_hash"],
                   probe_hash=_probe_hash(games))
        base, phi = fitted.explain(probes, reference=probes[0])
        for v, expected in zip(probes, phi, strict=True):
            actual, values = explain(doc, v, probes[0])
            _check(abs(actual-base) < 1.e-12, "Reference mismatch")
            np.testing.assert_allclose(values, expected, rtol=0., atol=1.e-12)
        models[task] = doc
    check(models)
    return compress(json.dumps(models, allow_nan=False, separators=(",", ":")).encode(),
                    compresslevel=9, mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Train and save two selected models once")
    mode.add_argument("--refit", action="store_true", help="Regenerate and compare, without writing")
    args = parser.parse_args()
    if args.build:
        if MODEL.exists():
            raise FileExistsError(MODEL)
        blob = refit()
        with MODEL.open("xb") as file:
            file.write(blob)
    elif args.refit:
        _check(decompress(refit()) == decompress(MODEL.read_bytes()), "Different regenerated model")
    print("Verified", verify(), "journal", "checked" if FITS.exists() else "pending")


if __name__ == "__main__":
    main()
