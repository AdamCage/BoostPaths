"""Post hoc, label-free pair support diagnostic for the frozen CARTE roles.

One record per screened field pair and fold, regardless of split use. Training
counts exclude the complete input profile, test counts use all training rows.
Rates weight rows except train_profile_unsupported, which weights distinct
training profiles equally. The macro summary weights pairs within fold, then
folds within task, then tasks equally. No out-of-sample scores enter.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import combinations
from math import isqrt
from statistics import fmean

import numpy as np

from research.capped246.data import digest
from research.carte258 import ledger as l
from research.carte258.ledger import require


OUT = l.OUT / "shift.csv"
RATES = ("train_profile_unsupported", "train_supported", "test_supported", "support_change",
         "test_unknown_either", "test_new_combo", "test_new_given_known")


def _inputs(task, j, role, info):
    """Verify the entire archive against the lock and extract x only."""
    blob = (l.CACHE / "arrays" / f"{task}-{j}-{role}.npz").read_bytes()
    require(sha256(blob).hexdigest() == info["sha256"][role], "Changed role array")
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        x = archive["x"]
    require(x.shape == (info["n"][role], info["width"]) and x.dtype == np.float64
            and np.isfinite(x).all(), "Invalid input matrix")
    return x


def _screen(profiles, n, cats, limit):
    """Independent replay of 257's training screen on one column per field."""
    widths = {i: len(np.unique(profiles[:, i])) for i in cats}
    threshold = min(64, isqrt(n))
    candidates = []
    for a, b in combinations(sorted(cats), 2):
        largest = max(widths[a], widths[b])
        if largest < 3:
            continue
        counts = np.unique(profiles[:, [a, b]], axis=0, return_counts=True)[1]
        recurring = int((counts > 1).sum())
        if recurring and len(counts) > max(largest, threshold):
            candidates.append((-recurring, a, b))
    return [[a, b] for _, a, b in sorted(candidates)[:limit]]


def _rates(profiles, multiplicity, test, a, b):
    """Decompose test rows into seen, unseen with known keys, and unknown keys."""
    cells = np.vstack((profiles[:, [a, b]], test[:, [a, b]]))
    keys, ids = np.unique(cells, axis=0, return_inverse=True)
    tr, te = np.split(ids.reshape(-1), [len(profiles)])
    counts = np.bincount(tr, minlength=len(keys))
    # A joint cell survives removal of a complete profile iff another profile
    # shares it. Duplicate rows affect the row average, never this test.
    unsupported = counts[tr] == 1
    train_rate = float(np.average(~unsupported, weights=multiplicity))
    seen = counts[te] > 0
    unknown_a = ~np.isin(test[:, a], profiles[:, a])
    unknown_b = ~np.isin(test[:, b], profiles[:, b])
    either = unknown_a | unknown_b
    known = int((~either).sum())
    new = int((~either & ~seen).sum())
    require(new + int(seen.sum()) == known, "Inconsistent support partition")
    return dict(train_profile_unsupported=float(unsupported.mean()), train_supported=train_rate,
                test_supported=float(seen.mean()), support_change=float(seen.mean())-train_rate,
                test_unknown_left=float(unknown_a.mean()), test_unknown_right=float(unknown_b.mean()),
                test_unknown_either=float(either.mean()), test_both_known_rows=known,
                test_new_combo_rows=new, test_new_combo=new/len(test),
                test_new_given_known=new/known if known else None)


def _fold(task, j, info, grid, structures):
    x = _inputs(task, j, 0, info)
    profiles, counts = np.unique(x, axis=0, return_counts=True)
    limit = grid[0]["max_pairs"]
    pairs = _screen(profiles, len(x), info["cats"], limit)
    require(pairs and len(grid) == len(structures) == 6 and
            all(p["max_pairs"] == limit for p in grid) and
            all(s["pairs"] == pairs for s in structures), "Unexpected LoomBoost pair screen")
    test = _inputs(task, j, 2, info)
    hashes = dict(train_x_sha256=digest(x), test_x_sha256=digest(test))
    for rank, (a, b) in enumerate(pairs, 1):
        yield dict(task=task, fold=j, rank=rank, left=info["fields"][a], right=info["fields"][b],
                   train_rows=len(x), train_profiles=len(profiles), test_rows=len(test),
                   **_rates(profiles, counts, test, a, b), **hashes)


def rows():
    require(l.LOCK.is_file(), "Missing validation lock")
    doc = l.plan()
    require(l.encode(l.decisions(doc, l.read(l.TRIALS))) == l.LOCK.read_bytes(),
            "Changed validation lock")
    fits = l.read(l.FITS)
    require(list(fits) == l.keys(), "Evaluation coverage")
    for t, folds in doc["meta"].items():
        for j, info in enumerate(folds):
            yield from _fold(t, j, info, doc["grid"][t][j]["loom"], fits[t, j, "loom"]["structure"])


def _mean(records):
    # Never silently drop a pair with an empty conditional denominator.
    return {k: fmean(r[k] for r in records) if all(r[k] is not None for r in records)
            else None for k in RATES}


def summary(records):
    tasks = {}
    for t in l.TASKS:
        folds = [_mean([r for r in records if r["task"] == t and r["fold"] == j]) for j in range(3)]
        tasks[t] = _mean(folds)
    return dict(**tasks, macro=_mean(tasks.values()))


def run(check=False):
    data = list(rows())
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    blob = stream.getvalue().encode("utf-8")
    if check:
        require(OUT.read_bytes() == blob, "Pair support CSV mismatch")
    else:
        l.save(OUT, blob)
    print(len(data), "pairs across folds, SHA-256", sha256(blob).hexdigest())
    print("task", *RATES)
    for name, row in summary(data).items():
        print(name, *("NA" if row[k] is None else f"{row[k]:.6f}" for k in RATES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Regenerate in memory and verify CSV bytes")
    run(**vars(parser.parse_args()))
