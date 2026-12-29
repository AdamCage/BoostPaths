"""Rebuild 070 designs and check the returned cases. No classifier is fitted."""

import argparse
import csv
import hashlib
import math
from itertools import combinations
from pathlib import Path

import laws70
import numpy as np
from sklearn.model_selection import StratifiedKFold

STATS = Path(__file__).with_name("laws_stats.csv")
LABELS = ("noise", "main", "smooth", "multi", "mixed")


def random_stream(*seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def reconstruct(mode, p):
    """Scalar transforms in source order. Map each column to its final position."""
    data = random_stream(700401, mode, p)
    e = data.normal(size=640 * p).reshape(640, p)
    z = data.normal(size=640 * 6).reshape(640, 6)
    perm = list(range(p))
    random_stream(700402, mode, p).shuffle(perm)
    size = {12: 2, 24: 3, 48: 4}[p]
    signal = [perm.index(size * j) for j in range(6)]
    x = np.empty((640, p))
    for k, src in enumerate(perm):
        j, pos = divmod(src, size)
        for i in range(len(x)):
            value = e[i, src]
            if j < 6:
                t = z[i, j]
                if mode == 1:
                    value = math.sqrt(0.65) * t + math.sqrt(0.35) * value
                elif mode == 2:
                    value = math.sqrt(0.45) * t + math.sqrt(0.55) * value
                elif mode == 3:
                    if pos == 0:
                        value = t
                    elif pos == 2:
                        value = (t * t - 1) / math.sqrt(2) + 0.4 * value
                    else:
                        value = math.sin(1.7 * t) + 0.4 * value
            if mode == 2:
                value = sum(value >= a for a in (-1.1, -0.35, 0.35, 1.1)) - 2
            x[i, k] = value
    return x, signal


def probabilities(x, signal):
    truth = {key: [] for key in LABELS}
    for row in x[:, signal]:
        a, b, c, d, e, f = [math.tanh(0.9 * t) for t in row]
        main = 1.15 * a - 0.85 * b + 0.8 * c + 0.7 * d * d - 1.03
        interaction = 2.4 * a * math.tanh(1.6 * row[1])
        truth["noise"].append(0.25)
        for key, eta in (
            ("main", main),
            ("smooth", 3.4 * a * b),
            ("multi", 3.4 * (a * b - c * d + e * f) / math.sqrt(3)),
            ("mixed", main + interaction),
        ):
            truth[key].append(1 / (1 + math.exp(-eta)))
    return {k: np.array(v) for k, v in truth.items()}


def check_interactions(p, signal):
    """Test the logit contrast for every pair, including all nuisance columns."""
    pairs = list(combinations(range(p), 2))
    design = np.zeros((len(pairs), 4, p))
    for k, (i, j) in enumerate(pairs):
        design[k, :, i] = [-1, -1, 2, 2]
        design[k, :, j] = [-1, 2, -1, 2]
    truth = [tuple(sorted(signal[i : i + 2])) for i in (0, 2, 4)]
    blocks = laws70._logits(design.reshape(-1, p), signal)
    assert tuple(blocks) == LABELS
    for law, logits in blocks.items():
        zz = logits.reshape(-1, 4)
        contrast = zz[:, 0] + zz[:, 3] - zz[:, 1] - zz[:, 2]
        support = {pairs[k] for k in np.flatnonzero(np.abs(contrast) > 1e-12)}
        expected = {"smooth": truth[:1], "mixed": truth[:1], "multi": truth}
        assert support == set(expected.get(law, ()))
        if law == "multi":
            signs = [np.sign(contrast[pairs.index(pair)]) for pair in truth]
            assert signs == [1, -1, 1]
    # Increasing the first feature must reverse its effect in the mixed law.
    i, j = signal[:2]
    box = np.zeros((4, p))
    box[:, i] = [-1, 1, -1, 1]
    box[:, j] = [-1, -1, 1, 1]
    g = laws70._logits(box, signal)
    assert g["mixed"][1] < g["mixed"][0] and g["mixed"][3] > g["mixed"][2]


def digest(*values):
    h = hashlib.sha256()
    for x in values:
        arr = np.asarray(x)
        if arr.dtype.kind == "f":
            arr = np.rint(arr * 1e9)
        h.update(np.asarray(arr.shape, dtype="<i8").tobytes())
        h.update(arr.astype("<i8").tobytes())
    return h.hexdigest()


def check_folds(x, y, folds, seed):
    assert len(folds) == 3
    ref = StratifiedKFold(3, shuffle=True, random_state=seed)
    counts = []
    for (a, v), (ar, vr) in zip(folds, ref.split(x, y), strict=True):
        assert np.array_equal(a, ar) and np.array_equal(v, vr)
        assert sorted([*a, *v]) == list(range(len(x)))
        assert np.unique(y[a]).size == np.unique(y[v]).size == 2
        counts.append(np.bincount(y[v]))
    assert sorted(k for _, v in folds for k in v) == list(range(len(x)))
    assert np.ptp(counts, axis=0).max() <= 1
    return int(np.min(counts))


def entropy(p):
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def check():
    cases = laws70.cases()
    matrices, permutations, seeds, rows = set(), set(), set(), []
    for mode, name in enumerate(("ind", "block", "ordinal", "proxy")):
        for p in (12, 24, 48):
            source, signal = reconstruct(mode, p)
            matrices.add(digest(source))
            assert np.unique(source, axis=0).shape == source.shape
            assert np.ptp(source, axis=0).min() > 0
            check_interactions(p, signal)
            probs = probabilities(source, signal)
            mirror = source.copy()
            mirror[:, signal[::2]] *= -1
            inverted = laws70._logits(mirror, signal)
            for law in ("smooth", "multi"):
                comp = 1 / (1 + np.exp(-inverted[law]))
                np.testing.assert_allclose(comp + probs[law], 1, rtol=0, atol=1e-14)
            for rep in (0, 1):
                order = np.arange(640)
                random_stream(700403, mode, p, rep).shuffle(order)
                permutations.add(digest(order))
                uniform = random_stream(700404, mode, p, rep).uniform(size=128)
                expected_seed = int(random_stream(700405, mode, p, rep).integers(2**30))
                seeds.add(expected_seed)
                for law in LABELS:
                    truth = probs[law][order]
                    labels = uniform < truth[:128]
                    for b in (128, 64):
                        case = next(cases)
                        task, kind, r, size, x, y, test, pr, folds, seed = case
                        assert (task, kind, r, size) == (name + str(p), law, rep, b)
                        assert isinstance(seed, int) and seed == expected_seed
                        assert x.shape == (b, p) and test.shape == (512, p)
                        assert y.shape == (b,) and pr.shape == (512,)
                        assert x.dtype == test.dtype == pr.dtype == np.float64
                        assert y.dtype == np.int64 and set(y) == {0, 1}
                        assert all(a.flags.c_contiguous for a in (x, y, test, pr))
                        assert np.all((0 < pr) & (pr < 1))
                        for got, expected in (
                            (x, source[order[:b]]),
                            (test, source[order[128:]]),
                            (pr, truth[128:]),
                        ):
                            np.testing.assert_allclose(
                                got, expected, rtol=0, atol=1e-14
                            )
                        assert np.array_equal(y, labels[:b])
                        small = check_folds(x, y, folds, seed)
                        h = entropy(pr).mean()
                        gain = entropy(pr.mean()) - h
                        assert abs(gain) < 1e-14 if law == "noise" else gain > 0
                        rows.append(
                            {
                                "task": task,
                                "law": law,
                                "repeat": r,
                                "B": b,
                                "p": p,
                                "seed": seed,
                                "ones": int(y.sum()),
                                "smallest_validation_class": small,
                                "test_n": len(pr),
                                "mean_p": f"{pr.mean():.10f}",
                                "entropy": f"{h:.10f}",
                                "gap_to_constant": f"{max(gain, 0):.10f}",
                                "sha256": digest(
                                    x,
                                    y,
                                    test,
                                    pr,
                                    seed,
                                    *(a for pair in folds for a in pair),
                                ),
                            }
                        )
    assert next(cases, None) is None and len(rows) == 240
    assert len(matrices) == 12 and len(permutations) == len(seeds) == 24
    assert len({r["sha256"] for r in rows}) == len(rows)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--init", action="store_true")
    args = cli.parse_args()
    results = check()
    if args.init:
        with STATS.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=list(results[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(results)
    with STATS.open(encoding="utf-8", newline="") as src:
        assert list(csv.DictReader(src)) == [
            {k: str(v) for k, v in r.items()} for r in results
        ]
    print("Verified 12 matrices, 24 permutations and", len(results), "cases")
