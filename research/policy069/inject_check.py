"""Reconstruct the admissible pairs, row design and labels without fitting a model."""

import argparse
import csv
import hashlib
from collections import defaultdict
from itertools import combinations

import inject69 as inj
import numpy as np

STREAM = 690010
REPS = 8


def independent_pairs(x):
    """Direct contingency tables, independent of the catalog matrix products."""
    partitions = defaultdict(list)
    bits, cuts = {}, {}
    for j, column in enumerate(x.T):
        z, counts = np.unique(column, return_counts=True)
        if len(z) == 1:
            continue
        cumulative = counts.cumsum()[:-1]
        # Ties on opposite sides of the median must be broken exactly.
        index = min(
            range(len(cumulative)),
            key=lambda t: abs(int(cumulative[t]) - len(x) / 2),
        )
        cuts[j] = z[index]
        bits[j] = column > cuts[j]
        lower = bits[j] if bits[j][0] else ~bits[j]
        partitions[lower.tobytes()].append(j)
    keep = sorted(v[0] for v in partitions.values() if len(v) == 1)
    pairs = []
    for i, j in combinations(keep, 2):
        counts = np.bincount(bits[i] * 2 + bits[j], minlength=4)
        if counts.min() >= max(64, 0.18 * len(x)):
            pairs.append((i, j))
    return cuts, tuple(pairs), len(keep)


def proxies(x, h, pair):
    """Maximum absolute Pearson association over non-trivial binary cuts."""
    code = h.astype(float) - h.mean()
    den = np.linalg.norm(code)
    assert den > 0
    result = np.zeros(x.shape[1])
    n = len(x)
    for j, v in enumerate(x.T):
        perm = np.argsort(v, kind="stable")
        z = v[perm]
        k = np.flatnonzero(z[1:] != z[:-1]) + 1
        k = k[(20 * k >= n) & (20 * (n - k) >= n)]
        if len(k):
            scores = np.abs(np.cumsum(code[perm])[k - 1])
            result[j] = (scores / (np.sqrt(k * (1 - k / n)) * den)).max()
    assert result.max() <= 1 + 1e-12
    other = np.delete(result, pair)
    return result.max(), other.max(initial=0.0)


def verify_split(item, x, a, b, law, B):
    train, y, test, prob, folds, seed = item.split(B, law)
    assert seed == item.seed
    assert train.flags.c_contiguous and test.flags.c_contiguous
    assert train.dtype == test.dtype == prob.dtype == np.float64 and y.dtype == np.int64
    assert np.array_equal(train, x[:B]) and np.array_equal(test, x[128:])
    main = 0.75 * a + 0.75 * b
    interaction = np.where(a != b, 1.0, -1.0)
    logit = {
        "noise": np.zeros(len(x)),
        "main": main,
        "weak": interaction,
        "strong": interaction * 2.5,
        "mixed": main + interaction * 1.5,
    }[law]
    truth = 1 / (1 + np.exp(-logit))
    np.testing.assert_allclose(prob, truth[128:], rtol=0, atol=2e-16)
    assert np.array_equal(y, item.uniform[:B] < truth[:B])
    minority = int(min(y.sum(), B - y.sum()))
    if minority < 3:
        assert not folds
    else:
        assert len(folds) == 3
        labels = []
        for fit, valid in folds:
            assert sorted([*fit, *valid]) == list(range(B))
            assert np.unique(y[fit]).size == np.unique(y[valid]).size == 2
            labels.append(np.bincount(y[valid]))
        assert sorted(j for _, valid in folds for j in valid) == list(range(B))
        assert np.ptp(labels, axis=0).max() <= 1
    return y, prob


def check_history(item, source, counts):
    ii = item.indices
    assert np.unique(ii).size == len(ii) and 0 <= ii.min() <= ii.max() < len(source)
    x = source[ii]
    i, j = item.pair
    a = np.where(x[:, i] > item.thresholds[0], 1, -1)
    b = np.where(x[:, j] > item.thresholds[1], 1, -1)
    assert np.array_equal(a, item.a) and np.array_equal(b, item.b)
    assert len(x) >= 256
    h = -a * b
    c = 2 * (a == 1) + (b == 1)
    result = {
        "task": item.task,
        "repeat": item.repeat,
        "balanced": int(item.balanced),
        "i": i,
        "j": j,
        "cut_i": item.thresholds[0],
        "cut_j": item.thresholds[1],
        "seed": item.seed,
        "n_test": len(x) - 128,
    }
    for name, sl in [
        ("64", slice(64)),
        ("128", slice(128)),
        ("test", slice(128, None)),
    ]:
        sizes = np.bincount(c[sl], minlength=4)
        result["min_" + name] = sizes.min()
        if item.balanced:
            assert np.ptp(sizes) == 0
            assert not any(v[sl].sum() for v in (a, b, h, a * h, b * h))
    for name, v in (("bias", h), ("ha", h * a), ("hb", h * b)):
        result[name] = abs(v[128:].mean())
    result["proxy"], result["other_proxy"] = proxies(x[128:], h[128:], item.pair)
    for law in inj.LAWS:
        y64, p64 = verify_split(item, x, a, b, law, 64)
        y128, p128 = verify_split(item, x, a, b, law, 128)
        assert np.array_equal(y128[:64], y64) and np.array_equal(p64, p128)
        for y in (y64, y128):
            counts[int(item.balanced), law, len(y)].append(int(y.sum()))
    return result


def rows():
    checks, counts = [], defaultdict(list)
    with inj.STATS.open(encoding="utf-8", newline="") as src:
        stored = {r["task"]: r for r in csv.DictReader(src)}
    selected = set()
    seen = set()
    for task, x in inj._pilot():
        assert task not in seen and np.isfinite(x).all()
        seen.add(task)
        cuts, pairs, keep = independent_pairs(x)
        row = stored[task]
        assert hashlib.sha256(x.astype("<f8").tobytes()).hexdigest() == row["sha256"]
        assert (
            row["priority"] == hashlib.sha256(b"inject069/" + task.encode()).hexdigest()
        )
        assert int(row["band"]) == (
            1 if x.shape[1] <= 12 else 2 if x.shape[1] <= 32 else 3
        )
        assert int(row["pairs"]) == len(pairs)
        assert int(row["constants"]) == x.shape[1] - len(cuts)
        assert int(row["aliases"]) == len(cuts) - keep
        assert pairs == inj._catalog(x)[3]
        if row["selected"] != "1":
            continue
        selected.add(task)
        for r in range(REPS):
            y = inj.make(task, x, r, STREAM)
            z = inj.make(task, x, r, STREAM, balanced=False)
            assert y.balanced and not z.balanced
            key = int.from_bytes(task.encode("utf-8"), "little")
            seed = [69, 0, STREAM, r, key]
            ix = np.random.default_rng(seed).choice(len(pairs))
            assert y.pair == z.pair == pairs[ix]
            i, j = y.pair
            assert 0 <= i < j < x.shape[1]
            assert y.thresholds == z.thresholds == (cuts[i], cuts[j])
            assert y.seed == z.seed and np.array_equal(y.uniform, z.uniform)
            assert np.array_equal(
                z.indices,
                np.random.default_rng([69, 1, STREAM, r, key]).permutation(len(x)),
            )
            # Independently assign each row its within-cell rank and segment.
            rank = np.zeros(len(x), dtype=int)
            cells = np.zeros(4, dtype=int)
            for idx in z.indices:
                cell = 2 * int(x[idx, i] > cuts[i]) + int(x[idx, j] > cuts[j])
                rank[idx] = cells[cell]
                cells[cell] += 1
            expected = []
            for lo, hi in [(0, 16), (16, 32), (32, cells.min())]:
                expected += [idx for idx in z.indices if lo <= rank[idx] < hi]
            assert np.array_equal(y.indices, expected)
            for item in (y, z):
                checks.append(check_history(item, x, counts))
    assert seen == set(stored) and len(seen) == 67
    for width in ("1", "2", "3"):
        order = sorted(
            (r["priority"], task)
            for task, r in stored.items()
            if r["band"] == width and int(r["pairs"]) > 0
        )
        assert {k for _, k in order[:6]} == {
            k for k in selected if stored[k]["band"] == width
        }
    summary = []
    for (balanced, law, b), pos in counts.items():
        minor = np.minimum(pos, b - np.asarray(pos))
        summary.append(
            {
                "balanced": balanced,
                "law": law,
                "B": b,
                "histories": len(pos),
                "min_positive": min(pos),
                "max_positive": max(pos),
                "min_minority": minor.min(),
                "fallbacks": np.sum(minor < 3),
                "mean_positive_fraction": np.mean(pos) / b,
            }
        )
    assert len(checks) == 18 * REPS * 2 and len(summary) == 20
    return checks, summary


def write_or_check(path, results, init):
    def fmt(key, x):
        if key in ("cut_i", "cut_j"):
            return repr(float(x))
        return format(x, ".14g") if isinstance(x, (float, np.floating)) else str(x)

    formatted = [{k: fmt(k, v) for k, v in row.items()} for row in results]
    if init:
        with path.open("x", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(
                dest, fieldnames=list(formatted[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(formatted)
    with path.open(encoding="utf-8", newline="") as src:
        assert list(csv.DictReader(src)) == formatted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", action="store_true")
    args = parser.parse_args()
    checks, summary = rows()
    write_or_check(inj.HERE / "inject_checks.csv", checks, args.init)
    write_or_check(inj.HERE / "inject_laws.csv", summary, args.init)
    print(
        len(checks), "designs,", sum(t["histories"] for t in summary), "splits checked"
    )
