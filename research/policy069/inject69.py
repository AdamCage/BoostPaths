"""Controlled interactions on pilot designs. Never use the original response."""

import csv
import hashlib
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
STATS = HERE / "inject_tasks.csv"
LAWS = ("noise", "main", "weak", "strong", "mixed")


def _pilot():
    sys.path.insert(0, str(HERE.parent / "signal066"))
    import data66

    for _, task, x, _ in data66.tables("pilot"):
        yield task, np.ascontiguousarray(x, dtype=np.float64)


def _digest(x):
    return hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()


def _catalog(x):
    n, p = x.shape
    if not np.isfinite(x).all():
        raise ValueError("Non-finite design")
    keys, cuts = {}, {}
    for j in range(p):
        z = np.sort(x[:, j])
        sizes = np.flatnonzero(z[1:] != z[:-1]) + 1
        if not len(sizes):
            continue
        h = sizes[np.argmin(np.abs(n - 2 * sizes))]
        cuts[j] = float(z[h - 1])
        u = x[:, j] > cuts[j]
        keys[j] = np.packbits(u ^ u[0]).tobytes()
    counts = Counter(keys.values())
    keep = [j for j in cuts if counts[keys[j]] == 1]
    constants, aliases = p - len(cuts), len(cuts) - len(keep)
    if len(keep) < 2:
        return constants, aliases, cuts, ()
    bits = (x[:, keep] > [cuts[j] for j in keep]).astype(np.int32)
    both = bits.T @ bits
    freq = bits.sum(axis=0)
    one = freq[:, None] - both
    low = np.minimum.reduce([both, one, one.T, n - both - one - one.T])
    i, j = np.nonzero(np.triu((low >= 64) & (50 * low >= 9 * n), 1))
    pairs = tuple((keep[a], keep[b]) for a, b in zip(i, j, strict=True))
    return constants, aliases, cuts, pairs


def inventory():
    rows = []
    for task, x in _pilot():
        n, p = x.shape
        const, aliases, cuts, pairs = _catalog(x)
        rows.append(
            {
                "task": task,
                "n": n,
                "p": p,
                "constants": const,
                "aliases": aliases,
                "candidates": len(cuts) - aliases,
                "pairs": len(pairs),
                "band": 1 + int(p > 12) + int(p > 32),
                "priority": hashlib.sha256(("inject069/" + task).encode()).hexdigest(),
                "sha256": _digest(x),
            }
        )
    assert len({r["task"] for r in rows}) == len(rows) == 67
    eligible = sorted(
        (r for r in rows if r["pairs"]), key=lambda r: (r["priority"], r["task"])
    )
    assert len(eligible) >= 15
    selected = set()
    for band in (1, 2, 3):
        selected.update([r["task"] for r in eligible if r["band"] == band][:6])
    for r in eligible:
        if len(selected) >= 18:
            break
        selected.add(r["task"])
    for r in rows:
        r["selected"] = int(r["task"] in selected)
    return rows


def _frozen():
    with STATS.open(encoding="utf-8", newline="") as src:
        return {r["task"]: r for r in csv.DictReader(src) if r["selected"] == "1"}


def tables():
    """Yield one full design at a time in the original pilot order."""
    remaining = _frozen()
    for task, x in _pilot():
        if task in remaining:
            row = remaining.pop(task)
            assert _digest(x) == row["sha256"]
            assert x.shape == (int(row["n"]), int(row["p"]))
            yield task, x
    assert not remaining


@dataclass(frozen=True)
class History:
    task: str
    repeat: int
    stream: int
    balanced: bool
    pair: tuple[int, int]
    thresholds: tuple[float, float]
    seed: int
    x: np.ndarray
    indices: np.ndarray
    uniform: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def probabilities(self, law):
        """Return the true probabilities in training then test order."""
        h = -self.a * self.b
        g = 0.75 * (self.a + self.b)
        if law == "noise":
            return np.full(len(h), 0.5)
        if law == "main":
            return expit(g)
        if law == "weak":
            return expit(1.0 * h)
        if law == "strong":
            return expit(2.5 * h)
        if law == "mixed":
            return expit(g + 1.5 * h)
        raise ValueError(f"Unknown law {law}")

    def split(self, B, law):
        """Return training X/y, test X/probabilities, internal folds and model seed."""
        if B not in (64, 128):
            raise ValueError("B must be 64 or 128")
        prob = self.probabilities(law)
        train = self.x[self.indices[:B]]
        y = (self.uniform[:B] < prob[:B]).astype(np.int64)
        folds = []
        if min(y.sum(), B - y.sum()) >= 3:
            cv = StratifiedKFold(3, shuffle=True, random_state=self.seed)
            folds = list(cv.split(train, y))
        return train, y, self.x[self.indices[128:]], prob[128:], folds, self.seed


def make(task, X, repeat, stream, balanced=True):
    """Create one history, sharing the pair and uniforms across laws and sizes."""
    for k in (repeat, stream):
        if not isinstance(k, (int, np.integer)) or not 0 <= k < 2**32:
            raise ValueError("repeat and stream must be unsigned 32-bit integers")
    x = np.ascontiguousarray(X, dtype=np.float64)
    _, _, cuts, pairs = _catalog(x)
    if not pairs:
        raise ValueError(f"No supported pair on {task}")
    key = int.from_bytes(task.encode("utf-8"), "little")

    def draw(tag):
        return np.random.default_rng([69, tag, int(stream), int(repeat), key])

    i, j = pairs[draw(0).integers(len(pairs))]
    u = (x[:, i] > cuts[i]).astype(np.int8)
    v = (x[:, j] > cuts[j]).astype(np.int8)
    order = draw(1).permutation(len(x))
    if balanced:
        codes = 2 * u[order] + v[order]
        cells = [np.flatnonzero(codes == k) for k in range(4)]
        size = min(map(len, cells))
        positions = np.stack([cell[:size] for cell in cells])
        segments = np.split(positions, [16, 32], axis=1)
        order = order[np.concatenate([np.sort(s.ravel()) for s in segments])]
    return History(
        task=task,
        repeat=int(repeat),
        stream=int(stream),
        balanced=bool(balanced),
        pair=(i, j),
        thresholds=(cuts[i], cuts[j]),
        seed=int(draw(3).integers(1 << 30)),
        x=x,
        indices=order,
        uniform=draw(2).random(128),
        a=2 * u[order] - 1,
        b=2 * v[order] - 1,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--init", action="store_true")
    args = parser.parse_args()
    rows = inventory()
    if args.init:
        with STATS.open("x", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with STATS.open(encoding="utf-8", newline="") as src:
        assert list(csv.DictReader(src)) == [
            {k: str(v) for k, v in r.items()} for r in rows
        ]
    print("eligible", sum(bool(r["pairs"]) for r in rows), "of", len(rows))
    for r in rows:
        if r["selected"]:
            print(r["task"], r["n"], r["p"], r["pairs"])
