"""Post hoc SHAP ablation and equal-width placebo. See research/ablation.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import cycle2, transfer, shift
from .cli import dump, sha
from .metrics import recall

PUBLIC = Path("results/005")
CREDIT = Path("results/006")
KEY = (*transfer.KEYS, "n_high")
PLACEBOS = tuple(f"placebo_{n}" for n in range(1, 6))
BLOCKS = {m: transfer.METHODS[m] for m in ("base", "support")}
BLOCKS["reduced"] = ("score", "distance", "bag")
BLOCKS["lean"] = (*BLOCKS["reduced"], "leaves")
BLOCKS.update({m: (*BLOCKS["base"], m) for m in PLACEBOS})


def extend(blocks, key):
    """Shuffle rows of the whole leaf block, independently for each group."""
    leaves = blocks["leaves"]
    result = dict(blocks)
    for name in PLACEBOS:
        seed = hashlib.sha256(json.dumps([key, name]).encode()).digest()[:8]
        result[name] = np.random.default_rng(int.from_bytes(seed, "big")).permutation(leaves)
    return result


def _fit(task):
    cfg, key = task
    dataset, algo, n, rep, high = key
    q = cfg["queries"]
    source_n = 700 if dataset == "credit" else n
    train, labels = [], []
    for src in transfer.source_keys(cfg, (dataset, algo, source_n, rep)):
        with np.load(transfer.panel_file(PUBLIC, src), allow_pickle=False) as arrays:
            train.append(extend(transfer.ranked_blocks(arrays, q), (*src, -1)))
            labels.append(transfer.ranks(transfer.dispersion(cfg, arrays["logits"])))
    if dataset == "credit":
        with np.load(shift._path(CREDIT, (algo, rep, high)), allow_pickle=False) as arrays:
            blocks = {b: arrays["block_" + b] for b in transfer.WIDTH}
    else:
        with np.load(transfer.panel_file(PUBLIC, key[:4]), allow_pickle=False) as arrays:
            blocks = {b: arrays[b] for b in transfer.WIDTH}
    query = extend(transfer.ranked_blocks(blocks, q), key)
    X = {b: np.vstack([v[b] for v in train]) for b in train[0]}
    y = np.concatenate(labels)
    seed = int(np.random.SeedSequence([cfg["seed"], source_n, rep, 5]).generate_state(1)[0])
    result = []
    for names in BLOCKS.values():
        model = ExtraTreesRegressor(n_jobs=1, random_state=seed, **cfg["regressor"])
        model.fit(np.column_stack([X[b] for b in names]), y)
        result.append(model.predict(np.column_stack([query[b] for b in names])))
    return key, np.column_stack(result)


def _records(path):
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def _panel(rows, n):
    return [next(rows) for _ in range(n)]


def _evaluate(tasks, predictions):
    public = _records(PUBLIC / "scores.csv")
    credit = _records(CREDIT / "shift_rows.csv")
    metrics = []
    for (cfg, key), (observed, values) in zip(tasks, predictions, strict=True):
        if (key != observed or values.shape != (cfg["queries"], len(BLOCKS))
                or not np.isfinite(values).all() or np.min(values) < 0 or np.max(values) > 1):
            raise ValueError(f"Incorrect ablation scores {key}")
        shifted = key[0] == "credit"
        original = _panel(credit if shifted else public, len(values))
        for i, row in enumerate(original):
            actual = (row.get("dataset", "credit"), row["algorithm"], int(row.get("n_train", key[2])),
                      int(row["replicate"]), int(row.get("n_high", -1)))
            if actual != key or int(row["row"]) != i:
                raise ValueError("Unexpected order of original scores")
        control = np.array([[float(r["base"]), float(r["support"])] for r in original])
        np.testing.assert_array_equal(values[:, :2], control)
        for target in (["instability", "error"] if shifted else ["instability"]):
            y = np.array([float(r[target]) for r in original])
            row = dict(zip(KEY, key))
            row["target"] = target
            for name, scores in zip(BLOCKS, values.T, strict=True):
                row[name] = recall(y, scores)
            row["placebo_mean"] = float(np.mean([row[m] for m in PLACEBOS]))
            for a, b in (("lean", "reduced"), ("lean", "support"), ("support", "placebo_mean")):
                row[f"{a}_minus_{b}"] = row[a] - row[b]
            metrics.append(row)
    if next(credit, None) or next(public, None):
        raise ValueError("Unused original scores")
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(metrics[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(metrics)
    return stream.getvalue().encode()


def _load_scores(path, tasks):
    rows = _records(path)
    for cfg, key in tasks:
        batch = _panel(rows, cfg["queries"])
        for i, row in enumerate(batch):
            expected = list(map(str, (*key, i)))
            if list(row.values())[:6] != expected or list(row) != [*KEY, "row", *BLOCKS]:
                raise ValueError("Invalid ablation score table")
        yield key, np.asarray([[r[name] for name in BLOCKS] for r in batch], float)
    if next(rows, None):
        raise ValueError("Unexpected extra rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/ablation"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    for ident, root in (("005", PUBLIC), ("006", CREDIT)):
        cycle2.verify(ident, root)
    cfg = cycle2._read(Path("experiments/005.json"))
    other = cycle2._read(Path("experiments/006.json"))
    tasks = [(cfg, (*k, -1)) for k in transfer.panels(cfg)]
    tasks.extend((cfg, ("credit", a, other["n_train"], r, h)) for a, r, h in shift._panels(other))
    out = args.out
    scores, metrics = out / "scores.csv", out / "metrics.csv"
    if not args.verify:
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Expected empty directory")
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            with scores.open("x", encoding="utf-8", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow((*KEY, "row", *BLOCKS))
                for key, values in pool.map(_fit, tasks):
                    writer.writerows((*key, i, *row) for i, row in enumerate(values.tolist()))
    table = _evaluate(tasks, _load_scores(scores, tasks))
    if not args.verify:
        metrics.write_bytes(table)
    elif table != metrics.read_bytes():
        raise ValueError("Ablation metrics differ")
    inputs = [Path("research/ablation.md"), Path("src/boostpaths/ablation.py"),
              PUBLIC / "manifest.json", CREDIT / "manifest.json"]
    manifest = dict(status="post_hoc", panels=len(tasks), controls="matched",
                    inputs={p.as_posix(): sha(p) for p in inputs},
                    files={p.name: sha(p) for p in (scores, metrics)})
    if args.verify:
        if manifest != cycle2._read(out / "manifest.json"):
            raise ValueError("Ablation manifest differs")
    else:
        dump(out / "manifest.json", manifest)
    print("Matched base and support for", len(tasks), "panels")


if __name__ == "__main__":
    main()
