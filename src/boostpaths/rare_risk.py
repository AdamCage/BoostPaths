"""056. Rare-event sensitivity with nested labels, common test rows and paired SEs.

Run with python -m boostpaths.rare_risk run --out results/056 --jobs 8.
Verify recomputes all summaries from the saved model-level scores without refitting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import noise_tree


REPS = 64
TEST = 16384
SIZES = (128, 512)
STEPS = (5, 20, 40, 80)
THRESHOLD = 1.2815515655446004
# Target marginal rate -> (inside probability, outside probability).
RATES = {.01: (.082, .002), .05: (.41, .01), .20: (.74, .14)}
METHODS = ("plain", "shared", "independent", "uniform", "extra", "delete", "delete_half", "jeffreys")
PAIRS = (("shared", "plain"), ("shared", "extra"), ("delete", "plain"), ("delete", "extra"))
STRATA = ("all", "0", "1-4", "5+")
METRICS = ("loss", "loss_in", "loss_out", "bias", "bias_in", "bias_out",
           "abs_bias", "abs_bias_in", "abs_bias_out", "q90_in", "constant",
           "x0_used", "x0_share", "x0_splits", "splits", "trees")
RUNS, MEANS, PAIR_FILE = "rare_runs.csv.gz", "rare_means.csv", "rare_pairs.csv"


def draw(rep):
    """Draw all X first, then one vector of uniforms shared across the three risks."""
    if not 0 <= rep < REPS:
        raise ValueError("Invalid history")
    rng = np.random.default_rng(56800000 + rep)
    full = rng.normal(size=(max(SIZES) + TEST, 10))
    return full[:max(SIZES)], full[max(SIZES):], rng.random(max(SIZES))


def probability(inside, rate):
    return np.where(inside, *RATES[rate])


def stratum(events):
    if events < 0:
        raise ValueError("Negative event count")
    return "0" if events == 0 else "1-4" if events < 5 else "5+"


def measures(z, inside, rate):
    """Expected Log Loss and calibration in the large, per requested prefix.

    Bias is mean prediction minus mean true conditional probability. Absolute
    bias takes the absolute value within each history before averaging.
    """
    if (z.ndim != 2 or not np.isfinite(z).all() or inside.shape != (len(z),)
            or inside.dtype != bool or not (inside.any() and (~inside).any())):
        raise ValueError("Expected finite logits and both test subgroups")
    p = probability(inside, rate)[:, None]
    pred = expit(z)
    losses = np.logaddexp(0., z) - p*z
    residuals = pred - p
    out = {}
    for suffix, mask in (("", slice(None)), ("_in", inside), ("_out", ~inside)):
        out["loss" + suffix] = losses[mask].mean(axis=0)
        out["bias" + suffix] = residuals[mask].mean(axis=0)
        out["abs_bias" + suffix] = np.abs(out["bias" + suffix])
    out["q90_in"] = np.quantile(pred[inside], .9, axis=0)
    out["constant"] = (np.ptp(z, axis=0) == 0.).astype(int)
    return out


def _scores(prepared, y, inside, rate, method, seed):
    if method == "jeffreys":
        p = (int(y.sum()) + .5)/(len(y) + 1.)
        z = np.full((len(inside), len(STEPS)), np.log(p/(1.-p)))
        trees = splits = x0 = np.zeros(len(STEPS), dtype=np.int64)
    else:
        result = noise_tree.fit(prepared, y, method, seed, steps=STEPS)
        trees, splits, x0 = result.trees, result.splits, result.feature_counts[:, 0]
        z = result.logits
    scores = measures(z, inside, rate)
    scores.update(trees=trees, splits=splits, x0_splits=x0,
                  x0_share=np.divide(x0, splits, out=np.zeros(len(STEPS)), where=splits > 0),
                  x0_used=(x0 > 0).astype(int))
    return scores


def history(rep):
    x, query, u = draw(rep)
    region, inside = x[:, 0] > THRESHOLD, query[:, 0] > THRESHOLD
    seed = 56801000 + rep
    rows = []
    for n in SIZES:
        prepared = noise_tree.prepare(x[:n], query)
        for rate in RATES:
            y = (u[:n] < probability(region[:n], rate)).astype(np.int32)
            events = int(y.sum())
            info = dict(rep=rep, data_seed=56800000+rep, model_seed=seed, n=n, rate=rate,
                        events=events, stratum=stratum(events), train_in=int(region[:n].sum()),
                        events_in=int(y[region[:n]].sum()), test_in=int(inside.sum()), test_n=len(inside))
            for method in METHODS:
                scores = _scores(prepared, y, inside, rate, method, seed)
                for j, step in enumerate(STEPS):
                    rows.append(dict(**info, method=method, step=step,
                                     **{k: scores[k][j].item() for k in METRICS}))
    return rows


def _aligned(rows, reps):
    # Index by history before taking any difference. Reject missing cells,
    # duplicates and disagreement about the training strata across methods.
    expected = {(n, rate, t, r) for n in SIZES for rate in RATES for t in STEPS for r in range(reps)}
    data = {}
    counts = {}
    for row in rows:
        n, rate, t, rep, events = (int(row["n"]), float(row["rate"]), int(row["step"]),
                                   int(row["rep"]), int(row["events"]))
        key = (n, rate, t, rep)
        method = row["method"]
        if (key not in expected or method not in METHODS or not 0 <= events <= n
                or row["stratum"] != stratum(events) or int(row["model_seed"]) != 56801000+rep
                or int(row["data_seed"]) != 56800000+rep or int(row["test_n"]) != TEST):
            raise ValueError("Invalid history, method or stratum")
        meta = (events, int(row["train_in"]), int(row["events_in"]), int(row["test_in"]))
        if counts.setdefault((n, rate, rep), meta) != meta:
            raise ValueError("Pairing mismatch")
        block = data.setdefault(key, {})
        values = np.asarray([row[m] for m in METRICS], dtype=float)
        if method in block or not np.isfinite(values).all():
            raise ValueError("Duplicate or nonfinite result")
        block[method] = values
    if set(data) != expected or any(len(block) != len(METHODS) for block in data.values()):
        raise ValueError("Incomplete paired results")
    return data, counts


def _stats(matrix):
    if not len(matrix):
        return {k: None for k in METRICS}
    return dict(zip(METRICS, matrix.mean(axis=0), strict=True))


def summarize(rows, reps=REPS):
    data, counts = _aligned(rows, reps)
    means, pairs = [], []
    for n in SIZES:
        for rate in RATES:
            events = [counts[n, rate, r][0] for r in range(reps)]
            for t in STEPS:
                for label in STRATA:
                    ids = [r for r, count in enumerate(events) if label in ("all", stratum(count))]
                    meta = dict(n=n, rate=rate, step=t, stratum=label, histories=len(ids))
                    values = {}
                    for m in METHODS:
                        z = np.asarray([data[n, rate, t, r][m] for r in ids])
                        values[m] = z
                        means.append(dict(**meta, method=m, **_stats(z)))
                    for left, right in PAIRS:
                        delta = values[left] - values[right]
                        se = (delta.std(axis=0, ddof=1)/np.sqrt(len(ids))
                              if len(ids) > 1 else [None]*len(METRICS))
                        pairs.append(dict(**meta, left=left, right=right, **_stats(delta),
                                          **dict(zip((k+"_se" for k in METRICS), se, strict=True))))
    return means, pairs


def _csv(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def verify(folder):
    with gzip.open(folder / RUNS, "rt", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    means, pairs = summarize(rows)
    for name, result in ((MEANS, means), (PAIR_FILE, pairs)):
        if (folder / name).read_bytes() != _csv(result):
            raise ValueError(f"{name} differs")
    # Regenerate all allocations, independently of the scores. No model fits.
    observed = {(int(r["rep"]), int(r["n"]), float(r["rate"])):
                tuple(int(r[k]) for k in ("events", "train_in", "events_in", "test_in")) for r in rows}
    for rep in range(REPS):
        x, query, u = draw(rep)
        for rate in RATES:
            region = x[:, 0] > THRESHOLD
            labels = u < probability(region, rate)
            for n in SIZES:
                meta = (labels[:n].sum(), region[:n].sum(), (labels[:n] & region[:n]).sum(),
                        (query[:, 0] > THRESHOLD).sum())
                if observed[rep, n, rate] != meta:
                    raise ValueError("Event allocation changed")
    print("Rare risk verified:", len(rows), "rows,", len(means), "means,", len(pairs), "pairs")


def run(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    if any((folder / f).exists() for f in (RUNS, MEANS, PAIR_FILE)):
        raise FileExistsError("Use a new folder for the rare-event files")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [r for batch in pool.map(history, range(REPS)) for r in batch]
    means, pairs = summarize(rows)
    (folder / RUNS).write_bytes(gzip.compress(_csv(rows), mtime=0))
    (folder / MEANS).write_bytes(_csv(means))
    (folder / PAIR_FILE).write_bytes(_csv(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/056"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.action == "run":
        run(args.out, args.jobs)
    verify(args.out)
