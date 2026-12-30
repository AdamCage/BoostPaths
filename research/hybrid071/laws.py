"""071 mechanism study. Run from the repository root with -m research.hybrid071.laws."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import expit
from sklearn.model_selection import train_test_split

from boostpaths.contrast import ContrastBoost
from .baselines import fit_baseline, MAX_ROUNDS, PATIENCE


N, TEST, P = 2048, 16384, 10
REPEATS = range(8)
LAWS = ("xor2", "xor3", "xor4", "shifted3", "rotated2", "multi", "oblique", "noise")
VARIANTS = {
    "split": {}, "tree": {"policy": "tree"}, "train": {"policy": "train"},
    "order2": {"max_order": 2}, "no_projection": {"projection": False},
    "no_history": {"history": False},
}
BASELINES = ("catboost", "lightgbm", "xgboost")
METHODS = (*VARIANTS, *BASELINES)
KINDS = ("product2", "product3", "product4", "linear", "neuron", "spectral", "state")
OUTPUT = Path("results/071/laws.csv")


def generate(i, law):
    rng = np.random.default_rng([71081, i])
    raw = rng.normal(size=(N + TEST, P))
    permutation = rng.permutation(P)
    X = raw[:, permutation]
    original = np.argsort(permutation)
    q, r = np.linalg.qr(rng.normal(size=(P, P)))
    q *= np.sign(r.diagonal())
    u = rng.random(N)
    groups = []
    if law.startswith("xor") or law in ("shifted3", "rotated2"):
        k = int(law[-1])
        cuts = [0.65, -0.65, 0.65] if law == "shifted3" else 0
        parity = np.logical_xor.reduce(raw[:, :k] > cuts, axis=1)
        p = np.where(parity, 0.9, 0.1)
        if law == "rotated2":
            X = X @ q
        else:
            groups = [range(k)]
    elif law == "multi":
        a, b, c, d, e, f = np.tanh(0.9 * raw[:, :6]).T
        p = expit(3.4 * (a * b - c * d + e * f) / np.sqrt(3.0))
        groups = [(0, 1), (2, 3), (4, 5)]
    elif law == "oblique":
        p = expit(2 * (raw[:, :5] @ [1, -1, 1, -1, 1]) / np.sqrt(5.0))
    elif law == "noise":
        p = np.full(len(X), 0.25)
    else:
        raise ValueError(law)
    truth = {tuple(sorted(int(original[j]) for j in g)) for g in groups}
    X = np.ascontiguousarray(X)
    return X[:N], (u < p[:N]).astype(int), X[N:], p[N:], truth


def fit(method, X, y, tr, val, seed):
    if method in BASELINES:
        model, d = fit_baseline(method, X, y, tr, val, seed, fast=True)
        return model, d["rounds"], d["trials"][0]["evaluated"]
    params = dict(depth=6, l2=3.0, learning_rate=0.07, max_bins=64, penalty=0.5,
                  random_state=seed, **VARIANTS[method])
    tuned = ContrastBoost(n_estimators=MAX_ROUNDS, **params).fit(
        X[tr], y[tr], eval_set=(X[val], y[val]), patience=PATIENCE)
    rounds = tuned.n_estimators_
    model = ContrastBoost(n_estimators=rounds, **params).fit(X, y)
    return model, rounds, len(tuned.validation_loss_)


def encode(groups):
    return "|".join(".".join(map(str, group)) for group in groups)


def recovery(model, truth):
    counts, amplitude = Counter(), Counter()
    for step in model.steps_:
        c = step.challenger
        if c is None:
            continue
        counts[c.kind] += 1
        if c.kind.startswith("product") and c.slope != 0.0:
            amplitude[tuple(sorted(c.columns))] += abs(c.slope)
    ranked = sorted(amplitude, key=lambda group: (-amplitude[group], group))
    result = {kind: counts[kind] for kind in KINDS}
    result.update(n_product=len(ranked), ranked=encode(ranked))
    if truth:
        found = truth.intersection(ranked)
        result.update(
            hits=len(found), top_hits=len(truth.intersection(ranked[:len(truth)])),
            true_share=sum(amplitude[g] for g in sorted(found)) / sum(amplitude.values())
            if amplitude else None,
        )
    return result


def loss(p, q):
    if not np.all((0 <= q) & (q <= 1)):
        raise ValueError("Invalid probabilities")
    q = np.clip(q, 1e-15, 1 - 1e-15)
    return float(np.mean(-p * np.log(q) - (1 - p) * np.log1p(-q)))


def run(case):
    i, law = case
    X, y, test, p, truth = generate(i, law)
    seed = 710810 + i
    tr, val = train_test_split(np.arange(N), test_size=0.2, stratify=y, random_state=seed)
    rows = []
    for method in METHODS:
        model, rounds, evaluated = fit(method, X, y, tr, val, seed)
        score = loss(p, model.predict_proba(test)[:, 1])
        row = dict(law=law, repeat=i, seed=seed, method=method, loss=score, oracle=loss(p, p),
                   rounds=rounds, evaluated=evaluated, truth=encode(sorted(truth)))
        if method in VARIANTS:
            row.update(recovery(model, truth))
        rows.append(row)
    return rows


def check(path):
    """Recreate all designs, validate the table and summarize paired contrasts."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {(int(r["repeat"]), r["law"], r["method"]): r for r in rows}
    expected = {(i, law, method) for i in REPEATS for law in LAWS for method in METHODS}
    if len(records) != len(rows) or records.keys() != expected:
        raise ValueError("Missing or repeated scenario/method")
    for i in REPEATS:
        X, y, test, p, _ = generate(i, "xor2")
        for law in LAWS:
            x, target, query, prob, truth = generate(i, law)
            if law == "rotated2":
                np.testing.assert_array_equal(target, y)
                np.testing.assert_array_equal(prob, p)
                np.testing.assert_allclose(x[:16] @ x[:16].T, X[:16] @ X[:16].T, atol=1e-12)
            else:
                np.testing.assert_array_equal(query, test)
            if law.startswith("xor"):
                cols = list(next(iter(truth)))
                parity = np.prod(-np.sign(query[:, cols]), axis=1) < 0
                np.testing.assert_array_equal(prob, np.where(parity, 0.9, 0.1))
            oracle = loss(prob, prob)
            for method in METHODS:
                row = records[i, law, method]
                score = float(row["loss"])
                if not (oracle - 1e-12 <= score < np.inf
                        and np.isclose(oracle, float(row["oracle"]), atol=1e-12, rtol=0)
                        and int(row["seed"]) == 710810 + i
                        and 1 <= int(row["rounds"]) <= int(row["evaluated"]) <= MAX_ROUNDS
                        and row["truth"] == encode(sorted(truth))):
                    raise ValueError((i, law, method, "metrics"))
                if method in BASELINES:
                    continue
                ranked = row["ranked"].split("|") if row["ranked"] else []
                k = len(truth)
                supports = set(row["truth"].split("|")) if k else set()
                if not (len(ranked) == len(set(ranked)) == int(row["n_product"])
                        and sum(int(row[j]) for j in KINDS) <= int(row["rounds"])
                        and (not k or (len(supports.intersection(ranked)) == int(row["hits"])
                                       and len(supports.intersection(ranked[:k])) == int(row["top_hits"])))):
                    raise ValueError((i, law, method, "recovery"))
    print("law  method  loss  split-minus-method  min  max  split-wins")
    for law in LAWS:
        score = np.array([[float(records[i, law, m]["loss"]) for i in REPEATS]
                          for m in METHODS])
        for method, series in zip(METHODS, score):
            delta = score[0] - series
            print(f"{law:8} {method:13} {series.mean():.7f} {delta.mean():+.7f} "
                  f"{delta.min():+.7f} {delta.max():+.7f} {(delta < 0).sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="Audit saved rows without refitting")
    args = parser.parse_args()
    if args.check:
        check(args.output)
        return
    cases = [(i, law) for i in REPEATS for law in LAWS]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, result in enumerate(pool.map(run, cases), 1):
            rows.extend(result)
            print(f"{n}/{len(cases)} complete", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
