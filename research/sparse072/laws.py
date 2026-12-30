"""072. Reuse 071 designs and compare paired two-path procedures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

# The 071 module sets numerical thread limits before importing NumPy.
from research.hybrid071 import laws as design
from .controls import fit_control
from .run import METHODS, ours

import numpy as np
from sklearn.model_selection import train_test_split


OUTPUT = Path("results/072/laws.csv")


def evaluate(case):
    i, law = case
    X, y, test, p, truth = design.generate(i, law)
    seed = 710810 + i
    tr, val = train_test_split(np.arange(design.N), test_size=0.2, stratify=y, random_state=seed)
    # PathContrastBoost takes a sorted complement of validation indices.
    # Reindex all methods to preserve both inner row orders from 071.
    order = np.concatenate((tr, val))
    X, y = X[order], y[order]
    tr, val = np.split(np.arange(len(y)), [len(tr)])
    rows = []
    for method in METHODS:
        fit = fit_control if method in design.BASELINES else ours
        model, d = fit(method, X, y, tr, val, seed)
        q = model.predict_proba(test)[:, 1]
        row = dict(law=law, repeat=i, seed=seed, method=method, loss=design.loss(p, q),
                   oracle=design.loss(p, p), rounds1=d["rounds"][0], rounds2=d["rounds"][1],
                   weight2=d["weights"][1], truth=design.encode(sorted(truth)))
        if method not in design.BASELINES:
            path = model.estimators_[1]
            row.update(design.recovery(path, truth))
            row["active"] = float(np.mean([s.share > 0 for s in path.steps_]))
            row["share"] = d["share"]
        rows.append(row)
    return rows


def check(path):
    """Audit the stored panel against the design and the saved 071 reference."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with design.OUTPUT.open(encoding="utf-8", newline="") as f:
        old = {(int(r["repeat"]), r["law"]): r for r in csv.DictReader(f)
               if r["method"] == "split"}
    records = {(int(r["repeat"]), r["law"], r["method"]): r for r in rows}
    expected = {(i, law, m) for i in design.REPEATS for law in design.LAWS for m in METHODS}
    if len(records) != len(rows) or records.keys() != expected:
        raise ValueError("Missing or repeated scenario/method")
    for (i, law, method), row in records.items():
        prior = old[i, law]
        if (row["seed"] != prior["seed"] or row["truth"] != prior["truth"]
                or not np.isclose(float(row["oracle"]), float(prior["oracle"]), atol=1e-12, rtol=0)
                or not float(row["oracle"]) - 1e-12 <= float(row["loss"]) < np.inf
                or not 0 <= float(row["weight2"]) <= 1 + 1e-12
                or not all(1 <= int(row[col]) <= 768 for col in ("rounds1", "rounds2"))):
            raise ValueError((i, law, method, "metrics"))
        if method in design.BASELINES:
            continue
        count = sum(int(row[k]) for k in design.KINDS)
        fraction = count / int(row["rounds2"])
        if (fraction != float(row["active"]) or not 0 <= float(row["share"]) <= fraction
                or fraction > 1 or (method == "trees" and count)):
            raise ValueError((i, law, method, "activity"))
        ranked = row["ranked"].split("|") if row["ranked"] else []
        if len(ranked) != len(set(ranked)) or len(ranked) != int(row["n_product"]):
            raise ValueError((i, law, method, "product count"))
        if row["truth"]:
            groups = set(row["truth"].split("|"))
            if (len(groups.intersection(ranked)) != int(row["hits"])
                    or len(groups.intersection(ranked[:len(groups)])) != int(row["top_hits"])):
                raise ValueError((i, law, method, "recovery"))
    print("loss means:", *METHODS, "split071", "wins_vs_all_libraries")
    for law in design.LAWS:
        scores = {
            m: np.array([float(records[i, law, m]["loss"]) for i in design.REPEATS])
            for m in METHODS
        }
        split = np.mean([float(old[i, law]["loss"]) for i in design.REPEATS])
        best_lib = np.min([scores[m] for m in design.BASELINES], axis=0)
        wins = np.count_nonzero(scores["sparse"] < best_lib)
        means = " ".join(f"{scores[m].mean():.6f}" for m in METHODS)
        print(f"{law:8} {means} {split:.6f} {wins}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="Audit saved rows without training")
    args = parser.parse_args()
    if args.check:
        check(args.output)
        return
    cases = [(i, law) for i in design.REPEATS for law in design.LAWS]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, result in enumerate(pool.map(evaluate, cases), 1):
            rows.extend(result)
            print(f"{n}/{len(cases)} complete", flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
