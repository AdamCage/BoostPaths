"""Fit the public CompactBoostSix estimator against the frozen experiment 090.

Run from the repository root in env/regularization with
python -m research.usage090.verify --workers 6. No result file is written.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json

# These imports set single-threaded BLAS and OpenMP before loading NumPy.
from research.search090 import run as original
from boostpaths.compact_six import CompactBoostSix
from boostpaths.pathcontrast import path_weights
import numpy as np


def records():
    root = original.ROOT
    if original.checksums() != json.loads((root / "checksums.json").read_bytes()):
        raise ValueError("090 checksums changed")
    blob = (root / "protocol.json").read_bytes()
    protocol = original.signature(training=True)
    if blob != original.bench._json(protocol):
        raise ValueError("090 protocol changed")
    estimator = CompactBoostSix()
    paths = [estimator._path(i, estimator.n_estimators).get_params() for i in range(6)]
    if paths != protocol["compact"]:
        raise ValueError("Estimator path settings differ from 090")
    with gzip.open(root / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    original.audit(rows, original.previous(protocol), sha256(blob).hexdigest())
    return sorted((r for r in rows if r["model"] == "compact"), key=lambda r: -r["cpu"])


def verify(row):
    task, seed = row["task"], row["seed"]
    x, y, test, yt = original.panel.load_split(task, seed)
    train, val = original.bench.previous.split(x, y, seed)
    digest = original.bench.run.digest
    if digest(x, y, test, yt) != row["data_hash"] or digest(train, val) != row["split_hash"]:
        raise ValueError(f"{task}/{seed}: data or split differs")
    model = CompactBoostSix(random_state=seed).fit(x, y, validation_indices=val)
    raw = model.decision_function(test)
    probabilities = np.clip(model.predict_proba(test)[:, 1], 1e-15, 1-1e-15)
    _, prior_weights = path_weights(model.validation_curves_[:2], len(val))
    base = sum(w * path.decision_function(test)
               for w, path in zip(prior_weights, model.estimators_[:2], strict=True))
    observed = dict(rounds=model.rounds_.tolist(), weights=model.weights_.tolist(),
                    evaluated=list(map(len, model.validation_curves_)),
                    prior_weights=prior_weights.tolist(), prior_raw_hash=digest(base),
                    first=original.bench.metrics(base, yt), raw_hash=digest(raw),
                    **original.bench.metrics(raw, yt))
    for key, value in observed.items():
        if row[key] != value:
            raise ValueError(f"{task}/{seed}: mismatch in {key}")
    if digest(probabilities) != row["pred_hash"]:
        raise ValueError(f"{task}/{seed}: predict_proba mismatch")
    return task, seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    args = parser.parse_args()
    rows = records()
    print(f"Checking {len(rows)} CompactBoostSix fits against 090", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(verify, r) for r in rows]
        for i, done in enumerate(as_completed(futures), 1):
            task, seed = done.result()
            print(i, "/", len(rows), task, seed, flush=True)
    print("All splits, curve lengths, selected rounds, weights, logit and probability hashes,"
          " and metrics matched for six paths and their two-path references.")


if __name__ == "__main__":
    main()
