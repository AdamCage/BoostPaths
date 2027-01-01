"""Replay retained OffsetBoost gains on fixed training paths, without test rows.

Each entry of 'parts' is [original field, selected levels, raw gain, recorded
score, independently solved sequential score]. This compact representation
supports offline checks of the envelope and joint optimum. Reconstructing the
order of the offers requires the training and validation arrays.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import fsum, isclose, isfinite, log, sqrt

from research.offset256 import ledger as l, proof
from research.offset256.ledger import require


TRACE = l.OUT / "trace.jsonl"


def _locked():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    require(l.encode(l.decisions(doc, trials)) == l.LOCK.read_bytes(), "Invalid selection lock")
    plans = {(t, j, i): p for (t, j, m), v in trials.items() if m == "offset"
             for i, p in enumerate(v["paths"])}
    require(len(plans) == 324, "Unexpected OffsetBoost coverage")
    return doc, plans


def _stats(parts, tau, recorded):
    """Reconstruct the envelope and optimum from per-field sufficient statistics."""
    h = 2 * tau
    require(isfinite(tau) and tau > 0 and isfinite(recorded), "Invalid penalty or score")
    seq, joint, ratios, errors = [], [], [], []
    previous = -1
    for field, count, mass, logged, s in parts:
        require(type(field) is int and field > previous and type(count) is int and count > 0,
                "Field order or level count")
        previous = field
        require(all(isfinite(v) and v > 0 for v in (mass, logged, s)), "Invalid field totals")
        optimum = proof.solve(sqrt(mass), h, tau)[1]
        lower = proof.envelope(mass, h, tau)
        eps = 1e-10 * (1 + mass)
        require(lower - eps <= s <= optimum + eps and s + eps >= 64 * optimum / 65,
                "Frozen gain outside bounds")
        require(abs(logged - s) <= eps, "Per-field score disagreement")
        errors.append(abs(logged - s))
        seq.append(s)
        joint.append(optimum)
        ratios.append(s / optimum)
    total, best = fsum(seq), fsum(joint)
    require(isclose(recorded, total, rel_tol=1e-10, abs_tol=1e-10)
            and isclose(recorded, fsum(r[3] for r in parts), rel_tol=1e-12, abs_tol=1e-12),
            "Path score disagreement")
    return dict(fields=len(parts), levels=sum(r[1] for r in parts), score=total, joint=best,
                ratio=total / best if best else None, min_ratio=min(ratios, default=None),
                max_error=max([abs(total - recorded), *errors]))


def record(key, model, structure, validation):
    """Collect offers in their original tree and depth order, by original field."""
    offers, scores = {}, {}
    tau = model.tau_
    require(model.offset == 2 and tau > 0, "Expected the primary positive norm")
    for tree in model.levels_:
        for used, column, _, gain, score, *_ in tree:
            if used:
                field = int(model.encoder_.groups_[int(column)])
                offers.setdefault(field, []).append(sqrt(gain))
                scores.setdefault(field, []).append(float(score))
    parts = []
    for field, values in sorted(offers.items()):
        s, _, _ = proof.path(values, 2 * tau, tau)
        parts.append([field, len(values), sum(a*a for a in values), fsum(scores[field]), s])
    return dict(key=list(key), validation=validation, digest=structure["digest"], parts=parts,
                **_stats(parts, tau, structure["score"]))


def _check(row, path, structure, n_fields):
    require(row["validation"] == path["digest"] and row["digest"] == structure["digest"],
            "Validation or structure digest mismatch")
    require(path["params"]["offset"] == 2 and path["params"]["evidence"] is True
            and structure["tau"] == path["params"]["strength"] * sqrt(2 * log(max(2, n_fields))),
            "Unexpected path settings")
    stats = _stats(row["parts"], structure["tau"], structure["score"])
    require(all(row[k] == v for k, v in stats.items()), "Inconsistent path summary")
    require(row["fields"] == structure["fields"] and row["levels"] == structure["levels"]
            and all(part[0] < n_fields for part in row["parts"])
            and isclose(fsum(part[2] for part in row["parts"]), structure["raw"],
                        rel_tol=1e-12, abs_tol=1e-12), "Structure totals differ")


def summary(rows):
    rows = list(rows)
    score, joint = (fsum(r[k] for r in rows) for k in ("score", "joint"))
    return dict(paths=len(rows), fields=sum(r["fields"] for r in rows),
                levels=sum(r["levels"] for r in rows), score=score, joint=joint,
                min_ratio=min((r["min_ratio"] for r in rows if r["fields"]), default=None),
                ratio=score / joint if joint else None, max_error=max(r["max_error"] for r in rows))


def verify():
    """Check all records against both published ledgers using only the standard library."""
    doc, plans = _locked()
    rows, fits = l.read(TRACE), l.read(l.FITS)
    require(list(rows) == list(plans) and list(fits) == l.keys(doc), "Trace coverage or order")
    for (t, j, i), row in rows.items():
        fields = len(set(doc["meta"][t][j]["groups_x"]))
        _check(row, plans[t, j, i], fits[t, j, "offset"]["structure"][i], fields)
    return summary(rows.values())


def _init():
    import os
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    from research.offset256 import run
    run.warm()


def _refit(key, path, info):
    from research.offset256 import data, run
    t, j, _ = key
    train, valid = (data.part(t, j, z, info) for z in (0, 1))
    trial, model, *_ = run.fit("offset", path["params"], train, valid, info["groups_x"], info["cats"])
    require(l.encode(trial) == l.encode(path), "Refit changed the validation path")
    structure = run.structure(model)
    row = record(key, model, structure, trial["digest"])
    _check(row, path, structure, len(set(info["groups_x"])))
    return row


def generate(workers=4):
    doc, plans = _locked()
    token = l.hash_file(l.LOCK)
    rows = {}

    def cost(key):
        t, j, _ = key
        info = doc["meta"][t][j]
        return info["n"][0] * info["width"] * len(plans[key]["curve"])

    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
        jobs = {pool.submit(_refit, k, plans[k], doc["meta"][k[0]][k[1]]): k
                for k in sorted(plans, key=cost, reverse=True)}
        for future in as_completed(jobs):
            rows[jobs[future]] = future.result()
            if len(rows) % 20 == 0:
                print("Verified", len(rows), "of", len(plans), flush=True)
    require(l.hash_file(l.LOCK) == token and _locked() == (doc, plans), "Changed protocol or lock")
    content = b"".join(l.encode(rows[k]) for k in plans)
    if TRACE.exists():
        require(TRACE.read_bytes().replace(b"\r\n", b"\n") == content, "Trace replay mismatch")
    else:
        l.save(TRACE, content)
    return summary(rows.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Check published ledgers offline")
    args = parser.parse_args()
    print(json.dumps(verify() if args.check else generate(args.workers), sort_keys=True))
