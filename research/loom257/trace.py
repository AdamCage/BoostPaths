"""Numerically audit the frozen joint optimum for retained primary LoomBoost paths.

The refit solves over all selected levels. For offline verification we save
[i, j, count, raw gain] for each original-field support, using i == j for a
singleton. The optimal multiplier is common within each support by (1) with
final roots. Thus replacing its offers by one with their summed squared
input preserves the joint optimum. This compression does not preserve the
sequential score, which is checked against the separate evaluation ledger.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import fsum, hypot, isclose, isfinite, log, sqrt

from research.loom257 import ledger as l
from research.loom257.ledger import require
from research.offset256.constant import RATIO


TRACE = l.OUT / "trace.jsonl"
TOL = 1e-22


def _locked():
    doc = l.plan()
    trials = l.read(l.TRIALS)
    require(l.encode(l.decisions(doc, trials)) == l.LOCK.read_bytes(), "Invalid selection lock")
    plans = {(t, j, i): p for (t, j, m), v in trials.items() if m == "loom"
             for i, p in enumerate(v["paths"])}
    require(len(plans) == 324, "Unexpected LoomBoost coverage")
    return doc, plans


def joint(gains, parents, p, tau):
    """Solve the full list with one coordinate per retained level.

    For h=2*tau, log(t) -> log(a) - log(factor) has nonnegative Jacobian
    with row sums at most (tau/h)/(1+tau/h) = 1/3 on positive inputs.
    Zero inputs stay zero. Strong concavity in t bounds the gain left
    on the table by the squared norm of the half-gradient.
    """
    import numpy as np

    gains, parents = np.asarray(gains, float), np.asarray(parents)
    require(gains.ndim == 1 and np.isfinite(gains).all() and (gains >= 0).all()
            and parents.shape == (len(gains), 2) and parents.dtype.kind in "iu"
            and (parents >= 0).all() and (parents < p).all() and p >= 1
            and isfinite(tau) and tau > 0., "Invalid offers")
    i, j = parents.astype(np.int64, copy=False).T
    h = 2 * tau
    a = np.sqrt(gains)
    t = a.copy()
    for iteration in range(1, 101):
        half = 0.5 * t * t
        energy = np.bincount(i, weights=half, minlength=p) + np.bincount(j, weights=half, minlength=p)
        roots = np.sqrt(h*h + energy)
        factor = 1 + (0.5 * tau) * (1/roots[i] + 1/roots[j])
        residual = float(np.sum((a - t*factor)**2))
        if residual <= TOL:
            # Rationalize root differences to retain tiny contributions.
            score = float(np.sum(t*(2*a - t)) - 2*tau*np.sum(energy / (roots + h)))
            return score, residual, iteration
        t = a / factor
    raise ArithmeticError("Joint solver did not converge")


def _compressed(parts, p, tau):
    """Independent standard-library replay on the compressed supports.

    Use a different fixed point, t <- a - grad(penalty)/2, whose Euclidean
    contraction factor is at most tau/h from the smoothed norm Hessian.
    """
    h = 2 * tau
    a = [sqrt(mass) for _, _, _, mass in parts]
    t = a.copy()
    for _ in range(100):
        energy = [0.] * p
        for b, (i, j, _, _) in zip(t, parts, strict=True):
            energy[i] += 0.5*b*b
            energy[j] += 0.5*b*b
        roots = [hypot(h, sqrt(e)) for e in energy]
        nxt = [u - 0.5*tau*b*(1/roots[i] + 1/roots[j])
               for u, b, (i, j, _, _) in zip(a, t, parts, strict=True)]
        if fsum((b - c)**2 for b, c in zip(t, nxt, strict=True)) <= TOL:
            return (fsum(b*(2*u - b) for b, u in zip(t, a, strict=True))
                    - 2*tau*fsum(e / (r+h) for e, r in zip(energy, roots, strict=True)))
        t = nxt
    raise ArithmeticError("Compressed solver did not converge")


def _bounds(value, residual, raw):
    # The residual bounds the gap in exact arithmetic. Include an explicit
    # numerical allowance in binary64, without claiming interval arithmetic.
    pad = 2e-13 * (1 + raw)
    return max(0., value - pad), value + residual + pad


def record(key, model, structure, validation):
    import numpy as np

    levels = model.levels_[model.levels_[:, :, 0] > 0]
    parents = model.parents_[levels[:, 1].astype(np.int64)]
    gains = levels[:, 3]
    value, residual, steps = joint(gains, parents, len(model.energy_), model.tau_)
    buckets = {}
    for (i, j), gain in zip(parents.tolist(), gains.tolist(), strict=True):
        buckets.setdefault((min(i, j), max(i, j)), []).append(gain)
    parts = [[i, j, len(v), fsum(v)] for (i, j), v in sorted(buckets.items())]
    lower, upper = _bounds(value, residual, structure["raw"])
    copies = structure["copies"]
    return dict(key=list(key), validation=validation, digest=structure["digest"], parts=parts,
                levels=structure["levels"], uses=structure["uses"], score=structure["score"],
                joint=value, joint_lower=lower, joint_upper=upper, residual=residual, steps=steps,
                relaxed=copies["upper"], distance=copies["distance"],
                projected=copies["upper"] - copies["distance"],
                ratio=structure["score"]/value if value > 0 else None)


def _check(row, path, structure, p):
    require(row["validation"] == path["digest"] and row["digest"] == structure["digest"],
            "Validation or structure digest mismatch")
    tau = structure["tau"]
    require(path["params"]["coupled"] is True and path["params"]["pair_targets"] is False
            and tau == path["params"]["strength"] * sqrt(2 * log(max(2, p))) and tau > 0,
            "Unexpected path settings")
    parts = row["parts"]
    prev = (-1, -1)
    for i, j, n, mass in parts:
        require(type(i) is int and type(j) is int and 0 <= i <= j < p and (i, j) > prev
                and (i == j or [i, j] in structure["pairs"])
                and type(n) is int and n > 0 and isfinite(mass) and mass > 0., "Invalid support")
        prev = i, j
    raw = structure["raw"]
    require(sum(v[2] for v in parts) == row["levels"] == structure["levels"]
            and sum(n for i, j, n, _ in parts if i != j) == row["uses"] == structure["uses"]
            and len({f for v in parts for f in v[:2]}) == structure["fields"]
            and isclose(fsum(v[3] for v in parts), raw, rel_tol=1e-12, abs_tol=1e-12),
            "Inconsistent level, field or mass totals")
    score, value, residual = row["score"], row["joint"], row["residual"]
    copies = structure["copies"]
    require(row["relaxed"] == copies["upper"] and row["distance"] == copies["distance"]
            and row["projected"] == row["relaxed"] - row["distance"] and row["distance"] >= 0
            and score == structure["score"], "Changed frozen score or copy bounds")
    require(0 <= residual <= TOL and type(row["steps"]) is int and 1 <= row["steps"] <= 100,
            "Unconverged solver")
    lo, hi = _bounds(value, residual, raw)
    require(row["joint_lower"] == lo and row["joint_upper"] == hi
            and lo <= _compressed(parts, p, tau) <= hi, "Independent optimum outside bracket")
    eps = 1e-11 * (1 + raw)
    require(0 <= score <= hi + eps and lo <= row["projected"] + eps
            and score + eps >= float(RATIO[0]) * row["relaxed"]
            and (value > 0 if parts else value == 0)
            and row["ratio"] == (score / value if value > 0 else None), "Invalid joint bounds")


def summary(rows):
    rows = list(rows)
    out = {k: fsum(r[k] for r in rows) for k in (
        "score", "joint", "joint_lower", "joint_upper", "relaxed", "projected", "distance")}
    paired = [r for r in rows if r["uses"]]
    return dict(**out, paths=len(rows), paired_paths=len(paired),
                levels=sum(r["levels"] for r in rows), uses=sum(r["uses"] for r in rows),
                min_ratio=min((r["ratio"] for r in rows if r["levels"]), default=None),
                ratio=out["score"] / out["joint"] if out["joint"] else None,
                paired_ratio=(fsum(r["score"] for r in paired) / fsum(r["joint"] for r in paired)
                              if paired else None),
                max_residual=max(r["residual"] for r in rows), max_steps=max(r["steps"] for r in rows))


def verify():
    """Match both public ledgers and solve the compressed problems offline."""
    doc, plans = _locked()
    rows, fits = l.read(TRACE), l.read(l.FITS)
    require(list(rows) == list(plans) and list(fits) == l.keys(doc), "Trace coverage or order")
    for (t, j, i), row in rows.items():
        p = len(set(doc["meta"][t][j]["groups_x"]))
        _check(row, plans[t, j, i], fits[t, j, "loom"]["structure"][i], p)
    return summary(rows.values())


def _init():
    import os
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    from research.loom257 import run
    run.warm()


def _refit(key, path, info):
    from research.loom257 import data, run
    t, j, _ = key
    train, valid = (data.part(t, j, z, info) for z in (0, 1))
    trial, model, *_ = run.fit("loom", path["params"], train, valid, info["groups_x"], info["cats"])
    require(l.encode(trial) == l.encode(path), "Refit changed the validation path")
    structure = run.structure(model)
    row = record(key, model, structure, trial["digest"])
    _check(row, path, structure, len(set(info["groups_x"])))
    return row


def generate(workers=3):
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
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--check", action="store_true", help="Check published ledgers offline")
    args = parser.parse_args()
    print(json.dumps(verify() if args.check else generate(args.workers), sort_keys=True))
