"""079. Post-hoc exact check on the task with the largest attribution discrepancy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
import gzip
import json
from math import comb

from .run import ROOT, SEEDS, a, fit, source, version
from boostpaths.contrast_kernel import add_tree_shap
import numpy as np
import pandas as pd


TERMS = ("tree", "product", "linear", "neuron", "spectral", "state")
TASK = "retinopathy"


def _column(c):
    return TERMS.index("product" if c.kind.startswith("product") else c.kind)


def logits_by_term(model, x):
    """Keep the original trajectory. A state term includes its dependence on the past."""
    out = np.zeros((len(x), len(TERMS)))
    for weight, path in zip(model.weights_, model.estimators_, strict=True):
        x, z = path._input(x)
        f = np.full(len(x), path.intercept_)
        out[:, 0] += weight * f
        for step in path.steps_:
            increment = step.tree.predict(x)
            out[:, 0] += weight * increment
            c = step.challenger
            if c is not None:
                extra = c.predict(x, z, f)
                out[:, _column(c)] += weight * extra
                increment += extra
            f += increment
    return out


def native_by_term(model, x, ref):
    """Subtract consecutive explain() outputs and separate each additive tree."""
    out = np.zeros((*x.shape, len(TERMS)))
    for weight, path in zip(model.weights_, model.estimators_, strict=True):
        if all(step.challenger is None for step in path.steps_):
            out[:, :, 0] += weight * path.explain(x, reference=ref)[1]
            continue
        prev, prefix = np.zeros_like(x), copy(path)
        for i, step in enumerate(path.steps_):
            tree = step.tree
            block = np.zeros_like(x)
            add_tree_shap(block, x, ref, tree.columns, tree.cuts, tree.values)
            out[:, :, 0] += weight * block
            if step.challenger is None:
                prev += block
            else:
                prefix.steps_ = path.steps_[:i+1]
                current = prefix.explain(x, reference=ref)[1]
                out[:, :, _column(step.challenger)] += weight * (current - prev - block)
                prev = current
    return out


@lru_cache(maxsize=18)
def _kernel(p):
    """Map all 2**p coalition values to p Shapley values by linearity."""
    if not 1 <= p <= 17:
        raise ValueError("Exact check is limited to 17 groups")
    masks = (np.arange(1 << p)[:, None] & (1 << np.arange(p))) != 0
    sizes = masks.sum(axis=1)
    weights = np.array([1 / (p * comb(p - 1, k)) for k in range(p)] + [0.0])
    return masks, np.where(masks, weights[sizes[:, None] - 1], -weights[sizes[:, None]])


def exact_by_term(predict, x, ref, groups=None):
    """Remove only dummy players with identical raw values at both endpoints."""
    if groups is None:
        groups = np.arange(len(x))
    changed = np.unique(groups[x != ref])
    out = np.zeros((int(groups.max()) + 1, len(TERMS)))
    if not len(changed):
        return out
    masks, weights = _kernel(len(changed))
    active = np.isin(groups, changed)
    positions = np.searchsorted(changed, groups[active])
    for start in range(0, len(masks), a.BATCH):
        part = masks[start:start+a.BATCH]
        batch = np.tile(ref, (len(part), 1))
        batch[:, active] = np.where(part[:, positions], x[active], ref[active])
        out[changed] += weights[start:start+a.BATCH].T @ predict(batch)
    return out


def state_diagnostics(model, points):
    """Track only the multipliers through the recurrent link of the second path."""
    path = model.estimators_[1]
    x, z = path._input(points)
    f = np.full(len(x), path.intercept_)
    n = a.N_TEST
    scale = np.ones((n, len(x)-n))
    diffs, slopes = [], []
    for step in path.steps_:
        c = step.challenger
        if c is not None and c.kind == "state":
            u = z[:, c.columns] @ c.weights + c.state * f
            left, right = u[None, n:], u[:n, None]
            diff = right - left
            slope = np.broadcast_to(1 - np.tanh(left)**2, diff.shape).copy()
            np.divide(np.tanh(right) - np.tanh(left), diff, out=slope, where=diff != 0)
            scale *= 1 + c.state * c.slope * slope
            diffs.append(float(np.abs(diff).min()))
            slopes.append(float(np.abs(slope).max()))
        f += step.predict(x, z, f)
    return dict(state_steps=len(diffs), min_diff=min(diffs), max_slope=max(slopes),
                median_scale=float(np.median(scale)), max_scale=float(scale.max()))


def evaluate(row):
    x, y, test, _ = source.data.load_split(TASK, SEEDS[0])
    sample = test[:a.N_TEST]
    d = a.make_design(TASK, x, sample)
    assert sample.shape[1] == d.orders.shape[-1] == 17
    tr, val = source.inner_split(x, row["seed"])
    model, _ = fit("pulse", x, y, tr, val, row["seed"])
    np.testing.assert_allclose(model.decision_function(sample), row["f"], rtol=0, atol=1e-10)
    refs = x[d.background]
    points = np.vstack((sample, refs))
    np.testing.assert_allclose(logits_by_term(model, points).sum(axis=1),
                               model.decision_function(points), rtol=0, atol=1e-10)
    native = np.mean([native_by_term(model, sample, ref) for ref in refs], axis=0)
    np.testing.assert_allclose(native.sum(axis=2), row["native"], rtol=0, atol=1e-10)
    exact = np.zeros_like(native)
    # Post-hoc sensitivity check. The six measurements ma1,...,ma6 move as one.
    groups = np.r_[0, np.ones(6, dtype=int), np.arange(2, 12)]
    merged = np.zeros((len(sample), 12, len(TERMS)))
    calls = 0
    for i, point in enumerate(sample):
        for ref in refs:
            exact[i] += exact_by_term(lambda v: logits_by_term(model, v), point, ref) / len(refs)
            merged[i] += exact_by_term(lambda v: logits_by_term(model, v), point, ref, groups) / len(refs)
            calls += 1 << int(np.count_nonzero(point != ref))
    predicted = logits_by_term(model, sample) - logits_by_term(model, refs).mean(axis=0)
    np.testing.assert_allclose(exact.sum(axis=1), predicted, rtol=0, atol=1e-9)
    np.testing.assert_allclose(merged.sum(axis=1), predicted, rtol=0, atol=1e-9)
    np.testing.assert_allclose(exact[:, :, :3], native[:, :, :3], rtol=0, atol=1e-9)
    deltas = a.deletion(model.decision_function, np.array(row["f"]), sample, x, d, exact.sum(axis=2))
    np.testing.assert_allclose(deltas[..., :16], np.array(row["changes"])[..., :16], atol=1e-9, rtol=0)
    correlations = np.corrcoef(x[:, 1:7].T)[np.triu_indices(6, 1)]
    return dict(seed=row["seed"], coalitions=calls, exact=exact.tolist(), native=native.tolist(),
                masked=deltas[..., 16].tolist(), merged=merged.tolist(),
                ma_min_corr=float(correlations.min()), ma_max_corr=float(correlations.max()),
                diagnostics=state_diagnostics(model, points))


def describe(row, result):
    exact = np.array(result["exact"])
    native = np.array(result["native"])
    target, approx = exact.sum(axis=2), native.sum(axis=2)
    sampled = np.mean(row["halves"], axis=1)
    delta = np.array(row["changes"])
    delta[..., 16] = result["masked"]
    norm = np.abs(target).sum(axis=1)
    merged = np.array(result["merged"]).sum(axis=2)
    grouped = np.add.reduceat(approx, np.r_[0, 1, np.arange(7, 17)], axis=1)
    details = dict(seed=row["seed"], coalitions=result["coalitions"],
                   exact_norm=norm.mean(), min_norm=norm.min(),
                   native_norm=np.abs(approx).sum(axis=1).mean(),
                   native_error=np.abs(approx-target).sum()/norm.sum(),
                   sampled_error=np.abs(sampled-target).sum()/norm.sum(),
                   native_overlap=a.stability(approx, target)[0],
                   sampled_overlap=a.stability(sampled, target)[0],
                   exact_mask=a.mask_scores(delta)[0], native_mask=a.mask_scores(delta, 17)[0],
                   merged_error=np.abs(merged-grouped).sum()/np.abs(merged).sum(),
                   ma_min_corr=result["ma_min_corr"], ma_max_corr=result["ma_max_corr"],
                   **result["diagnostics"])
    for i, term in enumerate(TERMS):
        details[term + "_mean_l1_diff"] = np.abs(native[:, :, i] - exact[:, :, i]).sum(axis=1).mean()
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    with gzip.open(ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = [r for r in map(json.loads, file) if r["model"] == "pulse" and r["task"] == TASK]
    if tuple(r["seed"] for r in rows) != SEEDS or any(r["version"] != version() for r in rows):
        raise ValueError("Missing or stale retinopathy inputs")
    path = ROOT / "retinopathy.json.gz"
    if args.build:
        with ProcessPoolExecutor(2) as pool:
            results = list(pool.map(evaluate, rows))
        path.write_bytes(gzip.compress(json.dumps(results, allow_nan=False).encode(), mtime=0))
    else:
        results = json.loads(gzip.decompress(path.read_bytes()))
    summary = pd.DataFrame([describe(r, t) for r, t in zip(rows, results, strict=True)])
    print(summary.T.to_string())
    csv = summary.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    output = ROOT / "retinopathy.csv"
    if args.build:
        output.write_bytes(csv)
    elif output.read_bytes() != csv:
        raise ValueError("Diagnostics mismatch")


if __name__ == "__main__":
    main()
