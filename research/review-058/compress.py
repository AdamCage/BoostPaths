"""Exact simplification control for numeric CatBoost 054, no user data exported.

For a fixed Boolean leaf table, minimize leaves over trees reading each bit
at most once on each path. The path length is measured on the untouched
evaluation profiles AFTER minimizing the leaf count. Only aggregate outputs.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from numba import njit

from boostpaths import label_budget as budget

OUT = Path(__file__).with_name("compression.csv")


@njit(cache=True)
def simplify(vals, d):
    # Ternary digits: 0=free, 1=fixed to 0, 2=fixed to 1.
    n = 3**d
    first = np.empty(n)
    cost = np.empty(n, np.int32)
    choice = np.empty(n, np.int32)
    for state in range(n-1, -1, -1):
        ind, best, bit, step, tmp = 0, 1 << (d+1), -1, 1, state
        for j in range(d):
            digit = tmp % 3
            tmp //= 3
            if digit == 2:
                ind += 1 << j
            if digit == 0:
                a, b = state+step, state+2*step
                score = cost[a]+cost[b]
                if score == 2 and first[a] == first[b]:
                    best, bit = 1, -1
                    break
                if score < best:
                    best, bit = score, j
            step *= 3
        first[state] = vals[ind]
        if best == 1:  # loop could have stopped before all fixed bits were read
            first[state] = first[a]
        cost[state] = 1 if bit == -1 else best
        choice[state] = bit
    depths = np.empty(1 << d, dtype=np.int16)
    for i in range(1 << d):
        k, dep = 0, 0
        while choice[k] != -1:
            j = choice[k]
            k += (1 + ((i >> j) & 1)) * (3**j)
            dep += 1
        assert first[k] == vals[i]
        depths[i] = dep
    return cost[0], depths


@njit(cache=True)
def analyze(vals, nleaf, indices):
    before, after, offset, total, nonzero = 0, 0, 0, 0, 0
    z = np.zeros(len(indices))
    for j in range(len(nleaf)):
        w = int(nleaf[j])
        d = 0
        while (1 << d) < w:
            d += 1
        assert 1 << d == w and d <= 6
        leaves, depths = simplify(vals[offset:offset+w], d)
        before += d
        nonzero += np.count_nonzero(vals[offset:offset+w])
        after += leaves
        for i in range(len(indices)):
            idx = indices[i, j]
            z[i] += vals[offset+idx]
            total += depths[idx]
        offset += w
    assert offset == len(vals)
    return after, before, total/len(indices), nonzero, z


def panel_job(job):
    i, (_, name, x, y) = job
    rows = []
    for r in range(8):
        tr, te, _ = budget.partition(i, r, y)
        m = CatBoostClassifier(random_seed=budget.model_seed(i, r, 0, 3), thread_count=1,
                               verbose=False, allow_writing_files=False).fit(x[tr], y[tr])
        indexes = m.calc_leaf_indexes(x[te], thread_count=1)
        vals, counts = m.get_leaf_values(), m.get_tree_leaf_counts()
        k, d0, d1, nz, z = analyze(vals, counts, indexes)
        scale, bias = m.get_scale_and_bias()
        logits = m.predict(x[te], prediction_type="RawFormulaVal", thread_count=1)
        err = np.max(np.abs(z*scale+bias-logits))
        assert err < 1e-12
        # Payload sketch, not a byte count of a CBM file. Split dictionaries
        # and per-tree headers omitted in both. Preorder 1-byte tags, 8-byte values.
        rows.append(dict(task=name, repeat=r, n_test=len(te), trees=len(counts),
                         full=len(vals), nonzero=nz, reduced=k, checks=d0, reduced_checks=d1,
                         bytes_dense=8*len(vals), bytes_preorder=10*k-len(counts), logit_error=err,
                         logloss=budget.loss(y[te], logits[:, None])[0]))
    return rows


def main():
    for d in range(7):
        assert simplify(np.ones(1 << d), d)[0] == 1
        assert simplify(np.arange(1 << d, dtype=float), d)[0] == 1 << d
    assert simplify(np.array([1., 1., 2., 2.]), 2)[0] == 2
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for block in pool.map(panel_job, enumerate(budget.panels())) for r in block]
    with Path("results/054/choices.csv").open(encoding="utf-8") as f:
        target = {(r["task"], int(r["repeat"])): float(r["logloss"]) for r in csv.DictReader(f)
                  if r["method"] == "cat_default" and r["draw"] == "0" and r["cap"] == "640"}
    assert len(rows) == len(target) == 336
    assert max(abs(r["logloss"]-target[r["task"],r["repeat"]]) for r in rows) < 1e-12
    for key in list(rows[0])[2:]:
        a = np.array([r[key] for r in rows])
        print(key, a.sum(), a.mean(), a.min(), a.max())
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
