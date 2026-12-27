"""Check greedy CART split inequalities on existing late-memory histories.

The comparison uses all distinct ordered float32 features with at least six
observations on either side, a superset if a library omits very close values.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH.parent / "src"), str(RESEARCH / "two_phase")]
import laws
from boostpaths.phase_model import fit_path

laws.SEEDS["separation"] = 59060
TOL = 1e-11


def bounds(x, z, v, tree, node):
    """Check all competitors at lambda=2 and on the ray lambda>2, z=w+2v."""
    n = len(x)
    if n < 12:
        assert tree.feature[node] < 0
        return True, True, False, False
    order = np.argsort(x, axis=0)
    sorted_x = np.take_along_axis(x, order, axis=0)
    pos, feat = np.nonzero(sorted_x[5:n-6] < sorted_x[6:n-5])
    pos += 5
    if not len(pos):
        assert tree.feature[node] < 0
        return True, True, False, False
    f = tree.feature[node]
    if f < 0:
        return False, False, False, True
    i = (x[:, f] <= tree.threshold[node]).sum()
    chosen, = np.flatnonzero((feat == f) & (pos + 1 == i))
    both = np.concatenate((z, v), axis=1)
    centered = both - both.mean(axis=0)
    scale = np.sqrt(n / ((pos+1) * (n-pos-1)))
    scores = np.cumsum(centered[order], axis=0)[pos, feat] * scale[:, None]
    left, right = np.split(scores, 2, axis=1)
    # Each candidate gain is ||left + (lambda - 2) * right||^2.
    c = np.einsum("ij,ij->i", left, left)
    b = 2 * np.einsum("ij,ij->i", left, right)
    a = np.einsum("ij,ij->i", right, right)
    # Replace the chosen index by the no-split candidate.
    for arr in (a, b, c):
        value = arr[chosen]
        arr[chosen] = 0.
        np.subtract(value, arr, out=arr)
    at_two = bool(c.min() > TOL)
    ray = False
    if at_two and a.min() > TOL:
        ray = bool(np.min(c - np.minimum(b, 0.)**2 / (4*a)) > TOL)
    return at_two, ray, bool(a.min() < -TOL), False


def signature(model, x):
    _, first, inv = np.unique(model.apply(x), return_index=True, return_inverse=True)
    return first[inv]


def history(key):
    k, world, r = key
    x, y, seed = laws.draw("separation", k, world, 128, r)
    x = x.astype(np.float32)
    models = {}
    p = fit_path(x, y, x[:0], k, "late", seed, observer=lambda t, m: models.update({t: m}))
    target = np.eye(k)[y] if k > 1 else y[:, None]
    rows = []
    prev = signature(models[33], x)
    for t in range(34, 66):
        old, new = models[t-1].tree_, models[t].tree_
        v = models[t-1].predict(x).reshape(-1, k)
        w = .08*k*(target-(softmax(p[t-1], axis=1) if k > 1 else p[t-1]))
        z = w + 2*v
        assert old.feature[0] >= 0
        root = bounds(x, z, v, old, 0)
        left = x[:, old.feature[0]] <= old.threshold[0]
        checks = [root]
        for mask, node in ((left, old.children_left[0]), (~left, old.children_right[0])):
            checks.append(bounds(x[mask], z[mask], v[mask], old, node))
        exact = all(u[0] for u in checks)
        ray = all(u[1] for u in checks)
        curr = signature(models[t], x)
        repeated = np.array_equal(prev, curr)
        structure = (np.array_equal(old.feature, new.feature)
                     and np.array_equal(old.threshold, new.threshold))
        assert not ray or exact
        assert not exact or (structure and repeated), (key, t)
        # Actual CART counterfactuals change only the target at this state.
        def different_root(response):
            trial = DecisionTreeRegressor(max_depth=1, min_samples_leaf=6, random_state=seed+t)
            node = trial.fit(x, .2*response).tree_
            return (node.feature[0] != old.feature[0] or node.threshold[0] != old.threshold[0])

        diff0 = different_root(w)
        diff8 = different_root(w + 8*v)
        diff32 = different_root(w + 32*v)
        diff_v = different_root(v)
        assert not ray or not (diff8 or diff32 or diff_v), (key, t, "ray")
        rows.append(dict(repeated=repeated, same_splits=structure, strict_root=root[0],
                         strict_tree=exact, ray=ray, root_reversal=root[2],
                         strict_then_reversal=exact and root[2],
                         exact_change_v=exact and diff_v,
                         nonmonotone_8=diff0 and exact and diff8,
                         nonmonotone_32=diff0 and exact and diff32,
                         nonmonotone_v=diff0 and exact and diff_v,
                         unresolved_leaf=any(u[3] for u in checks)))
        prev = curr
    return dict(k=k, world=world, r=r, **pd.DataFrame(rows).mean().to_dict())


def main(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = product((1, 2, 3, 8), ("additive", "interaction"), range(128))
        rows = []
        for i, row in enumerate(pool.map(history, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 128 == 0:
                print(i, "histories", flush=True)
    df = pd.DataFrame(rows).set_index(["k", "world", "r"]).sort_index()
    old = pd.read_csv(RESEARCH / "two_phase" / "intervention_draws.csv.gz")
    ref = old[old.parent == "late"].set_index(["k", "world", "r"]).sort_index()
    assert ref.index.equals(df.index)
    np.testing.assert_array_equal(df.repeated, ref.repeat_actual)
    df.to_csv(HERE / "phase_cart.csv", lineterminator="\n")
    means = df.groupby(["k", "world"]).mean()
    print(means.to_string())
    means.to_csv(HERE / "phase_cart_means.csv", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
