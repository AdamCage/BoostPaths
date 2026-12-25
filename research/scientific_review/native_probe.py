"""Post hoc mechanism check for 051–053 at n=1000. Does not write to results/.

From the project root, activate the ABI 1 build as in research/051.md.
Default: 052 (shift). Add --real for the original 053 data snapshots.
Standard output is CSV. Diagnostics go to stderr.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from boostpaths import penalty_engines as eng
from boostpaths import penalty_trials as trials
from boostpaths import temporal_core as core
from boostpaths.penalty_oracle import has_patch

METHODS = ("lightgbm", "path", "zero", "shuffle")
ETA = .07
L2 = 3.
ROUNDS = 80


def examples():
    # Algebraic check, without LightGBM's floating-point tolerances.
    for h in (.25, .02):
        counts = np.array([100., 100., 200.])
        G = np.array([2., -2., 0.])
        v = -ETA * G / (counts * h)
        signs = np.array([1., 1., -1.])
        gain = signs @ (G**2 / (counts * h))
        delta0 = signs @ (counts * v**2)
        score = gain - .5 / ETA * max(delta0, 0)
        np.testing.assert_allclose(score / gain, 1 - .5 * ETA / h)
        print(f"Constant h={h}, L2=0: zero score / gain = {score/gain:.6g}", file=sys.stderr)

    # Equal-sized cells, common Hessian and L2=0. Internal steps are cell means.
    # Units of F: one cell count times the squared step scale.
    steps = np.array([-3., 0., 2., 1.])
    d = np.array([-2., -2., 2., 2.])

    def energy(ids):
        return np.square(steps[ids].mean() - d[ids]).sum()

    def increments(left, right):
        root = energy(left) + energy(right) - energy(left + right)
        return np.array([root] + [sum(energy([i]) for i in child) - energy(child)
                                  for child in (left, right)])

    a = increments([0, 1], [2, 3])
    b = increments([0, 2], [1, 3])
    np.testing.assert_allclose(a, [-15., 4.5, .5])
    np.testing.assert_allclose(b, [1., -7.5, -3.5])
    np.testing.assert_allclose([a.sum(), b.sum()], [-10., -10.])
    np.testing.assert_allclose([a.clip(min=0).sum(), b.clip(min=0).sum()], [5., 1.])
    print("Two hierarchies: total change -10 for both, rectified costs 5 and 1", file=sys.stderr)


def check_winners(X, y, trees, raw, method):
    """Reconstruct every accepted gain from t=3. No access to rejected candidates.

    Rebuild memberships directly with the recorded thresholds on original rows.
    No C++ shuffle reconstruction. Skip the shuffle gain check entirely.
    """
    errors = []
    charged = 0
    pass_zero = 0
    if method == "shuffle":
        return dict(checked=0, charged=0, pass_zero=0, error=0.)
    for j in range(2, len(trees)):
        prob = expit(raw[:, j - 1])
        grad = (prob - y).astype(np.float32).astype(float)
        hess = (prob * (1 - prob)).astype(np.float32).astype(float)
        d = raw[:, j - 1] - raw[:, j - 2]

        def visit(node, rows):
            nonlocal charged, pass_zero
            G = grad[rows].sum()
            denom = hess[rows].sum() + L2
            v = -ETA * G / denom
            Q, zero, prev = G**2 / denom, len(rows) * v**2, np.square(v - d[rows]).sum()
            if "split_feature" in node:
                left = X[rows, node["split_feature"]] <= node["threshold"]
                a = visit(node["left_child"], rows[left])
                b = visit(node["right_child"], rows[~left])
                gain = a[0] + b[0] - Q
                penalty0 = .5 / ETA * max(0., a[1] + b[1] - zero)
                penalty1 = .5 / ETA * max(0., a[2] + b[2] - prev)
                cost = {"zero": penalty0, "path": penalty1, "lightgbm": 0.}[method]
                score = gain - cost
                charged += int(cost > 1e-10)
                pass_zero += int(gain > penalty0)
                err = abs(node["split_gain"] - score)
                errors.append(err)
                if err > 1e-7 + 1e-7 * abs(score):
                    raise ValueError((method, j + 1, node["split_index"], node["split_gain"], score))
            elif abs(node["leaf_value"] - v) > 1e-10:
                raise ValueError(("leaf", method, j + 1, node["leaf_value"], v))
            return Q, zero, prev

        visit(trees[j]["tree_structure"], np.arange(len(y)))
    return dict(checked=len(errors), charged=charged, pass_zero=pass_zero, error=max(errors, default=0.))


def refit(source, window, repeat, reference):
    if source in core.WORLDS:
        blocks = trials.simulation(source, window, 1000)
        seed = core.seed_for(52, source, window) + 9
        h = blocks["shift"]
    else:
        from boostpaths import penalty_real
        blocks = penalty_real.blocks(source, window, 1000, repeat)
        seed = 53000000 + 100000 * int(source == "prosper") + 100 * window + repeat
        h = blocks["holdout"]
    train = blocks["train"]
    train_y = np.ascontiguousarray(train.y, dtype=np.int32)
    if np.unique(train_y).size < 2:
        return
    X = np.ascontiguousarray(train.X, dtype=float)
    query = np.vstack([X, h.X])
    for method in METHODS:
        params = dict(rounds=ROUNDS, seed=seed, penalty=0., history="previous", l2=L2)
        params.update(trials.METHODS[method])
        model = eng._fit("lightgbm", X, train_y, **params)
        trees = model.dump_model()["tree_info"]
        T = len(trees)
        raw = eng._prefixes("lightgbm", model, query, ROUNDS)
        scores = raw[len(X):]
        ll = trials.loss(h.y, scores[:, -1])
        key = (source, window, repeat, method)
        if abs(ll - float(reference[key]["holdout_loss"])) > 1e-12:
            raise ValueError(("published loss differs", key, ll, reference[key]["holdout_loss"]))
        if method == "lightgbm":
            baseline = scores
        ll_prefix = trials.loss(h.y, baseline[:, T - 1])
        roots = [(z["tree_structure"]["split_feature"], z["tree_structure"]["threshold"])
                 for z in trees if z["num_leaves"] > 1]
        same = sum(a == b for a, b in zip(roots[1:-1], roots[2:], strict=True))
        checked = check_winners(X, train_y, trees, raw[:len(X)], method)
        yield dict(source=source, window=window, repeat=repeat, method=method, T=T,
                   events=int(train_y.sum()), splits=sum(z["num_leaves"] - 1 for z in trees),
                   same=same, transitions=max(0, len(roots) - 2), ll=ll, ll_prefix=ll_prefix,
                   **checked)


def aggregate(rows):
    """Model counts are literal. Averages use equal weight per source/window.

    Same-root and charge fractions use pooled transitions and pooled gains.
    """
    def mean(k):
        groups = defaultdict(list)
        for r in rows:
            groups[r["source"], r["window"]].append(r[k])
        return float(np.mean([np.mean(a) for a in groups.values()]))

    def total(k):
        return sum(r[k] for r in rows)

    def ratio(a, b):
        return round(total(a) / total(b), 7) if total(b) else ""

    return dict(fits=len(rows), T_lt_80=sum(r["T"] < ROUNDS for r in rows),
                T_2=sum(r["T"] == 2 for r in rows), mean_T=round(mean("T"), 5),
                mean_splits=round(mean("splits"), 5), same_root=ratio("same", "transitions"),
                winners_checked=total("checked"), charged=ratio("charged", "checked"),
                pass_zero=ratio("pass_zero", "checked"),
                max_error=f'{max(r["error"] for r in rows):.5g}' if total("checked") else "",
                LL=round(mean("ll"), 9), LL_plain_at_same_T=round(mean("ll_prefix"), 9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="Include local SBA and Prosper files")
    args = parser.parse_args()
    if not has_patch():
        raise RuntimeError("Requires BoostPaths ABI 1 as described in research/051.md")
    examples()
    out = []
    panels = [(52, dict.fromkeys(core.WORLDS, trials.REPS), 1)]
    if args.real:
        from boostpaths import penalty_real
        panels.append((53, penalty_real.WINDOWS, penalty_real.REPEATS))
    for stage, sources, repeats in panels:
        reference = {(r["source"], int(r["window"]), int(r["repeat"]), r["method"]): r
                     for r in core.table(Path(f"results/{stage:03}/runs.csv.gz"))
                     if r["horizon"] in ("shift", "real") and r["n"] == "1000"
                     and r["method"] in METHODS and r["mode"] == "fixed"}
        records = [r for source, count in sources.items() for w in range(count)
                   for repeat in range(repeats) for r in refit(source, w, repeat, reference)]
        if len(records) != len(reference):
            raise ValueError((stage, len(records), len(reference)))
        for group in (["sim"] if stage == 52 else sources):
            for method in METHODS:
                rows = [r for r in records if r["method"] == method
                        and (group == "sim" or group == r["source"])]
                out.append(dict(panel=group, method=method, **aggregate(rows)))
    writer = csv.DictWriter(sys.stdout, fieldnames=out[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)


if __name__ == "__main__":
    main()
