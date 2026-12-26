"""Exploratory paired ablation. Reuse 054, apply 057 to 40 trees.

The alternative gets the *same* root noise stream, but a separate stream
for fresh row noise in each subsequent node. No changes to the project code.
"""
import csv
from pathlib import Path

import numpy as np
from numba import njit

from boostpaths import adaptive, label_budget as budget, noise_tree as nt
from boostpaths.noise_kernel import MODES, select

STEPS = (1, 5, 20, 40)
REPS = 8
OUT = Path(__file__).with_name("trees.csv")


@njit(cache=True)
def alternate(x, y, test, base, mode, eps, tau, times, roots, inner, fresh):
    """Keep immutable proposals for open leaves in order of creation."""
    rounds = times[-1]
    feature = np.full((rounds, 11), -1, np.int32)
    border = np.empty((rounds, 11), np.uint8)
    child = np.empty((rounds, 11), np.int32)
    value = np.empty((rounds, 11))
    margin = np.full(len(y), base)
    g, h = np.empty(len(y)), np.empty(len(y))
    completed = 0
    for t in range(rounds):
        for i in range(len(y)):
            e = np.exp(-abs(margin[i]))
            pr = (1. if margin[i] >= 0 else e)/(1.+e)
            g[i], h[i] = pr-y[i], pr*(1.-pr)
        row_draw = roots.standard_normal(len(y))
        groups = [np.arange(len(y), dtype=np.int64)]
        depth = [0]
        choice = np.zeros(11)
        proposal = np.full((11, 2), -1, np.int64)
        start = 0
        while True:
            for node in range(start, len(groups)):
                ids = groups[node]
                grad, hess = 0., 0.
                for i in ids:
                    grad += g[i]
                    hess += h[i]
                value[t, node] = -.07*grad/(hess+3.)
                if len(groups) == 11 or depth[node] == 3 or len(ids) < 20 or hess < 2.:
                    continue
                xi = inner.standard_normal(len(y)) if fresh and node else row_draw
                result = select(x, ids, g, h, xi, 16, mode, eps, tau, 3., 10, 1., np.empty((0, 0)))
                proposal[node, 0], proposal[node, 1] = result[0], result[1]
                choice[node] = result[3]
            k = np.argmax(choice)
            if len(groups) == 11 or choice[k] <= 0.:
                break
            start = len(groups)
            j, b = proposal[k, 0], proposal[k, 1]
            feature[t, k], border[t, k], child[t, k] = j, b, start
            ids = groups[k]
            mask = x[ids, j] <= b
            groups.append(ids[mask])
            groups.append(ids[~mask])
            depth.append(depth[k]+1)
            depth.append(depth[k]+1)
            choice[k] = 0.
        if len(groups) == 1:
            break
        for node in range(len(groups)):
            if feature[t, node] < 0:
                for i in groups[node]:
                    margin[i] += value[t, node]
        completed += 1
    return nt._predict(test, times, base, completed, feature, border, child, value)


def study(prep, y, test_y, key):
    _, eps, tau = adaptive.settings(y, "adaptive")
    base = float(np.log(y.mean()/(1-y.mean())))
    logs = {}
    for mode, name in (("plain", "G"), ("shared", "L"), ("quadratic", "Q"),
                       ("independent", "I"), ("extra", "E")):
        losses = []
        resampled = []
        for r in range(1 if name == "G" else REPS):
            seed = 581000+REPS*key+r
            logits = nt.fit(prep, y, mode, seed, STEPS, epsilon=eps, tau=tau).logits
            losses.append(budget.loss(test_y, logits))
            if name in ("L", "Q"):
                def alt(fresh):
                    return alternate(prep.train, y.astype(float), prep.query, base, MODES.index(mode),
                                     eps, tau, np.array(STEPS, np.int64), np.random.default_rng(seed),
                                     np.random.default_rng(seed+100000), fresh)
                if r == 0:
                    np.testing.assert_array_equal(alt(False), logits)
                resampled.append(budget.loss(test_y, alt(True)))
        logs[name] = np.mean(losses, axis=0)
        if resampled:
            logs[name+"f"] = np.mean(resampled, axis=0)
            dif = np.array(resampled)-losses
            logs["mc_var_"+name] = np.var(dif, axis=0, ddof=1)/REPS
    return logs


def main():
    rows = []
    for i, (panel, task, x, y) in enumerate(budget.panels()):
        for r in range(8):
            train, test, _ = budget.partition(i, r, y)
            prep = nt.prepare(x[train], x[test])
            logs = study(prep, y[train], y[test], 8*i+r)
            for t, step in enumerate(STEPS):
                rows.append(dict(panel=panel, task=task, repeat=r, step=step,
                                 **{k: v[t] for k, v in logs.items()}))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for step in STEPS:
        print("step", step)
        a = [r for r in rows if r["step"] == step]
        for name in ("G", "L", "Lf", "Q", "Qf", "I", "E"):
            print(name, np.mean([r[name] for r in a]))
        for left, right in (("Lf", "L"), ("Qf", "Q"), ("L", "I"), ("L", "E"), ("L", "G")):
            d = np.array([r[left]-r[right] for r in a]).reshape(-1, 8).mean(1)
            print(left, right, d.mean(), np.median(d), (d < 0).sum(), d.min(), d.max())
            if left.endswith("f"):
                print("mcse", np.sqrt(sum(r["mc_var_"+right] for r in a))/len(a))


if __name__ == "__main__":
    main()
