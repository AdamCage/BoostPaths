"""Exploratory audit of first roots on the *development* splits of 054.

Run at project root with src on PYTHONPATH. No new data, no training beyond
one stump and no selection using the evaluation rows. See bridge.md.
"""
import csv
from pathlib import Path

import numpy as np

from boostpaths import adaptive, label_budget, noise_kernel, noise_tree

OUT = Path(__file__).with_name("roots.csv")
M = 8192
SEED = 580461


def partitions(bins, h):
    features, borders, left = [], [], []
    for j in range(bins.shape[1]):
        for b in np.unique(bins[:, j])[:-1]:
            mask = bins[:, j] <= b
            small = min(mask.sum(), (~mask).sum())
            if small >= 10 and small*h >= 1:
                left.append(mask)
                features.append(j)
                borders.append(b)
    return np.array(features), np.array(borders), np.array(left)


def audit(prep, y, test_y, eps, tau, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    p = y.mean()
    h = p*(1-p)
    g = p-y
    j, b, masks = partitions(prep.train, h)
    size = masks.sum(axis=1)
    gl = masks @ g
    dl = h*size + 3.
    dr = h*(n-size) + 3.
    q = gl**2*(1/dl+1/dr)
    assert q.max() > 0
    allowed = q >= (1-eps)*q.max()
    j, b, masks, size, gl, dl, dr, q = (
        a[allowed] for a in (j, b, masks, size, gl, dl, dr, q)
    )
    # Equal train partitions, even after complement, are tied by construction.
    # Use the first index to resolve ties for shared randomness. Independent
    # randomisation draws separately for every raw column/cut.
    _, first = np.unique(masks ^ masks[:, :1], return_index=True, axis=0)
    first.sort()
    best = first[np.argmax(q[first])]
    distance = np.sum(masks != masks[best], axis=1)
    distance = np.minimum(distance, n-distance)
    near = distance <= 8
    close_pair = (distance > 0) & near
    close_tie = close_pair & np.isclose(q, q.max(), atol=1e-12, rtol=0.)
    # Necessary conditions for the strict inequality in the 058 design:
    # balanced labels, at least three balanced partitions tied at the top
    # and at least one correlated nonidentical pair. Also check orthogonality.
    possible = False
    tied = first[(size[first] == n//2) & (np.abs(q[first]-q.max()) < 1e-12)]
    if p == .5 and len(tied) >= 3:
        z = (2.*masks[tied]-1.) * np.sign(gl[tied, None])
        dot = z @ z.T
        for row in dot:
            sub = dot[np.ix_(row == 0, row == 0)]
            possible |= bool(np.any((sub > 0) & (sub < n)))
    # Exact per-cut empirical test loss (no resampling of test labels).
    test_left = prep.query[:, j] <= b
    logits = np.log(p/(1-p)) + np.where(test_left, -.07*gl/dl, .07*gl/dr)
    risk = label_budget.loss(test_y, logits)
    base = np.log(p/(1-p))
    no_step = np.logaddexp(0., base)-test_y.mean()*base
    sd = 2*tau*np.sqrt(h*(size*(gl/dl)**2+(n-size)*(gl/dr)**2))
    # Projection on the row noise. G_parent=0 since p is the training mean.
    xi = rng.standard_normal((M, n))
    wl = np.sqrt(h)*(xi @ masks[first].T)
    wr = np.sqrt(h)*xi.sum(axis=1, keepdims=True)-wl
    s = q[first]+2*tau*gl[first]*(wl/dl[first]-wr/dr[first])
    v = (gl[first]+tau*wl)**2/dl[first]+(-gl[first]+tau*wr)**2/dr[first]
    iid = rng.standard_normal((M, len(q)))
    i = q+sd*iid
    ids = dict(L=first[s.argmax(axis=1)], Q=first[v.argmax(axis=1)],
               I=i.argmax(axis=1), D=first[i[:, first].argmax(axis=1)])
    # Compare one draw per mode with the original kernel before scoring.
    draws = np.zeros((prep.train.shape[1], 16))
    draws[j, b] = iid[0]
    for tag, mode in zip("LQI", ("shared", "quadratic", "independent"), strict=True):
        chosen = noise_kernel.select(
            prep.train, np.arange(n, dtype=np.int64), g, np.full(n, h),
            xi[0], 16, noise_kernel.MODES.index(mode), eps, tau, 3., 10, 1., draws)
        assert chosen[5] == len(q), (chosen, len(q))
        idx = ids[tag][0]
        actual = np.flatnonzero((j == chosen[0]) & (b == chosen[1])).item()
        # Rounding from summing complements can change the raw tied index.
        diff = np.sum(masks[actual] != masks[idx])
        assert diff in (0, n), (chosen, idx, tag)
    out = dict(n_pos=int(y.sum()), raw=len(q), distinct=len(first),
               eligible_058=int(possible), close=int(close_pair.any()),
               close_tie=int(close_tie.any()), rival=int((~near).any()),
               span=np.ptp(risk), greedy=risk[best], stay=no_step,
               oracle=risk.min(), uniform=risk.mean())
    for tag, idx in ids.items():
        out[tag] = risk[idx].mean()
        out["p_"+tag] = near[idx].mean()
    for tag in "QID":
        delta = risk[ids["L"]]-risk[ids[tag]]
        out["se_L"+tag] = delta.std(ddof=1)/np.sqrt(M)
        tv = np.abs(np.bincount(ids["L"], minlength=len(q))-
                    np.bincount(ids[tag], minlength=len(q))).sum()/(2*M)
        out["tv_L"+tag] = tv
        assert abs(delta.mean()) <= tv*np.ptp(risk)+1e-14
    return out


def summarize(rows):
    for setting in (56, 57):
        a = [r for r in rows if r["setting"] == setting]
        assert len(a) == 336
        print("Setting", setting)

        def col(key):
            return np.array([r[key] for r in a])

        for key in ["eligible_058", "close", "close_tie", "rival"]:
            print(key, col(key).sum())
        print("raw > distinct, singletons, median distinct",
              (col("raw") > col("distinct")).sum(), (col("distinct") == 1).sum(),
              np.median(col("distinct")))
        both = (col("close")*col("rival")).astype(bool)
        print("near and far", both.sum())
        for key in ["p_L", "p_Q", "p_I", "p_D"]:
            print(key, col(key)[both].mean())
        print("L", col("L").mean())
        for key in ["Q", "I", "D", "greedy", "uniform", "stay", "oracle"]:
            d = col("L")-col(key)
            print("L minus", key, d.mean(), "abs", np.abs(d).mean(),
                  "task wins/ties", (d.reshape(-1, 8).mean(1) < -1e-12).sum(),
                  (abs(d.reshape(-1, 8).mean(1)) <= 1e-12).sum())
            if key in "QID":
                print("MCSE", np.linalg.norm(col("se_L"+key))/len(a), "TV",
                      col("tv_L"+key).mean(), "bound", (col("tv_L"+key)*col("span")).mean())


def main():
    rows = []
    for i, (panel, task, x, y) in enumerate(label_budget.panels()):
        for r in range(8):
            tr, te, _ = label_budget.partition(i, r, y)
            prep = noise_tree.prepare(x[tr], x[te])
            _, eps, tau = adaptive.settings(y[tr], "adaptive")
            for setting, e, t in ((56, .1, .25), (57, eps, tau)):
                a = audit(prep, y[tr], y[te], e, t, [SEED, setting, i, r])
                rows.append(dict(panel=panel, task=task, repeat=r, setting=setting, **a))
    summarize(rows)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
