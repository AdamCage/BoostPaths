"""Exploratory one-step Newton split experiment, NOT an ensemble benchmark.

No fitting of any parameters on evaluation data. Conditional on class counts,
irrelevant binary columns are sampled via two independent binomial counts.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

RIDGE = 1.
ETA = .2
REPS = 4096
WORLDS = {"null": (.5, .15, .15), "diffuse": (.5, .10, .25),
          "rare": (.05, .10, .80), "balanced": (.5, .40, .60)}
ROOT = Path(__file__).resolve().parent


def q(g, h):
    return g*g / (h + RIDGE)


def scores(left, ones, n, events, p):
    """First Newton step. Each observation in a (child, y) group has the same g and h."""
    h = p*(1-p)
    gl, gr = p*left-ones, p*(n-left)-(events-ones)
    gp = p*n-events
    hl, hr, hp = h*left, h*(n-left), h*n
    base = q(gl, hl)+q(gr, hr)-q(gp, hp)
    worst = base.copy()
    for y in (0, 1):
        parent = q(gp-(p-y), hp-h)
        for group, g, hg, sibling, hs in (
                (ones if y else left-ones, gl, hl, gr, hr),
                (events-ones if y else n-left-events+ones, gr, hr, gl, hl)):
            removed = q(g-(p-y), hg-h)+q(sibling, hs)-parent
            worst = np.minimum(worst, np.where(group > 0, removed, np.inf))
    return base, worst


def check():
    """Verify group extrema and the deletion identity against a literal row loop."""
    gen = np.random.default_rng(85592)
    for varying in (False, True):
        for _ in range(100):
            n = 39
            y = gen.binomial(1, .2, n)
            side = gen.random(n) < .33
            p = gen.uniform(.01, .99, n) if varying else np.full(n, (y.sum()+.5)/(n+1))
            g, h = p-y, p*(1-p)
            def value(r):
                return q(g[r].sum(), h[r].sum())
            def gain(r):
                return value(r & side)+value(r & ~side)-value(r)
            all_rows = np.ones(n, dtype=bool)
            base = gain(all_rows)
            vals = []
            for i in range(n):
                remain = np.arange(n) != i
                vals.append(gain(remain))
                def d(r):
                    D = h[r].sum()+RIDGE
                    a = g[r].sum()/D
                    return 2*a*g[i]-h[i]*a*a-(g[i]-a*h[i])**2/(D-h[i])
                child = side == side[i]
                assert abs((base-vals[-1])-(d(child)-d(all_rows))) < 1e-10
            if not varying:
                fast = scores(side.sum(), y[side].sum(), n, y.sum(), p[0])
                np.testing.assert_allclose(fast, [base, min([base, *vals])], atol=1e-10)


def run(world, n, m):
    qx, p0, p1 = WORLDS[world]
    rng = np.random.default_rng([85591, list(WORLDS).index(world), n, m])
    k = rng.binomial(n, qx, size=(REPS,1))
    u = rng.binomial(k, p1)
    events = u + rng.binomial(n-k, p0)
    px = np.resize([.05, .2, .5], m-1)
    noise1 = rng.binomial(events, px)
    noise0 = rng.binomial(n-events, px)
    left = np.column_stack((k, noise1+noise0))
    ones = np.column_stack((u, noise1))
    p = (events+.5)/(n+1)
    gain, safe = scores(left, ones, n, events, p)
    feasible = (left >= 5) & (n-left >= 5)
    prior = p0*(1-qx)+p1*qx
    def loss(a, t):
        return np.logaddexp(0., a)-t*a
    def update(size, count):
        return logit(p)-ETA*(size*p-count)/(size*p*(1-p)+RIDGE)
    # Exact risk on a fresh population, conditional on training. L corresponds to X_j=1.
    rates = np.r_[qx, px]
    risk = (rates*loss(update(left, ones), np.r_[p1, np.full(m-1, prior)])
            + (1-rates)*loss(update(n-left, events-ones), np.r_[p0, np.full(m-1, prior)]))
    const = loss(logit(p), prior).ravel()
    out = []
    for mode, score in (("plain", gain), ("delete_half", (gain+safe)*.5), ("delete", safe),
                        ("min_gain_2", gain-2.), ("min_gain_6", gain-6.),
                        ("min_leaf_12", np.where((left >= 12) & (n-left >= 12), gain, -np.inf)),
                        ("intercept", np.zeros_like(gain))):
        score = np.where(feasible, score, -np.inf)
        # Permute the tie order once per row, identically across methods.
        if mode == "plain":
            order = rng.random(gain.shape)
        winners = np.where(score == score.max(axis=1, keepdims=True), order, -1.).argmax(axis=1)
        splits = score.max(axis=1) > 0
        pred = np.where(splits, risk[np.arange(REPS),winners], const)
        if mode == "plain":
            ref = pred
        diff = pred-ref
        out.append(dict(world=world, n=n, columns=m, reps=REPS, method=mode,
                        split=splits.mean(), first_column=np.mean(splits & (winners==0)),
                        mean_risk=pred.mean(), diff=diff.mean(), mcse=diff.std(ddof=1)/np.sqrt(REPS)))
    return out


if __name__ == "__main__":
    check()
    rows = [r for w in WORLDS for n in (128,512) for m in (4,64) for r in run(w,n,m)]
    with (ROOT / "deletion_probe.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
