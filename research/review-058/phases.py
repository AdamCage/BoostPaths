"""Exploratory timing intervention. Fixed synthetic X per world and common training draws."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import wasserstein_distance
from sklearn.tree import DecisionTreeRegressor

OUT = Path(__file__).parent
TIMES = (1, 9, 17, 33, 49, 65)
MODES = ("plain", "early", "late", "even", "late_zero", "push_late", "fast_late")
# Added after seeing the first seven arms. Same histories and seeds.
FOLLOWUP = ("late_mix", "early_mix", "even_mix", "push_mix")
REPS = 48
TEST = 1024


def truth(x, world):
    a, b = x[:, 0], x[:, 1]
    if world == "interaction":
        a, b = np.sign(a*x[:, 2]), np.sign(b*x[:, 3])
    return softmax(np.stack((a, b, -a-b), axis=1), axis=1)


def loss(z, p):
    return np.mean(logsumexp(z, axis=-1)-(p*z).sum(-1), axis=-1)


def fit(x, y, test, p, mode, r, audit=None):
    # All classes updated together in one tree. Start with uniform predictions.
    # This avoids mixing the first step with estimation of an intercept.
    n = len(y)
    full = np.vstack((x, test))
    z = np.zeros((len(full), 3))
    prev = np.zeros_like(z)
    outputs = []
    measurements = []
    for t in range(1, 66):
        if t in (2, 34):
            tv = np.zeros(len(full))
            bend = tv.copy()
            chords = z.copy()
        early = 2 <= t <= 33
        late = t > 33
        beta = 0.
        if (mode == "early" and early) or (mode in ("late", "late_zero", "push_late", "fast_late") and late):
            beta = 2.
        if mode == "even" and t > 1:
            beta = 1.
        zeta = 0.
        if (mode == "early_mix" and early) or (mode in ("late_mix", "push_mix", "fast_mix") and late):
            beta = zeta = 2.
        if mode == "even_mix" and t > 1:
            beta = zeta = 1.
        if mode in ("push_late", "push_mix") and early:
            beta = -.2
        w = .08*3*(y-softmax(z[:n], axis=1))
        if mode in ("fast_late", "fast_mix") and early:
            w *= 1.25
        target = (w+beta*prev[:n]*float(mode != "late_zero"))/(1+beta+zeta)
        tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=6, random_state=67310+100*r+t)
        v = tree.fit(x, target).predict(full)
        if audit is not None and t <= 33:
            audit(t, tree.tree_, v[:n], prev[:n])
        z += v
        if t > 1:
            tv += np.linalg.norm(v, axis=1)
            bend += np.linalg.norm(v-prev, axis=1)
        if t in TIMES:
            outputs.append(z[n:].copy())
        if t in (33, 65):
            h = np.divide(bend, tv, out=np.zeros_like(tv), where=tv > 1.e-12)
            q = 1-np.divide(np.linalg.norm(z-chords, axis=1), tv, out=np.ones_like(tv),
                            where=tv > 1.e-12)
            measurements.append([h[:n].mean(), h[n:].mean(), wasserstein_distance(h[:n], h[n:]),
                                 q[:n].mean(), q[n:].mean(), wasserstein_distance(q[:n], q[n:]),
                                 tv[:n].mean()/32])
        prev = v
    out = np.stack(outputs)
    assert np.abs(out.sum(axis=-1)).max() < 1.e-11
    return out, np.array(measurements)


def block(args):
    n, world, mode = args
    test = np.random.default_rng(591435).normal(size=(TEST, 8))
    p = truth(test, world)
    zs, ms = [], []
    for r in range(REPS):
        rng = np.random.default_rng([591436, r])
        x = rng.normal(size=(512, 8))
        y = (rng.random((512, 1)) > truth(x, world).cumsum(axis=1)).sum(axis=1)
        z, measures = fit(x[:n], np.eye(3)[y[:n]], test, p, mode, r)
        zs.append(z)
        ms.append(measures)
    zs, ms = np.stack(zs), np.stack(ms)
    risk = loss(zs, p)
    avg = zs.mean(0)
    mean_p = softmax(avg, axis=-1)
    entropy = -(p*np.log(p)).sum(-1).mean()
    bias = loss(avg, p)-entropy
    variance = (loss(zs, mean_p)-loss(avg, mean_p)).mean(0)
    np.testing.assert_allclose(entropy+bias+variance, risk.mean(0), atol=1e-13, rtol=0.)
    curves, histories = [], []
    names = ("H_train", "H_test", "H_W1", "S_train", "S_test", "S_W1", "mean_size")
    for j, t in enumerate(TIMES):
        curves.append(dict(n=n, world=world, mode=mode, step=t, entropy=entropy, bias=bias[j],
                           variance=variance[j], risk=risk[:, j].mean()))
        if t not in (33, 65):
            continue
        for r in range(REPS):
            stats = dict(zip(names, ms[r, int(t == 65)], strict=True))
            histories.append(dict(n=n, world=world, mode=mode, step=t, repeat=r, risk=risk[r, j], **stats))
    return curves, histories


def main():
    jobs = [(n, w, m) for n in (128, 512) for w in ("additive", "interaction") for m in MODES+FOLLOWUP]
    a, b = [], []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for curves, histories in pool.map(block, jobs):
            a.extend(curves)
            b.extend(histories)
            print(*(curves[-1][k] for k in ("n", "world", "mode", "risk")), flush=True)
    for name, rows in (("phases", a), ("phase_runs", b)):
        with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
