"""Smoke test of metrics only. No project booster or external samples."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax, logsumexp
from scipy.stats import wasserstein_distance
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

OUT = Path(__file__).with_name("extensions.csv")


def geometry(f):
    v = np.diff(f, axis=1)
    length = np.linalg.norm(v, axis=2).sum(1)
    chord = np.linalg.norm(f[:, -1]-f[:, 0], axis=1)
    return 1-np.divide(chord, length, out=np.ones_like(chord), where=length > 1e-14)


def trial(r, world, mode):
    rng = np.random.default_rng([591128, r, int(world == "interaction")])
    x = rng.normal(size=(128+2048, 8))
    a, b = x[:, 0], x[:, 1]
    if world == "interaction":
        a, b = np.sign(a*x[:, 2]), np.sign(b*x[:, 3])
    if mode == "multiclass":
        p = softmax(np.stack((a, b, -a-b), axis=1), axis=1)
        y = (rng.random((len(x), 1)) > p.cumsum(axis=1)).sum(axis=1)
        assert set(y[:128]) == {0, 1, 2}
        model = GradientBoostingClassifier
    else:
        mean = a + .6*b
        y = mean + .7*rng.normal(size=len(x))
        model = GradientBoostingRegressor
    for depth in (1, 3):
        m = model(n_estimators=32, max_depth=depth, learning_rate=.08,
                  min_samples_leaf=5, random_state=591128+r).fit(x[:128], y[:128])
        if mode == "multiclass":
            z = np.stack([m.init_.predict_log_proba(x), *m.staged_decision_function(x)], axis=1)
            np.testing.assert_allclose(softmax(z[:, -1], axis=1), m.predict_proba(x), atol=1e-12)
            loss = logsumexp(z[:, -1], axis=1) - (p*z[:, -1]).sum(1)
            f = z-z.mean(axis=2, keepdims=True)  # factor sqrt(2/(K-1))=1
            g = z+np.sin(np.arange(33))[None, :, None]
            np.testing.assert_allclose(geometry(f), geometry(g-g.mean(2, keepdims=True)), atol=1e-12)
        else:
            z = np.stack([m.init_.predict(x), *m.staged_predict(x)], axis=1)
            np.testing.assert_allclose(z[:, -1], m.predict(x), atol=1e-12)
            scale = y[:128].std(ddof=1)
            f = z[:, :, None]/scale
            loss = ((mean-z[:, -1])**2 + .7**2)/scale**2
            np.testing.assert_allclose(geometry(f), geometry(17*f+31), atol=1e-11)
        s = geometry(f)
        assert s.min() > -1e-10 and s.max() <= 1
        yield dict(mode=mode, world=world, repeat=r, depth=depth, risk=loss[128:].mean(),
                   train=s[:128].mean(), test=s[128:].mean(), w1=wasserstein_distance(s[:128], s[128:]))


def main():
    rows = []
    for mode in ("multiclass", "regression"):
        for world in ("additive", "interaction"):
            a = [z for r in range(24) for z in trial(r, world, mode)]
            rows.extend(a)
            for k in ("risk", "train", "w1"):
                values = np.array([z[k] for z in a]).reshape(24, 2)
                diff = values[:, 0]-values[:, 1]
                print(mode, world, k, values.mean(0), diff.mean(), diff.std(ddof=1)/np.sqrt(24))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
