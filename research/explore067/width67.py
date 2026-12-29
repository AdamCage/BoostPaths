"""067. Width sensitivity of the frozen Local gain and targeted step."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

for key in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA"):
    os.environ[key + "_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from boostpaths import blendpair as bp
from boostpaths.validated_kernel import _contributions, evidence

WIDTHS = (2, 6, 12, 24, 64, 128)
HISTORIES = 48
PAIR = (0, 1)
LOW, HIGH = np.log(2.0), np.log(24.0)


def generate(i):
    rng = np.random.default_rng([670706, i])
    bits = rng.integers(0, 2, size=(1152, 2))
    x = np.column_stack([bits, rng.normal(size=(len(bits), 126))])
    truth = np.where(bits[:, 0] != bits[:, 1], 0.9, 0.1)
    both = [("xor", truth), ("noise", np.full(len(x), 0.5))]
    labels = [(law, t, (rng.random(len(x)) < t).astype(float)) for law, t in both]
    seed = int(rng.integers(1 << 30))
    return x, labels, seed


def bound(s, v):
    t = min(1.0, max(0.0, s / v)) if v > 0 else 0.0
    return t, t * s - t * t * v / 2


def observe(x, y, test, truth, folds, seed):
    scores = {}
    exact = 0.0
    ref_loss = 0.0
    n_held = 0
    nominations = 0
    wins = 0.0
    captures = 0

    def trace(paths, q, labels, reference):
        nonlocal exact, ref_loss, n_held, nominations, wins, captures
        _, valid = folds[captures]
        captures += 1
        np.testing.assert_array_equal(q, x[valid])
        np.testing.assert_array_equal(labels, y[valid])
        pairs = evidence(paths, q, labels, reference)
        for key, (s, v) in pairs.items():
            scores.setdefault(key, np.zeros(2))[:] += [s, v]
        for path in paths:
            cols = np.sort(path.columns(), axis=1)
            wins += np.all(cols == PAIR, axis=1).sum() / len(paths)
        if PAIR in pairs:
            nominations += 1
            d = sum(_contributions(path, q, [PAIR])[0] for path in paths) / len(paths)
            e = labels - expit(reference)
            np.testing.assert_allclose(
                pairs[PAIR], (d @ e, d @ d / 4), atol=2e-12, rtol=0.0
            )
            before = np.logaddexp(0.0, reference) - labels * reference
            after = np.logaddexp(0.0, reference + d) - labels * (reference + d)
            n_held += len(labels)
            ref_loss += before.sum()
            exact += sum(before - after)
        return pairs

    with patch.object(bp, "evidence", trace):
        model = bp.BlendPairBoost(seed=seed).fit(x, y, folds=folds)
    assert captures == 3 and not model.fallback_
    assert set(scores) == set(model.gains_)
    for key, (s, v) in scores.items():
        assert abs(s - v / 2 - model.gains_[key]) < 2e-10
    s, v = scores.get(PAIR, (0.0, 0.0))
    h = s - 0.5 * v
    t, ht = bound(s, v)
    best = max(model.gains_.values(), default=-np.inf)
    relaxed = sum(int(bound(a, b)[1] > HIGH) for a, b in scores.values())
    strict = sum(int(g > HIGH) for g in model.gains_.values())
    z, change, simple, target = model.predict_components(test).T
    logit = model.decision_function(test)
    raw = (1 - model.simple_weight_) * (z + change) + model.simple_weight_ * simple
    np.testing.assert_allclose(
        logit, raw + (1 - model.simple_weight_) * target, rtol=0.0, atol=5e-14
    )

    def risk(f):
        return np.mean(np.logaddexp(0.0, f) - truth * f)

    target_pair = model.target_.pair if model.target_ is not None else (-1, -1)
    return {
        "proposed": int(nominations > 0),
        "blocks": nominations,
        "n_held": n_held,
        "wins": wins / 3.0,
        "s": s,
        "v": v,
        "h": h,
        "shrink": t,
        "h_opt": ht,
        "exact": exact,
        "ref_loss": ref_loss,
        "positive": int(s > 0),
        "negative_bound": int(h < 0),
        "rescued": int(h <= HIGH < ht),
        "exact_pass": int(exact > HIGH),
        "accepted": int(PAIR in model.approved_),
        "high": int(h > HIGH),
        "high_opt": int(ht > HIGH),
        "strict": strict,
        "relaxed": relaxed,
        "any_high": int(best > HIGH),
        "any_opt": int(relaxed > 0),
        "any_approve": int(bool(model.approved_)),
        "active": int(model.active_),
        "replay": int(model.replay_),
        "repeat_count": model.repeat_count_,
        "targeted": int(model.target_ is not None),
        "correct": int(target_pair == PAIR),
        "step": model.target_weight_,
        "loss": risk(logit),
        "removed": risk(raw),
        "delta": risk(logit) - risk(raw),
    }


def history(i):
    x, labels, seed = generate(i)
    out = []
    with threadpool_limits(limits=1):
        for (law, truth, y), n in product(labels, (64, 128)):
            folds = list(
                StratifiedKFold(3, shuffle=True, random_state=seed).split(x[:n], y[:n])
            )
            for p in WIDTHS:
                rec = observe(x[:n, :p], y[:n], x[128:, :p], truth[128:], folds, seed)
                out.append(
                    dict(
                        i=i,
                        law=law,
                        B=n,
                        p=p,
                        seed=seed,
                        positives=int(y[:n].sum()),
                        **rec,
                    )
                )
    return out


def summary(data):
    group = ["law", "B", "p"]
    expected = set(product(range(HISTORIES), ["xor", "noise"], (64, 128), WIDTHS))
    assert set(data.set_index(["i", *group]).index) == expected and len(data) == len(
        expected
    )
    assert (
        data.groupby(["i", "law", "B"])[["seed", "positives"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert data.groupby("i").seed.nunique().eq(1).all()
    assert np.isfinite(data.select_dtypes("number")).all().all()
    np.testing.assert_allclose(data.h, data.s - data.v / 2, atol=1.0e-11, rtol=0)
    np.testing.assert_allclose(
        data.delta, data.loss - data.removed, atol=1.0e-13, rtol=0
    )
    np.testing.assert_allclose(
        data.h_opt,
        data.s * data.shrink - 0.5 * data.v * data.shrink**2,
        atol=1.0e-11,
        rtol=0,
    )
    assert np.all(data.h <= data.exact + 1e-10)
    assert np.all(data.h <= data.h_opt + 1e-10)
    assert np.all(data.strict <= data.relaxed)
    assert np.all(data.high_opt == data.high + data.rescued)
    assert np.all(data.accepted == data.h.gt(LOW))
    assert np.all(data.high == data.h.gt(HIGH))
    assert np.all(data.correct <= data.high)
    assert np.all(data.targeted <= data.any_high)
    assert np.all(data.targeted == data.step.gt(0))
    assert np.all(data.replay == data.repeat_count.gt(0))
    assert np.all(data.replay <= data.active)
    assert np.all(data.loc[data.p.eq(2), "replay"] == 0)
    assert np.all(data.loc[data.targeted.eq(0), "delta"].abs() < 1e-12)
    z = data.drop(columns=["i", "seed", "positives"]).groupby(group)
    table = z.mean()
    table["n"] = z.size()
    table["delta_se"] = z.delta.sem()
    table["ref_mean"] = z.ref_loss.sum() / z.n_held.sum()
    return table.reset_index()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--replay", action="store_true")
    opt = cli.parse_args()
    file = HERE / "width_rows.csv"
    dest = HERE / "width_summary.csv"
    if opt.check:
        data = pd.read_csv(file)
    else:
        results = []
        with ProcessPoolExecutor(opt.workers) as pool:
            for i, rec in enumerate(pool.map(history, range(HISTORIES)), 1):
                results.extend(rec)
                if i % 12 == 0:
                    print("histories", i, flush=True)
        data = pd.DataFrame(results)
    stats = summary(data)
    if opt.replay or opt.check:
        pd.testing.assert_frame_equal(
            data, pd.read_csv(file), check_dtype=False, rtol=1e-11, atol=1e-11
        )
        pd.testing.assert_frame_equal(
            stats, pd.read_csv(dest), check_dtype=False, rtol=1e-11, atol=1e-11
        )
    else:
        for obj, name in [(data, file), (stats, dest)]:
            obj.to_csv(name, index=False, float_format="%.17g")
    print("verified", len(data), "fits", len(stats), "summaries")
    print(
        stats.query("law=='xor'")[
            [
                "B",
                "p",
                "blocks",
                "s",
                "v",
                "h",
                "h_opt",
                "exact",
                "high",
                "correct",
                "loss",
                "delta",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
