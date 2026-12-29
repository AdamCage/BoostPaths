"""067. Matched synthetic check of a bounded Local step for the targeted refit only."""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

for env in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA"):
    os.environ[env + "_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import beta, t
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from boostpaths import blendpair as bp
from boostpaths.validated_kernel import evidence

COUNT = 96
WIDTHS = (2, 6, 12, 24, 64, 128)
TRUTH = (0, 1)
ABSENT = (-1, -1)
LIMIT = np.log(24.0)
KEYS = ["i", "law", "B", "p"]


def generate(i):
    rng = np.random.default_rng([670707, i])
    bits = rng.integers(0, 2, size=(1152, 2))
    x = np.column_stack([bits, rng.normal(size=(len(bits), 126))])
    truth = np.where(bits[:, 0] != bits[:, 1], 0.9, 0.1)
    both = [("xor", truth), ("noise", np.full(len(x), 0.5))]
    labels = [(law, t, (rng.random(len(x)) < t).astype(float)) for law, t in both]
    return x, labels, int(rng.integers(1 << 30))


def step(s, v):
    return min(1.0, max(0.0, s / v)) if v > 0 else 0.0


def maximum(scores):
    if not scores:
        return ABSENT, 0.0
    key = max(sorted(scores), key=scores.get)
    return (key if scores[key] > LIMIT else ABSENT), scores[key]


def run(x, y, q, truth, folds, seed):
    sv = {}
    held = {}
    target_fn = bp.targeted
    timers = {}

    def measured(name, fn, *args):
        t0 = time.perf_counter_ns()
        start = time.process_time_ns()
        result = fn(*args)
        timers[name + "_cpu_ns"] = time.process_time_ns() - start
        timers[name + "_wall_ns"] = time.perf_counter_ns() - t0
        return result

    def trace(*args):
        result = evidence(*args)
        for k, (s, v) in result.items():
            sv.setdefault(k, np.zeros(2))[:] += [s, v]
        return result

    def original(xx, yy, gains, blocks):
        held.update(blocks)
        return measured("old_step", target_fn, xx, yy, gains, blocks)

    with patch.object(bp, "evidence", trace), patch.object(bp, "targeted", original):
        model = bp.BlendPairBoost(seed=seed)
        measured("fit", lambda: model.fit(x, y, folds=folds))
    gains = model.gains_
    assert set(held) == set(gains) == set(sv) and not model.fallback_
    assert all(abs(gains[k] - s + v / 2) < 2e-10 for k, (s, v) in sv.items())
    assert model.approved_ == {k for k, h in gains.items() if h > np.log(2.0)}

    def alternate():
        scores = {}
        for k, (s, v) in sv.items():
            a = step(s, v)
            scores[k] = a * s - a * a * v / 2
        return scores, target_fn(x, y, scores, held)

    shrunk, (model2, weight2) = measured("new_step", alternate)
    assert all(shrunk[k] >= gains[k] - 2e-10 for k in gains)
    key1, h1 = maximum(gains)
    key2, h2 = maximum(shrunk)
    assert key1 == ABSENT or key2 != ABSENT
    a1, a2 = model.target_ is not None, model2 is not None
    if a1:
        assert model.target_.pair == key1
    if a2:
        assert model2.pair == key2
    z, d, simple, old = model.predict_components(q).T
    intercept = z + d
    base = intercept + model.simple_weight_ * (simple - intercept)
    new = weight2 * model2.margin(q) if a2 else np.zeros(len(q))
    first = intercept + old
    first += model.simple_weight_ * (simple - first)
    second = intercept + new
    second += model.simple_weight_ * (simple - second)
    np.testing.assert_array_equal(first, model.decision_function(q))
    if key1 == key2:
        assert model.target_weight_ == weight2
        np.testing.assert_array_equal(first, second)
    diff = second - first

    def loss(f):
        return float(np.mean(np.logaddexp(0.0, f) - truth * f))

    s, v = sv.get(TRUTH, (0.0, 0.0))
    return dict(
        old_key_a=key1[0],
        old_key_b=key1[1],
        new_key_a=key2[0],
        new_key_b=key2[1],
        old_max=h1,
        new_max=h2,
        old_pass=int(key1 != ABSENT),
        new_pass=int(key2 != ABSENT),
        old_use=int(a1),
        new_use=int(a2),
        old_pair=int(a1 and key1 == TRUTH),
        new_pair=int(a2 and key2 == TRUTH),
        old_weight=model.target_weight_,
        new_weight=weight2,
        stump=model.simple_weight_,
        old_count=sum(h > LIMIT for h in gains.values()),
        new_count=sum(h > LIMIT for h in shrunk.values()),
        replay=int(model.replay_),
        candidate=int(TRUTH in gains),
        s=s,
        v=v,
        length=step(s, v),
        h=s - v / 2,
        scaled=shrunk.get(TRUTH, 0.0),
        changed=int(np.max(abs(diff)) > 1.0e-12),
        base=loss(base),
        old=loss(first),
        new=loss(second),
        delta=loss(second) - loss(first),
        half=loss(first + diff / 2) - loss(first),
        slope=np.mean(diff * (expit(first) - truth)),
        **timers,
    )


def history(i):
    x, labels, seed = generate(i)
    out = []
    with threadpool_limits(limits=1):
        for (law, tau, y), n in product(labels, (64, 128)):
            folds = list(
                StratifiedKFold(3, shuffle=True, random_state=seed).split(x[:n], y[:n])
            )
            for p in WIDTHS:
                rec = run(x[:n, :p], y[:n], x[128:, :p], tau[128:], folds, seed)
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


def checks(data):
    expected = set(product(range(COUNT), ["xor", "noise"], (64, 128), WIDTHS))
    assert set(data.set_index(KEYS).index) == expected and len(data) == len(expected)
    assert np.isfinite(data.select_dtypes("number")).all().all()
    assert (
        data.groupby(["i", "law", "B"])[["seed", "positives"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert data.groupby("i").seed.nunique().eq(1).all()
    assert (
        data.old_pass.le(data.new_pass).all()
        and data.old_count.le(data.new_count).all()
    )
    for prefix in ("old", "new"):
        assert data[prefix + "_pass"].eq(data[prefix + "_max"].gt(LIMIT)).all()
        assert data[prefix + "_pass"].eq(data[prefix + "_key_a"].ge(0)).all()
        assert data[prefix + "_pass"].eq(data[prefix + "_count"].gt(0)).all()
        assert data[prefix + "_pass"].ge(data[prefix + "_use"]).all()
        assert data[prefix + "_use"].eq(data[prefix + "_weight"].gt(0)).all()
        assert data[prefix + "_weight"].between(0, 1).all()
        assert (
            data[prefix + "_pair"]
            .eq(
                data[prefix + "_use"].eq(1)
                & data[prefix + "_key_a"].eq(0)
                & data[prefix + "_key_b"].eq(1)
            )
            .all()
        )
        assert np.allclose(
            data.loc[data[prefix + "_use"].eq(0), prefix],
            data.loc[data[prefix + "_use"].eq(0), "base"],
            atol=2e-12,
            rtol=0.0,
        )
    assert data.new_max.ge(data.old_max - 2e-10).all()
    assert data.loc[data.changed.eq(0), "delta"].abs().max() < 1.0e-12
    assert (data.h - data.s + data.v / 2).abs().max() < 1.0e-10
    assert (
        data.scaled - data.length * data.s + data.length**2 * data.v / 2
    ).abs().max() < 1.0e-10
    assert (data.delta - data.new + data.old).abs().max() < 1.0e-12
    assert (data.half * 2 <= data.delta + 1.0e-12).all()
    assert (data.slope <= data.delta + 1.0e-12).all()
    assert data.fit_cpu_ns.ge(data.old_step_cpu_ns).all()
    same = (data.old_key_a == data.new_key_a) & (data.old_key_b == data.new_key_b)
    assert not data.loc[same, "changed"].any()


def aggregate(data):
    for law, g in data.groupby("law"):
        groups = [
            ("all", g),
            ("except6", g[g.p != 6]),
            *[(str(k), v) for k, v in g.groupby("p")],
        ]
        for width, z in groups:
            for n, m in [(0, z), *z.groupby("B")]:
                primary = law == "xor" and width in ("6", "all") and not n
                guard = law == "noise" and width == "all" and n != 0
                level = 0.975 if primary else 0.95
                by = m.groupby("i")
                d = by.delta.mean()
                assert len(d) == COUNT and by.size().nunique() == 1
                half = t.ppf((1 + level) / 2, COUNT - 1) * d.sem()
                changed = m[m.changed == 1]
                changed_units = int(by.changed.max().sum())
                upper = (
                    1.0
                    if changed_units == COUNT
                    else beta.ppf(0.95, 1 + changed_units, COUNT - changed_units)
                )
                yield {
                    "law": law,
                    "width": width,
                    "B": n,
                    "primary": primary,
                    "guard": guard,
                    "n": COUNT,
                    "splits": len(m),
                    "level": level,
                    "old": m.old.mean(),
                    "new": m.new.mean(),
                    "delta": d.mean(),
                    "lo": d.mean() - half,
                    "hi": d.mean() + half,
                    "win": int((d < -1e-12).sum()),
                    "tie": int((d.abs() <= 1.0e-12).sum()),
                    "worst": d.max(),
                    "old_pass": m.old_pass.sum(),
                    "new_pass": m.new_pass.sum(),
                    "old_use": m.old_use.sum(),
                    "new_use": m.new_use.sum(),
                    "old_pair": m.old_pair.sum(),
                    "new_pair": m.new_pair.sum(),
                    "changed": len(changed),
                    "changed_units": changed_units,
                    "upper_change": upper,
                    "switches": (
                        (m.old_pass == 1)
                        & ((m.old_key_a != m.new_key_a) | (m.old_key_b != m.new_key_b))
                    ).sum(),
                    "helped": (changed.delta < -1e-12).sum(),
                    "harmed": (changed.delta > 1e-12).sum(),
                    "wrong_direction": (changed.slope >= 0.0).sum(),
                    "half_helped": (changed.half < -1e-12).sum(),
                    "half_rescued": (
                        (changed.half < -1e-12) & (changed.delta > 1e-12)
                    ).sum(),
                    "half_wins": (changed.half < changed.delta - 1e-12).sum(),
                    "half_delta": m.half.mean(),
                    "raw_h": m.h.mean(),
                    "scaled_h": m.scaled.mean(),
                    "length": m.length.mean(),
                    "base": m.base.mean(),
                }


def main(args):
    raw = HERE / "shrink_rows.csv"
    results = HERE / "shrink_summary.csv"
    metadata = HERE / "shrink_run.json"
    if args.check:
        data = pd.read_csv(raw)
    else:
        started = time.perf_counter()
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = range(COUNT)
            for i, batch in enumerate(pool.map(history, jobs), 1):
                rows.extend(batch)
                if i % 16 == 0:
                    print(
                        "histories",
                        i,
                        round(time.perf_counter() - started, 1),
                        flush=True,
                    )
        elapsed = time.perf_counter() - started
        data = pd.DataFrame(rows)
    checks(data)
    out = pd.DataFrame(aggregate(data))
    if args.check or args.replay:
        old = pd.read_csv(raw)
        fields = [k for k in old if not k.endswith("_ns")]
        pd.testing.assert_frame_equal(
            data[fields], old[fields], atol=2e-11, rtol=1e-11, check_dtype=False
        )
        pd.testing.assert_frame_equal(
            out, pd.read_csv(results), atol=2e-11, rtol=1e-11, check_dtype=False
        )
        info = json.loads(metadata.read_text(encoding="utf-8"))
        assert (
            info["seed"] == 670707
            and info["histories"] == COUNT
            and info["fits"] == len(old)
        )
        for k in old:
            if k.endswith("_ns"):
                assert info[k] == int(old[k].sum())
    else:
        timing = {k: int(data[k].sum()) for k in data if k.endswith("_ns")}
        info = dict(
            seed=670707,
            histories=COUNT,
            workers=args.workers,
            fits=len(data),
            elapsed=elapsed,
            **timing,
        )
        data.to_csv(raw, index=False, float_format="%.17g")
        out.to_csv(results, index=False, float_format="%.17g")
        metadata.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(info)
    print(out[out.primary | out.guard].round(8).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    a = p.add_mutually_exclusive_group()
    a.add_argument("--check", action="store_true")
    a.add_argument("--replay", action="store_true")
    main(p.parse_args())
