"""Independent held-out reference reconstruction, without the experiment's fitting loop."""

import argparse

import nested70 as study
import nested_stats as stats
import numpy as np
from scipy.special import expit, log_expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from boostpaths.blend_components import term
from boostpaths.blendpair import BlendPairBoost
from boostpaths.decisionpair import baseline
from boostpaths.pair_screen import path
from boostpaths.probepair import ProbePairBoost


def risk(y, z):
    return float(-np.mean(y * log_expit(z) + (1 - y) * log_expit(-z)))


def compare(batch, row):
    x, y, test, yt, folds, seed = batch
    model = ProbePairBoost(seed=seed).fit(x, y, folds=folds)
    off = model.base_margin(test)
    values = model.decision_function(test)
    assert abs(risk(yt, off) - row.off) < 1e-12
    assert abs(risk(yt, values) - row.A1) < 1e-12
    assert abs(model.target_weight_ - row.A1_w) < 1e-12
    if not folds:
        assert model.fallback_ and row.fallback
        return
    key = model.decision_.pair
    full_term = term(x, y, key) if key is not None else None
    incr = full_term.margin(test) if full_term is not None else np.zeros(len(test))
    scores, variances = [], []
    support = 0
    for j in range(3):
        parts = folds
        if j:
            rng = np.random.default_rng([700303, seed, j])
            state = int(rng.integers(1 << 30))
            parts = list(
                StratifiedKFold(n_splits=3, shuffle=True, random_state=state).split(
                    x, y
                )
            )
        r, d = np.zeros_like(y, dtype=float), np.zeros_like(y, dtype=float)
        used = []
        for i, (a, b) in enumerate(parts):
            assert not np.intersect1d(a, b).size
            used.extend(b)
            local_seed = seed + 8192 * i
            # Reconstruct the inner folds explicitly and call the other Off implementation.
            inner = local_seed - 24576
            assert inner >= 0
            if min(y[a].sum(), len(a) - y[a].sum()) < 3:
                r[b] = baseline(y[a])
            else:
                inner_cv = list(
                    StratifiedKFold(3, shuffle=True, random_state=inner).split(
                        x[a], y[a]
                    )
                )
                off_model = BlendPairBoost(policy="off", seed=inner).fit(
                    x[a], y[a], folds=inner_cv
                )
                r[b] = off_model.decision_function(x[b])
            proposal = path(x[a], y[a], local_seed)
            if proposal is not None:
                support += int(proposal == key)
                d[b] = term(x[a], y[a], proposal).margin(x[b])
        assert sorted(used) == list(range(len(y)))
        scores.append(float(np.sum(d * (y - expit(r)))))
        variances.append(float(d @ d / 4))
        assert abs(risk(y, r) - row[f"nested_loss{j}"]) < 1e-12
        assert abs(scores[-1] - row[f"sn{j}"]) < 1e-12
        assert abs(variances[-1] - row[f"radius{j}"]) < 1e-12
        if j in (0, 2):
            k = j + 1
            v = np.mean(variances)
            w = (
                min(1.0, max(0.0, (np.mean(scores) - np.sqrt(v)) / (4 + v)))
                if key is not None
                else 0.0
            )
            for name, step in [
                (f"N{k}", w),
                (f"N{k}s", w if support >= 2 * k else 0.0),
            ]:
                assert abs(step - row[name + "_w"]) < 1e-12
                assert abs(risk(yt, off + step * incr) - row[name]) < 1e-12


def check():
    seen = set()
    n = 0
    for stage in study.STAGES:
        frame = stats.read(stage).set_index(study.KEY)
        first = frame.index.get_level_values("task").min()
        for task, law, rep, balanced, _, batch in study.inputs(stage):
            b = len(batch[1])
            row = frame.loc[(task, law, rep, balanced, b)]
            if task == first and rep == 0:
                pass
            elif row.fallback and "fallback" not in seen:
                seen.add("fallback")
            elif row.inner_fallback0 > 0 and "inner" not in seen:
                seen.add("inner")
            else:
                continue
            compare(batch, row)
            n += 1
    assert n >= 22
    print(f"Checked {n} matched fits against standard Probe and nested Blend Off.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check", action="store_true", help="Also recompute all summary CSVs."
    )
    if cli.parse_args().check:
        stats.verify(True)
    with threadpool_limits(limits=1):
        check()
