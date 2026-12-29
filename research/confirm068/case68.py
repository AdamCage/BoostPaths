"""Post hoc attribution of the ten accepted members of a single SLID split."""

import argparse
import csv
import gzip
import os
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

for library in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA"):
    os.environ[library + "_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import academic68
import numpy as np
import pandas as pd
from academic_check import _rebuild
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from boostpaths import blendpair as bp
from boostpaths.validated_kernel import _contributions

PAIR = (0, 1)


def sample():
    src = academic68._sources()[7]
    assert (src["task"], src["numeric"], src["categorical"]) == (
        "slid94",
        "wages education age",
        "language",
    )
    assert (src["target"], src["negative"], src["positive"]) == (
        "sex",
        "Male",
        "Female",
    )
    raw = academic68._raw(src, offline=True)
    (_, x, y), rec = academic68._parse(src, raw, 8)
    assert rec["sha256"] == academic68._csv(academic68.STATS)[7]["sha256"]
    x2, y2 = _rebuild(src, 8)
    assert np.array_equal(x, x2) and np.array_equal(y, y2)
    assert x.shape == (3000, 6) and np.unique(x, axis=0).shape == x.shape
    rng = np.random.default_rng([680201, int.from_bytes(b"slid94", "little"), 3])
    order = rng.permutation(len(y))
    seed = int(rng.integers(1 << 30))
    tr, te = order[:128], order[128:]
    assert not np.intersect1d(tr, te).size
    folds = list(
        StratifiedKFold(3, shuffle=True, random_state=seed).split(x[tr], y[tr])
    )
    assert all(not np.intersect1d(a, v).size for a, v in folds)
    assert np.array_equal(
        np.sort(np.concatenate([v for _, v in folds])), np.arange(128)
    )
    return x[tr], y[tr], x[te], y[te], folds, seed


def loss(y, z):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def delta(y, z, d):
    return loss(y, z + d) - loss(y, z)


def ref(sub, x, y):
    b = bp.baseline(y)
    return b + bp.columns(sub, x, b)[:, 1:3] @ [0.7, 0.3]


def one(x, y, test, yt, folds, seed):
    fits, held = [], []
    original_fit, original_held = bp.fit_block, bp.heldout

    def capture_fit(*args):
        model = original_fit(*args)
        fits.append(model)
        return model

    def capture_held(*args):
        result = original_held(*args)
        held.append(result)
        return result

    with (
        patch.object(bp, "fit_block", capture_fit),
        patch.object(bp, "heldout", capture_held),
    ):
        model = bp.BlendPairBoost(seed=seed).fit(x, y, folds=folds)
    assert len(held) == 1 and len(fits) == 4 and fits[-1] is model.fitted_
    assert model.target_.pair == PAIR and model.simple_weight_ == 0
    gain = model.gains_[PAIR]
    w = model.target_weight_
    entries = []
    internal = np.zeros((2, len(y)))
    for k, ((a, v), sub) in enumerate(zip(folds, fits[:3], strict=True), 1):
        r = ref(sub, x[v], y[a])
        pair = sub[2]
        matched = [f for f in held[0][-1][PAIR] if np.array_equal(f[1], v)]
        assert len(matched) == 1 and np.array_equal(matched[0][0], a)
        assert np.allclose(matched[0][2], r, atol=1e-14, rtol=0)
        d = np.mean([_contributions(p, x[v], [PAIR])[0] for p in pair], axis=0)
        s, radius = bp.evidence(pair, x[v], y[v], r)[PAIR]
        assert abs(d @ (y[v] - expit(r)) - s) < 1e-12
        h = s - 0.5 * radius
        term = bp.term(x[a], y[a], PAIR)
        t = term.margin(x[v])
        u = t @ (y[v] - expit(r))
        v2 = 0.25 * (t @ t)
        internal[:, v] = np.vstack([r, r + w * t])
        ext = ref(sub, test, y[a])
        entries.append(
            {
                "fold": k,
                "n": len(v),
                "s": s,
                "radius": radius,
                "h": h,
                "h_share": h / gain,
                "h_omit": gain - h,
                "pass_omit": int(gain - h > np.log(24)),
                "path_delta": delta(y[v], r, d),
                "term_s": u,
                "term_v": v2,
                "inner_ref": loss(y[v], r),
                "inner_delta": delta(y[v], r, w * t),
                "outer_fold_delta": delta(yt, ext, w * term.margin(test)),
            }
        )
    u = sum(z["term_s"] for z in entries)
    v2 = sum(z["term_v"] for z in entries)
    assert abs(sum(z["h"] for z in entries) - gain) < 1e-12
    assert abs(np.clip(u / (4 + v2), 0, 1) - w) < 1e-12
    for z in entries:
        z["term_s_share"] = z["term_s"] / u
        z["weight_omit"] = np.clip((u - z["term_s"]) / (4 + v2 - z["term_v"]), 0, 1)
    full = model.decision_function(test)
    target = w * model.target_.margin(test)
    out = np.vstack([full - target, full, ref(fits[-1], test, y), target])
    return entries, internal, out, gain, w


def audit():
    x, y, test, yt, folds, seed0 = sample()
    recorded = pd.read_csv(HERE / "external_target.csv")
    assert len(recorded) == 10
    with gzip.open(HERE / "external_curve.csv.gz", "rt", encoding="utf-8") as src:
        digests = {
            int(r["step"]): r["digest"]
            for r in csv.DictReader(src)
            if r["task"] == "slid94"
            and r["model"] == "Blend"
            and r["B"] == "128"
            and r["repeat"] == "3"
            and r["targeted"] == "1"
            and int(r["fit_ns"]) <= 10**9
        }
    assert sorted(digests) == list(range(1, 11))
    inner = np.zeros((2, len(y)))
    outer = np.zeros((4, len(yt)))
    rows = []
    for i, row in enumerate(recorded.itertuples(), 1):
        assert (row.task, row.B, row.repeat, row.step, row.a, row.b) == (
            "slid94",
            128,
            3,
            i,
            *PAIR,
        )
        seed = (
            seed0
            if i == 1
            else int(np.random.default_rng([seed0, 641901, i - 1]).integers(1 << 30))
        )
        assert seed == row.seed
        results, margins, out, gain, weight = one(x, y, test, yt, folds, seed)
        assert abs(gain - row.gain) < 1e-12 and abs(weight - row.weight) < 1e-12
        inner += margins
        outer += out
        base, full, baseline, adj = outer / i
        assert sha256(full.astype("<f8").tobytes()).hexdigest() == digests[i]
        assert abs(loss(yt, full) - row.auto) < 1e-12
        assert abs(loss(yt, base) - row.no_target) < 1e-12
        for z in results:
            rows.append(
                dict(
                    step=i,
                    seed=seed,
                    gain=gain,
                    weight=weight,
                    **z,
                    inner_prefix_delta=loss(y, inner[1] / i) - loss(y, inner[0] / i),
                    outer_ref_prefix_delta=delta(yt, baseline, adj),
                    outer_prefix_delta=loss(yt, full) - loss(yt, base),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        df = audit()
    path = HERE / "case_folds.csv"
    if args.check:
        pd.testing.assert_frame_equal(pd.read_csv(path), df, atol=1e-12, rtol=1e-12)
    else:
        df.to_csv(path, index=False, mode="x")
    print(df.groupby("fold").mean().T.round(6).to_string())
    print(df.iloc[-1, -3:].to_string())
