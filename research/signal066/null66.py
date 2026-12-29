"""Paired synthetic noise check of the final and intermediate 066 filters."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from unittest.mock import patch

# Set the single-threaded numerical environment before loading NumPy.
from honest_noise import CUTS, HERE, REPS, SIZES, generate  # isort: skip

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

from boostpaths import signalpair as sp

REFS = ("Off", "FinalFresh", "Signal")
KEYS = ["B", "repeat", "model"]
EPS = 1.0e-10


def count(paths):
    return sum(int(p.trace[:, 9].sum()) for p in paths)


def one(job):
    r, n = job
    x, y, test, truth, seed, folds = generate((r, n, 128, "noise"), stream=630301)
    assert np.all(truth == 0.5)
    solve = sp.evidence
    pieces = []

    def record(*args):
        block = solve(*args)
        pieces.append(block)
        return block

    # Observe the three calls without altering their arguments or results.
    with patch.object(sp, "evidence", record):
        model = sp.SignalPairBoost(seed=seed).fit(x, y, folds=folds)
    assert len(pieces) == 3
    total = {}
    for part in pieces:
        for key, pair in part.items():
            total.setdefault(key, np.zeros(2))[:] += pair
    assert total.keys() == model.gains_.keys()
    for key, (s, v) in total.items():
        assert abs(s - 0.5 * v - model.gains_[key]) < 1.0e-11
    accepted = {
        f"tau{tau:g}": {
            key
            for key, (s, v) in total.items()
            if v > 0 and s > max(0.5 * v, tau * np.sqrt(v))
        }
        for tau in CUTS
    }
    accepted["Signal"] = model.approved_
    assert accepted["Signal"] == {
        key for key, (s, v) in total.items() if s - 0.5 * v > np.log(2)
    }
    assert (
        accepted["tau0"] >= accepted["tau0.5"] >= accepted["tau1"] >= accepted["tau1.5"]
    )
    assert accepted["tau0"] >= accepted["Signal"]

    active = model.active_
    u = model.predict_components(test)
    z_signal = model.decision_function(test)
    w = model.coef_
    off = (w[0] + w[2]) * u[:, 0] + w[1] * u[:, 1] + w[4]

    def predict(pair):
        if not active:
            return z_signal.copy()
        p = sp.pair_parts(pair, test) - [model.constant_logit_, 0.0]
        return np.column_stack([u[:, :2], p]) @ w[:4] + w[-1]

    fresh = sp.paths(x, y, seed + 24576, "fresh", members=2) if active else []
    logits = {"Off": off, "FinalFresh": predict(fresh)}
    potential = {"Off": 0, "FinalFresh": 0}
    for name, keys in accepted.items():
        if name == "Signal" and active:
            full = model.paths_
        else:
            # Even inactive paths are reconstructed for the counterfactual count.
            # Their contribution to final predictions is exactly zero.
            full = sp.paths_validated(x, y, seed + 24576, keys)
        potential[name] = count(full)
        logits[name] = predict(full)
        if not potential[name]:
            np.testing.assert_allclose(
                logits[name], logits["FinalFresh"], atol=1.0e-12, rtol=0
            )
    np.testing.assert_allclose(logits["Signal"], z_signal, atol=1.0e-12, rtol=0)
    logits["Signal"] = z_signal
    assert model.repeat_count_ == potential["Signal"] * active
    if r in (REPS.start, REPS.stop - 1):
        for name, policy in (("Off", "off"), ("FinalFresh", "final_fresh")):
            api = sp.SignalPairBoost(seed=seed, policy=policy).fit(x, y, folds=folds)
            np.testing.assert_allclose(
                api.decision_function(test), logits[name], rtol=0, atol=1.0e-12
            )
    rows = []
    for name, z in logits.items():
        changed = {
            f"diff_{ref}": float(np.max(np.abs(z - logits[ref]))) for ref in REFS
        }
        enabled = bool(active and name != "Off")
        rows.append(
            {
                "repeat": r,
                "B": n,
                "model": name,
                "seed": seed,
                "loss": np.mean(np.logaddexp(0.0, z) - truth * z),
                "candidate_count": len(total) if name in accepted else 0,
                "approved": len(accepted.get(name, ())),
                "active": int(enabled),
                "main": float(w[2]) if enabled else 0.0,
                "interaction": float(w[3]) if enabled else 0.0,
                "potential": potential[name],
                "replays": potential[name] if enabled else 0,
                **changed,
            }
        )
    return rows


def verify(data):
    methods = (*REFS, *(f"tau{v:g}" for v in CUTS))
    expected = pd.MultiIndex.from_product([SIZES, REPS, methods], names=KEYS)
    assert expected.sort_values().equals(
        pd.MultiIndex.from_frame(data[KEYS]).sort_values()
    )
    assert np.isfinite(data.loss).all() and (data.loss >= np.log(2) - 1.0e-13).all()
    assert data.replays.eq(data.active * data.potential).all()
    assert data.active.eq((data.main > 0) | (data.interaction > 0)).all()
    assert (data.potential.eq(0) | data.approved.gt(0)).all()
    assert (
        data.diff_FinalFresh.le(EPS) | data.replays.gt(0) | data.model.eq("Off")
    ).all()
    assert (data.diff_Off.le(EPS) | data.active.eq(1)).all()
    assert (
        data[data.model != "Off"]
        .groupby(["repeat", "B"])[["main", "interaction"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    old = pd.read_csv(HERE / "honest_noise_rows.csv")
    old["model"] = old.tau.map(lambda v: f"tau{v:g}")
    shared = data.merge(old, on=KEYS + ["seed", "approved"], validate="one_to_one")
    assert len(shared) == len(old) == len(REPS) * len(SIZES) * len(CUTS)
    assert shared.replays_y.eq(shared.potential).all()
    assert shared.candidates.eq(shared.candidate_count).all()


def stats(data):
    frequencies = []
    paired = []
    for (n, name), frame in data.groupby(["B", "model"]):
        events = {
            "approval": frame.approved > 0,
            "active": frame.active > 0,
            "both": (frame.approved > 0) & (frame.active > 0),
            "weight_I": frame.interaction > 0,
            "potential": frame.potential > 0,
            "execution": frame.replays > 0,
            **{f"changed_{k}": frame[f"diff_{k}"] > EPS for k in REFS},
        }
        row = {
            "B": n,
            "model": name,
            "n": len(frame),
            "loss": frame.loss.mean(),
            "mean_approved": frame.approved.mean(),
            "mean_replays": frame.replays.mean(),
        }
        for event, idx in events.items():
            m = int(idx.sum())
            interval = binomtest(m, len(frame)).proportion_ci(
                confidence_level=0.95, method="exact"
            )
            row[event] = m
            row[event + "_lo"] = interval.low
            row[event + "_hi"] = interval.high
        frequencies.append(row)
        wide = data[data.B == n].pivot(index="repeat", columns="model", values="loss")
        for ref in REFS:
            if name == ref:
                continue
            d = wide[name] - wide[ref]
            se = d.std(ddof=1) / np.sqrt(len(d))
            rad = t.ppf(0.975, len(d) - 1) * se
            paired.append(
                {
                    "B": n,
                    "model": name,
                    "reference": ref,
                    "n": len(d),
                    "estimate": d.mean(),
                    "mcse": se,
                    "lo": d.mean() - rad if se else np.nan,
                    "hi": d.mean() + rad if se else np.nan,
                    "different_logits": row["changed_" + ref],
                    "different_risk": int((d.abs() > 1.0e-12).sum()),
                    "wins": int((d < -1.0e-12).sum()),
                    "worse": int((d > 1.0e-12).sum()),
                }
            )
    return pd.DataFrame(frequencies), pd.DataFrame(paired)


def check_unchanged_example():
    """Post hoc diagnostic of a replayed history with unchanged final logits."""
    x, y, _, _, seed, folds = generate((9403, 128, 128, "noise"), stream=630301)
    m = sp.SignalPairBoost(seed=seed).fit(x, y, folds=folds)
    fresh = sp.paths(x, y, seed + 24576, "fresh", members=2)
    assert m.approved_ == {(116, 121)} and m.repeat_count_ == 3
    for actual, control in zip(m.paths_, fresh, strict=True):
        used = np.flatnonzero(actual.trace[:, 9])
        cols = actual.columns()
        assert np.all(cols[used - 1] == [116, 121])
        assert not np.all(cols[used] == [116, 121], axis=1).any()
        np.testing.assert_array_equal(actual.splits, control.splits)
        np.testing.assert_array_equal(actual.values, control.values)


def main(args):
    path = HERE / "null_rows.csv"
    reps = [REPS.start, REPS.stop - 1] if args.action == "check" else REPS
    jobs = list(product(reps, SIZES))
    rows = one(jobs[0])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(one, jobs[1:]), 2):
            rows.extend(batch)
            if i % 128 == 0:
                print(i, len(jobs), flush=True)
    observed = pd.DataFrame(rows)
    if args.action == "build":
        data = observed
        verify(data)
        data.to_csv(path, index=False, float_format="%.17g")
    else:
        check_unchanged_example()
        data = pd.read_csv(path, converters={"loss": float})
        verify(data)
        pd.testing.assert_frame_equal(
            data[data["repeat"].isin(reps)].reset_index(drop=True),
            observed,
            check_dtype=False,
            check_exact=False,
            atol=2.0e-11,
            rtol=1.0e-12,
        )
    frequencies, paired = stats(data)
    for name, summary in (("summary", frequencies), ("effects", paired)):
        dest = HERE / f"null_{name}.csv"
        if args.action == "build":
            summary.to_csv(dest, index=False, float_format="%.17g")
        else:
            pd.testing.assert_frame_equal(
                pd.read_csv(dest),
                summary,
                check_dtype=False,
                check_exact=False,
                atol=2.0e-12,
                rtol=1.0e-12,
            )
    print(
        frequencies[
            [
                "B",
                "model",
                "loss",
                "approval",
                "active",
                "weight_I",
                "both",
                "potential",
                "execution",
                "changed_FinalFresh",
                "changed_Off",
                "changed_Signal",
            ]
        ].to_string(index=False)
    )
    print(
        paired[(paired.model == "Signal") | (paired.reference == "Signal")].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "check", "replay"))
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    main(cli.parse_args())
