"""Recompute paired effects and validate all replay masks using stored counts."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from mech_run import DESIGNS, HERE, LAWS, POLICIES, REPS, ROWS, SIZES
from scipy.stats import t

MASKS = [f"mask{k}_{m}" for k in range(4) for m in range(2)]
FULL = ["repeat", "B", "design", "law"]
LEVELS = FULL[1:]
INTERACTIONS = ("xor", "switch", "shift")
N = len(REPS)
SCALE = t.ppf(0.975, N - 1) / np.sqrt(N)


def validate(frame):
    keys = [*FULL, "model"]
    actual = frame.set_index(keys).index
    expected = pd.MultiIndex.from_tuples(
        product(REPS, SIZES, DESIGNS, LAWS, POLICIES), names=keys
    )
    assert actual.is_unique and actual.sort_values().equals(expected.sort_values())
    assert (
        np.isfinite(frame.select_dtypes("number").drop(columns="api_max_error"))
        .all()
        .all()
    )
    assert frame.groupby("repeat").seed.nunique().eq(1).all()
    assert frame.loss.gt(0).all()
    assert frame[["gate", "main", "pair", "kernel"]].ge(0).all().all()
    assert frame.rho.between(0, 1).all()
    assert frame.alpha.between(0.5, 1).all()
    np.testing.assert_allclose(frame.rho, np.clip(frame.agreement / 4, 0, 1))
    np.testing.assert_allclose(
        frame.alpha, 0.5 + 0.5 * np.clip(frame.agreement / 6, 0, 1)
    )
    must = frame.repeat.eq(REPS.start) & frame.law.isin(("linear", "shift"))
    assert frame.api_max_error.notna().equals(must) and must.sum() == 40
    assert frame.loc[must, "api_max_error"].max() < 1e-8
    assert frame[MASKS].ge(0).all().all() and frame[MASKS].le(127).all().all()
    assert frame.permits.eq(frame.mask3_0 + frame.mask3_1).all()
    final = frame[["mask3_0", "mask3_1"]]
    assert frame.runs.between(
        final.gt(0).sum(axis=1), np.minimum(final, 128 - final).sum(axis=1)
    ).all()
    assert frame.loc[frame.model.isin(["Fresh", "Off"]), MASKS].eq(0).all().all()
    assert frame.loc[frame.model == "Always", MASKS].eq(127).all().all()
    assert frame.loc[frame.model == "Off", ["main", "pair", "wins01"]].eq(0).all().all()
    for lower, upper in [
        ("runs", "permits"),
        ("replays", "permits"),
        ("replays01", "wins01"),
        ("wins_after01", "replays01"),
        ("replays01", "replays"),
    ]:
        assert frame[lower].between(0, frame[upper]).all()
    auto = frame[frame.model == "Auto"].set_index(FULL)
    permuted = frame[frame.model == "Permuted"].set_index(FULL)
    fresh = frame[frame.model == "Fresh"].set_index(FULL)
    pd.testing.assert_frame_equal(auto[MASKS], permuted[MASKS])
    none = auto[MASKS].sum(axis=1).eq(0)
    for comparison in [permuted, fresh]:
        np.testing.assert_allclose(
            auto.loss[none], comparison.loss[none], atol=1e-12, rtol=0
        )


def effects(frame):
    losses = frame.pivot(index=FULL, columns="model", values="loss").reset_index()
    pooled = (
        losses[losses.law.isin(INTERACTIONS)]
        .groupby(FULL[:-1])[list(POLICIES)]
        .mean()
        .reset_index()
    )
    pooled["law"] = "three"
    losses = pd.concat([losses, pooled], ignore_index=True)
    paired = losses.set_index(["repeat", "B", "law"])
    copies = paired[paired.design == "copies"].drop(columns="design")
    iid = paired[paired.design == "iid"].drop(columns="design")
    assert copies.index.equals(iid.index)
    diff = (copies - iid).reset_index()
    diff["design"] = "copies_minus_iid"
    rows = []
    for group, part in pd.concat([losses, diff]).groupby(LEVELS):
        assert len(part) == N and part.repeat.nunique() == N
        result = dict(zip(LEVELS, group, strict=True))
        result["n"] = N
        for model in POLICIES:
            result[model] = part[model].mean()
            if model == "Auto":
                continue
            delta = part.Auto - part[model]
            d = "d_" + model
            result[d] = delta.mean()
            result[d + "_low"] = delta.mean() - SCALE * delta.std(ddof=1)
            result[d + "_high"] = delta.mean() + SCALE * delta.std(ddof=1)
        rows.append(result)
    return pd.DataFrame(rows)


def diagnostics(frame):
    final = frame[["mask3_0", "mask3_1"]]
    uniform = (final * (128 - final) / 127).sum(axis=1)
    frame = frame.assign(expected_runs_after_shuffle=uniform)
    cols = [
        "permits",
        "runs",
        "expected_runs_after_shuffle",
        "replays",
        "wins01",
        "replays01",
        "wins_after01",
        "rho",
        "alpha",
        "gate",
        "main",
        "pair",
        "kernel",
    ]
    table = frame.groupby([*LEVELS, "model"])[cols].mean()
    return table.reset_index()


def main(check):
    frame = pd.read_csv(ROWS)
    validate(frame)
    results = effects(frame)
    for name, table in [("mech_effects", results), ("mech_trace", diagnostics(frame))]:
        file = HERE / (name + ".csv")
        if check:
            pd.testing.assert_frame_equal(
                pd.read_csv(file),
                table,
                check_exact=False,
                check_dtype=False,
                rtol=1e-10,
                atol=1e-11,
            )
        else:
            table.to_csv(file, index=False, float_format="%.17g")
    fields = [
        *LEVELS,
        "Auto",
        "d_Permuted",
        "d_Permuted_low",
        "d_Permuted_high",
        "d_Fresh",
        "d_Always",
        "d_Off",
    ]
    print(len(frame), frame.api_max_error.count(), frame.api_max_error.max())
    print(results[fields].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
