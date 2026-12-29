"""Paired history-level contrasts and ablations from study 067."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from mech67 import HERE, LAWS, META, METHODS, RAW, REPS, SIZES, signature
from scipy.stats import t

SPLIT = ["repeat", "B", "law"]
FINALS = ["FinalFresh", "FinalAlways"]
CONTRASTS = [("Blend", k) for k in METHODS if k != "Blend"] + [
    ("Linear", "Signal"),
    ("NoTarget", "Linear"),
    ("NoTarget", "Signal"),
    ("NoTarget", "FinalFresh"),
    ("NoTarget", "FinalAlways"),
    ("NoTarget", "Off"),
]


def audit(df):
    meta = json.loads(META.read_text(encoding="utf-8"))
    assert meta["signature"] == signature()
    assert meta["conditions"] == len(df) == 1536
    assert meta["api_checks"] == df.api_checks.sum() == 72
    assert df.api_max_error.max() <= 1.0e-12
    assert df.api_checks.eq(6).equals(df.repeat == REPS.start)
    idx = pd.MultiIndex.from_frame(df[SPLIT])
    expected = pd.MultiIndex.from_tuples(product(REPS, SIZES, LAWS), names=SPLIT)
    assert idx.is_unique and idx.sort_values().equals(expected.sort_values())
    assert df.groupby("repeat").seed.nunique().eq(1).all()
    assert np.isfinite(df.select_dtypes("number")).all().all()
    assert df[METHODS].ge(df.entropy - 1.0e-12, axis=0).all().all()
    np.testing.assert_allclose(
        df.loc[df.law == "noise", "entropy"], np.log(2.0), rtol=0.0, atol=2.0e-15
    )
    for f in ["approved01", "active", "above24", "target", "target01", "changed"]:
        assert df[f].isin([0, 1]).all()
    assert df.nominees.between(0, 24).all()
    assert df.approved.between(0, df.nominees).all()
    assert (df.approved01 <= df.approved).all()
    assert df.replays.between(0, 254 * df.active).all()
    assert (df.changed <= df.replays).all()
    assert (df.above24 <= df.approved).all()
    assert (df.target01 <= df.approved01).all() and (df.target01 <= df.target).all()
    assert (df.target <= df.above24).all()
    assert df.target_weight.between(0.0, 1.0).all()
    assert df.simple_weight.between(0.0, 0.75).all()
    assert df.target_weight.gt(0.0).equals(df.target.eq(1))
    for select, a, b in [
        (df.target == 0, "Blend", "NoTarget"),
        (df.changed == 0, "NoTarget", "FinalFresh"),
        (df.simple_weight == 0, "Linear", "NoTarget"),
        (df.active == 0, "Off", "NoTarget"),
    ]:
        np.testing.assert_allclose(
            df.loc[select, a], df.loc[select, b], rtol=0.0, atol=2.0e-14
        )
    for ref, mid in [
        ("Signal", "NoTarget"),
        ("Signal", "Linear"),
        ("FinalFresh", "NoTarget"),
        ("FinalAlways", "NoTarget"),
    ]:
        np.testing.assert_allclose(
            df.Blend - df[ref],
            df.Blend - df[mid] + df[mid] - df[ref],
            atol=5.0e-15,
            rtol=0.0,
        )


def statistic(q, law, b, left, right):
    primary = law == "three" and b == 0 and left == "Blend" and right in FINALS
    level = 0.975 if primary else 0.95
    d = q[left] - q[right]
    n = len(d)
    assert n == 128
    half = t.ppf(0.5 + 0.5 * level, n - 1) * d.std() / np.sqrt(n)
    loo = (d.sum() - d) / (n - 1)
    return {
        "law": law,
        "B": b,
        "left": left,
        "right": right,
        "n": n,
        "primary": primary,
        "level": level,
        "risk": q[left].mean(),
        "reference": q[right].mean(),
        "delta": d.mean(),
        "lo": d.mean() - half,
        "hi": d.mean() + half,
        "pct": -100.0 * d.mean() / q[right].mean(),
        "median": d.median(),
        "wins": (d < -1.0e-12).sum(),
        "ties": (d.abs() <= 1.0e-12).sum(),
        "loo_high": loo.max(),
    }


def summaries(df):
    rows = []
    activity = []
    for law in [*LAWS, "three"]:
        subset = df[df.law.isin(LAWS[:3] if law == "three" else [law])]
        for b in [0, *SIZES]:
            f = subset[subset.B == b] if b else subset
            q = f.groupby("repeat")[METHODS].mean()
            if law == "three" and b == 0:
                main = q.reset_index()
            rows.extend(statistic(q, law, b, *pair) for pair in CONTRASTS)
            activity.append(
                {
                    "law": law,
                    "B": b,
                    "cases": len(f),
                    "allowed": int((f.approved > 0).sum()),
                    "active": int(f.active.sum()),
                    "replayed": int((f.replays > 0).sum()),
                    "changed": f.changed.sum(),
                    "above24": f.above24.sum(),
                    "target": f.target.sum(),
                    "target01": f.target01.sum(),
                    "target_without_replay": int(
                        ((f.target == 1) & (f.replays == 0)).sum()
                    ),
                    "target_without_path": int(
                        ((f.target == 1) & (f.active == 0)).sum()
                    ),
                    "target_weight": f.target_weight.mean(),
                    "simple_weight": f.simple_weight.mean(),
                }
            )
    return {
        "primary": main,
        "effects": pd.DataFrame(rows),
        "activity": pd.DataFrame(activity),
    }


def main(check):
    df = pd.read_csv(RAW)
    audit(df)
    output = summaries(df)
    for key, table in output.items():
        path = HERE / ("mech_" + key + ".csv")
        if check:
            pd.testing.assert_frame_equal(
                table, pd.read_csv(path), check_dtype=False, rtol=0.0, atol=1.0e-12
            )
        else:
            table.to_csv(path, index=False, float_format="%.17g")
    f = output["effects"]
    assert f.primary.sum() == 2
    print(f[f.primary].round(7).to_string(index=False))
    print(
        f.query("law=='three' and B==0")[["left", "right", "delta", "lo", "hi"]]
        .round(7)
        .to_string(index=False)
    )
    print(
        f.query("B==0 and left=='Blend'")
        .pivot(index="law", columns="right", values="delta")
        .round(6)
        .to_string()
    )
    print(output["activity"].query("B==0").round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
