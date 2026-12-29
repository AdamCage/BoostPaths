"""066. One uncertainty unit per independently generated history, never per row."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from mech_run import HERE, INTERACTIONS, LAWS, POLICIES, REPS, ROWS, SIZES
from scipy.stats import binomtest, t

SPLIT = ["repeat", "B", "law"]
N = len(REPS)


def validate(df):
    actual = df.set_index([*SPLIT, "model"]).index
    expected = pd.MultiIndex.from_tuples(
        product(REPS, SIZES, LAWS, POLICIES), names=[*SPLIT, "model"]
    )
    assert actual.is_unique and actual.sort_values().equals(expected.sort_values())
    assert df.groupby("repeat").seed.nunique().eq(1).all()
    assert df.groupby(SPLIT).entropy.nunique().eq(1).all()
    must = (df.repeat == REPS.start) & df.law.isin(["shift", "xor", "noise"])
    assert must.sum() == 48 and must.equals(df.api_max_error.notna())
    assert df.loc[must, "api_max_error"].eq(0).all()
    assert (
        np.isfinite(df.select_dtypes("number").drop(columns="api_max_error"))
        .all()
        .all()
    )
    assert (df.loss >= df.entropy - 1e-12).all()
    np.testing.assert_allclose(
        df.loc[df.law == "noise", "entropy"], np.log(2), atol=2e-15, rtol=0.0
    )
    assert df[["gate", "kernel", "main", "interaction"]].ge(0).all().all()
    assert df.rho.between(0, 1).all()
    for lower, upper in [
        ("approved", "nominated"),
        ("approved01", "nominated01"),
        ("approved01", "approved"),
        ("nominated01", "nominated"),
        ("replays", "permits"),
        ("replays01", "replays"),
        ("wins_after01", "replays01"),
        ("replays01", "wins01"),
    ]:
        assert df[lower].between(0, df[upper]).all()
    assert df.nominated.le(24).all()
    assert df.loc[df.model != "Signal", "nominated"].eq(0).all()
    assert df.permits.le(df.active * 254).all()
    assert df.wins01.le(df.active * 256).all()
    assert df.loc[df.model.isin(["FinalFresh", "Fresh", "Off"]), "replays"].eq(0).all()
    assert df.loc[df.model == "Off", "active"].eq(0).all()
    assert df.loc[df.model == "Decision", "active"].eq(1).all()
    final = df[df.model == "Signal"]
    assert final.loc[final.approved == 0, "permits"].eq(0).all()
    assert final.loc[final.approved01 == 0, "replays01"].eq(0).all()
    assert final.loc[final.replays == 0, "different"].eq(0).all()
    matched = df[df.model.isin(["Signal", "FinalFresh", "FinalAlways", "Local"])]
    fields = [
        "active",
        "rho",
        "alpha",
        "gate",
        "kernel",
        "main",
        "interaction",
        "intercept",
    ]
    assert matched.groupby(SPLIT)[fields].nunique().eq(1).all().all()
    wide = df.pivot(index=SPLIT, columns="model", values="loss")
    for model, z in df.groupby("model"):
        equal = z[z.different == 0].set_index(SPLIT)
        np.testing.assert_array_equal(equal.loss, wide.loc[equal.index, "FinalFresh"])
        inactive = z[z.active == 0].set_index(SPLIT)
        np.testing.assert_array_equal(inactive.loss, wide.loc[inactive.index, "Off"])
    return wide


def branches(wide):
    # First average the three prespecified laws within history and B.
    for law in (*LAWS, "three"):
        keep = INTERACTIONS if law == "three" else [law]
        part = wide.loc[wide.index.get_level_values("law").isin(keep)]
        within = part.groupby(level=["repeat", "B"]).mean()
        assert len(within) == 2 * N
        for size in (0, *SIZES):
            q = (
                within.xs(size, level="B")
                if size
                else within.groupby(level="repeat").mean()
            )
            assert len(q) == N and set(q.index) == set(REPS)
            yield law, size, q


def summarize(wide):
    results = []
    primary_values = None
    for law, n, z in branches(wide):
        combined = law == "three" and not n
        if combined:
            primary_values = z.rename_axis(columns=None).reset_index()
        for other in POLICIES:
            if other == "Signal":
                continue
            primary = combined and other in ("FinalFresh", "FinalAlways")
            level = 0.975 if primary else 0.95
            multiplier = t.ppf((1 + level) / 2, N - 1)
            d = z.Signal - z[other]
            half = multiplier * d.sem()
            loo = (d.sum() - d) / (N - 1)
            gap = z.Signal - 0.98 * z[other]
            results.append(
                {
                    "law": law,
                    "B": n,
                    "other": other,
                    "primary": primary,
                    "level": level,
                    "histories": len(d),
                    "signal": z.Signal.mean(),
                    "ref": z[other].mean(),
                    "delta": d.mean(),
                    "low": d.mean() - half,
                    "high": d.mean() + half,
                    "median": d.median(),
                    "wins": int((d < -1e-12).sum()),
                    "ties": int((d.abs() <= 1e-12).sum()),
                    "harm_01": int((d > 0.01).sum()),
                    "harm_fraction": (d > 0.01).mean(),
                    "loo_min": loo.min(),
                    "loo_max": loo.max(),
                    "pct": 100 * (1 - z.Signal.mean() / z[other].mean()),
                    "gap_2pct_high": gap.mean() + multiplier * gap.sem(),
                }
            )
    table = pd.DataFrame(results)
    assert table.primary.sum() == 2
    return table, primary_values


def diagnostics(df):
    rows = []
    for group, z in df.groupby(["law", "B", "model"]):
        assert len(z) == N
        row = dict(zip(["law", "B", "model"], group, strict=True))
        row.update(
            n=N,
            loss=z.loss.mean(),
            entropy=z.entropy.mean(),
            excess=(z.loss - z.entropy).mean(),
        )
        for field in (
            "active",
            "different",
            "nominated",
            "nominated01",
            "approved",
            "approved01",
            "permits",
            "replays",
            "replays01",
            "wins01",
            "wins_after01",
            "main",
            "interaction",
        ):
            row["any_" + field] = int(z[field].gt(0).sum())
            row["mean_" + field] = z[field].mean()
        row["any_other_approved"] = int((z.approved > z.approved01).sum())
        row["any_other_replay"] = int((z.replays > z.replays01).sum())
        row["approved_active"] = int(((z.active == 1) & (z.approved > 0)).sum())
        row["approved01_active"] = int(((z.active == 1) & (z.approved01 > 0)).sum())
        for field in ("approved", "replays", "replays01"):
            count = row["any_" + field]
            wilson = binomtest(count, N).proportion_ci(method="wilson")
            row["rate_" + field] = count / N
            row["rate_" + field + "_low"] = wilson.low
            row["rate_" + field + "_high"] = wilson.high
        rows.append(row)
    return pd.DataFrame(rows)


def decomposition(df, wide):
    """Descriptive accounting, never a conditional treatment comparison."""
    how = df[df.model == "Signal"].set_index(SPLIT)
    labels = ["inactive", "active_no_replay", "other_only", "target"]
    how["status"] = np.select(
        [how.active == 0, how.replays == 0, how.replays01 == 0],
        labels[:3],
        default=labels[3],
    )
    z = wide.join(how.status)
    z = z[z.index.get_level_values("law").isin(INTERACTIONS)]
    rows = []
    for n in (0, *SIZES):
        x = z.xs(n, level="B") if n else z
        assert len(x) == N * 3 * (1 if n else 2)
        for model in ["FinalFresh", "FinalAlways"]:
            d = x.Signal - x[model]
            for name in labels:
                v = d[x.status == name]
                rows.append(
                    {
                        "B": n,
                        "other": model,
                        "group": name,
                        "cases": len(v),
                        "all_cases": len(x),
                        "average": v.mean(),
                        "mean_absolute": v.abs().mean(),
                        "wins": int((v < -1e-12).sum()),
                        "ties": int((v.abs() <= 1e-12).sum()),
                        "harm_01": int((v > 0.01).sum()),
                        "part": v.sum() / len(x),
                    }
                )
            assert sum(r["cases"] for r in rows[-4:]) == len(x)
            np.testing.assert_allclose(
                sum(r["part"] for r in rows[-4:]), d.mean(), atol=1e-14
            )
    return pd.DataFrame(rows)


def run(check):
    data = pd.read_csv(ROWS)
    wide = validate(data)
    effects, primary = summarize(wide)
    trace = diagnostics(data)
    parts = decomposition(data, wide)
    for name, table in [
        ("effects", effects),
        ("primary", primary),
        ("trace", trace),
        ("parts", parts),
    ]:
        path = HERE / ("mech_" + name + ".csv")
        if check:
            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                table,
                check_dtype=False,
                check_exact=False,
                atol=2e-11,
                rtol=1e-10,
            )
        else:
            table.to_csv(path, index=False, float_format="%.17g")
    fields = [
        "B",
        "other",
        "level",
        "signal",
        "delta",
        "low",
        "high",
        "wins",
        "ties",
        "harm_01",
        "loo_max",
        "pct",
        "gap_2pct_high",
    ]
    print(effects.loc[effects.law == "three", fields].round(6).to_string(index=False))
    cols = [
        "B",
        "law",
        "any_active",
        "any_approved",
        "any_approved01",
        "any_replays",
        "any_replays01",
        "any_different",
    ]
    print(trace.loc[trace.model == "Signal", cols].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
