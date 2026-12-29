"""065. Paired inference by synthetic history. No fitting or external data."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from local_run import HERE, LAWS, MODELS, REPS, SIZES, WIDTHS
from scipy.stats import t

KEYS = ["B", "p", "law"]
N = len(REPS)
SCALE = t.ppf(0.975, N - 1) / np.sqrt(N)


def validate(data):
    fields = [*KEYS, "repeat", "model"]
    expected = pd.MultiIndex.from_tuples(
        product(SIZES, WIDTHS, LAWS, REPS, MODELS), names=fields
    )
    actual = data.set_index(fields).index
    assert actual.is_unique and actual.sort_values().equals(expected.sort_values())
    assert np.isfinite(data.select_dtypes("number")).all().all()
    assert data.groupby("repeat").seed.nunique().eq(1).all()
    assert (data.edges == 2 * (128 * data.p - 1)).all()
    assert (data.replay <= data.permits).all() and (data.permits <= 254).all()
    assert (data.first_01 <= 2).all() and (data.granted_first_01 <= data.first_01).all()
    assert (data.won_again_01 <= data.executions_01).all()
    assert (data.executions_01 <= data.granted_01).all()
    assert (data.granted_01 <= data.wins).all()
    assert data.loc[data.model == "Fresh", "permits"].eq(0).all()
    always = data[data.model == "Always"]
    assert (always.first_01 == always.granted_first_01).all()
    match = data.pivot(index=[*KEYS, "repeat"], columns="model", values="raw")
    for model in ("Local", "Static", "Global"):
        no_replay = data[(data.model == model) & (data.replay == 0)].set_index(
            [*KEYS, "repeat"]
        )
        np.testing.assert_array_equal(
            no_replay.raw, match.loc[no_replay.index, "Fresh"]
        )


def interval(row, key, values):
    assert len(values) == N
    diff = values.mean()
    half = SCALE * values.std(ddof=1)
    row[key] = diff
    row[key + "_low"] = diff - half
    row[key + "_high"] = diff + half


def summarize(data):
    results = []
    for group, part in data.groupby(KEYS):
        for metric in ("loss", "raw"):
            values = part.pivot(index="repeat", columns="model", values=metric)
            for name in MODELS:
                z = part[part.model == name]
                row = dict(zip(KEYS, group, strict=True))
                row.update(model=name, metric=metric, n=N)
                interval(row, "risk", values[name])
                for other in ("Global", "Static", "Fresh", "Always"):
                    interval(row, "d_" + other, values[name] - values[other])
                interval(row, "half", values[name] - (values.Fresh + values.Always) / 2)
                benefit = (values.Fresh - values.Always).mean()
                row["benefit"] = benefit
                row["saved"] = -row["d_Fresh"] / benefit if benefit > 0 else np.nan
                row["any"] = (z.permits > 0).sum()
                row["permits"] = z.permits.mean()
                row["replay"] = z.replay.mean()
                row["wins_01"] = z.wins.mean()
                row["rate_01"] = z.wins.mean() / 256
                for field in (
                    "granted_01",
                    "first_01",
                    "granted_first_01",
                    "executions_01",
                    "won_again_01",
                ):
                    row[field] = z[field].sum()
                results.append(row)
    return pd.DataFrame(results)


def run(check):
    data = pd.read_csv(HERE / "local_rows.csv")
    validate(data)
    summary = summarize(data)
    path = HERE / "local_summary.csv"
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            summary,
            check_exact=False,
            check_dtype=False,
            atol=2e-11,
            rtol=1e-10,
        )
    else:
        summary.to_csv(path, index=False, float_format="%.17g")
    key = summary.query("p==128 and metric=='loss' and model=='Local'")
    cols = [
        "B",
        "law",
        "risk",
        "d_Global",
        "d_Global_low",
        "d_Global_high",
        "d_Static",
        "d_Fresh",
        "d_Fresh_high",
        "saved",
        "half_high",
        "first_01",
        "granted_first_01",
    ]
    print(key[cols].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
