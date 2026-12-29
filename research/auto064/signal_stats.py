"""064. Verify archived paired risks and summarize contrasts by history."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import t
from signal_run import (
    ALTERNATIVES,
    DIM,
    HERE,
    LAWS,
    MODELS,
    REPS,
    REPS_GLOBAL,
    ROUNDS,
    SIZES,
)

KEYS = ["B", "p", "rounds", "law"]


def check_rows(data, models, count):
    keys = [*KEYS, "repeat", "model"]
    all_rows = product(SIZES, DIM, ROUNDS, LAWS, range(count), models)
    expected = pd.MultiIndex.from_tuples(all_rows, names=keys)
    actual = data.set_index(keys).index
    assert actual.is_unique and actual.sort_values().equals(expected.sort_values())
    assert data.groupby([*KEYS, "repeat"]).seed.nunique().eq(1).all()
    assert np.isfinite(data.select_dtypes("number")).all().all()
    assert (data.edges == 3 * (data.p * data.rounds - 1)).all()
    assert (data.replay <= data.permits).all()
    assert (data.permits <= 3 * (data.rounds - 1)).all()
    assert (data.won_again_01 <= data.executions_01).all()
    assert (data.executions_01 <= data.granted_01).all()
    assert (data.granted_01 <= data.wins).all()
    assert (data.granted_first_01 <= data.first_01).all()
    assert (data.first_01 <= 3).all()
    assert data.loc[data.model == "Fresh", "permits"].eq(0).all()
    ref = data[data.model == "Joint"]
    assert (ref.first_01 == ref.granted_first_01).all()
    paired = data.pivot(index=[*KEYS, "repeat"], columns="model", values="raw")
    for model in models[2:]:
        no_replay = data[(data.model == model) & (data.replay == 0)].set_index(
            [*KEYS, "repeat"]
        )
        np.testing.assert_array_equal(
            no_replay.raw, paired.loc[no_replay.index, "Fresh"]
        )
    at = data.pivot(
        index=["B", "p", "law", "repeat", "model"], columns="rounds", values="wins"
    )
    assert (at[32] <= at[128]).all()
    if "Global" in models:
        assert (data.on_axis + data.off_axis == data.replay).all()
        assert data.groupby([*KEYS, "repeat"]).maximum.nunique().eq(1).all()
        weak = data[data.maximum <= 2 * np.log(2 * data.p)].set_index(
            [*KEYS, "repeat", "model"]
        )
        keep = ["raw", "permits", "replay", "wins", "off_axis", "on_axis"]
        np.testing.assert_array_equal(
            weak.xs("Global", level="model")[keep],
            weak.xs("Signal", level="model")[keep],
        )


def contrast(row, key, diff):
    count = len(diff)
    value = diff.mean()
    half = t.ppf(0.975, count - 1) * diff.std(ddof=1) / np.sqrt(count)
    row[key] = value
    row[key + "_low"] = value - half
    row[key + "_high"] = value + half


def summarize(data, models):
    rows = []
    for group, part in data.groupby(KEYS):
        for metric in ("loss", "raw"):
            values = part.pivot(index="repeat", columns="model", values=metric)
            benefit = (values.Fresh - values.Joint).mean()
            for model in models:
                d = part[part.model == model]
                k = group[2]
                row = dict(zip(KEYS, group, strict=True))
                row.update(metric=metric, model=model)
                for label in ("Fresh", "Joint", "Signal"):
                    contrast(row, "d_" + label, values[model] - values[label])
                contrast(row, "half", values[model] - (values.Fresh + values.Joint) / 2)
                row["mean"] = values[model].mean()
                row["slope"] = d.slope.mean()
                row["benefit"] = benefit
                row["saved"] = -row["d_Fresh"] / benefit if benefit > 0 else np.nan
                row["permits"] = d.permits.mean()
                row["replay"] = d.replay.mean()
                row["any"] = (d.permits > 0).sum()
                row["wins_01"] = d.wins.mean()
                row["fraction_01"] = d.wins.mean() / (3 * k)
                if "Global" in models:
                    row["excess"] = (d.maximum > 2 * np.log(2 * d.p)).mean()
                    row["first_axis"] = (d.axis == 0).mean()
                    row["on_axis"] = d.on_axis.mean()
                    row["off_axis"] = d.off_axis.mean()
                for column in (
                    "first_01",
                    "granted_first_01",
                    "granted_01",
                    "executions_01",
                    "won_again_01",
                ):
                    row[column] = d[column].sum()
                rows.append(row)
    return pd.DataFrame(rows)


def run(check, protected):
    models = ALTERNATIVES if protected else MODELS
    prefix = "signal_global" if protected else "signal"
    data = pd.read_csv(HERE / f"{prefix}_rows.csv")
    check_rows(data, models, REPS_GLOBAL if protected else REPS)
    summary = summarize(data, models)
    path = HERE / f"{prefix}_summary.csv"
    if check:
        pd.testing.assert_frame_equal(
            summary,
            pd.read_csv(path),
            check_dtype=False,
            check_exact=False,
            atol=1e-11,
            rtol=1e-9,
        )
    else:
        summary.to_csv(path, index=False, float_format="%.17g")
    target = "Global" if protected else "Signal"
    sub = summary.query("p==128 and rounds==128 and metric=='loss'")
    sub = sub[sub.model == target]
    fields = [
        "B",
        "law",
        "mean",
        "d_Fresh",
        "d_Fresh_high",
        "benefit",
        "saved",
        "half",
        "half_high",
        "permits",
        "replay",
        "first_01",
        "granted_first_01",
    ]
    print(sub[fields].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--global-rule", action="store_true")
    args = parser.parse_args()
    run(args.check, args.global_rule)
