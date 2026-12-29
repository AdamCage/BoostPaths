"""Pair within each simulation history and quantify both sources of MC error."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import t
from timing65 import HERE, LAWS, MODELS, REPS, ROWS, SIZES

KEYS = ["B", "law", "repeat"]
SWAPS = ["swapped", "swapped01", "sum_lag", "swapped_all_fits"]


def verify(data):
    expected = pd.MultiIndex.from_product(
        [SIZES, LAWS, REPS, MODELS], names=KEYS + ["model"]
    )
    actual = pd.MultiIndex.from_frame(data[KEYS + ["model"]])
    assert expected.sort_values().equals(actual.sort_values())
    assert data.groupby("repeat").seed.nunique().eq(1).all()
    assert data.groupby(KEYS)[SWAPS].nunique().eq(1).all().all()
    assert np.isfinite(data[["loss", "rho", "pair", "wins01", *SWAPS]]).all().all()
    assert data.rho.between(0, 1).all() and data.pair.ge(0).all()
    first = data["repeat"].eq(REPS.start) & data.model.eq("Auto")
    assert data.loc[first, "api_error"].between(0, 1.0e-10).all()
    assert data.loc[~first, "api_error"].isna().all()
    s = data[data.model != "Delay"]
    assert s.groupby(KEYS)[["runs", "permits"]].nunique().eq(1).all().all()
    assert (s.replays <= s.permits).all() and (s.replays01 <= s.replays).all()
    x = data[data.model == "Auto"]
    assert (x.swapped <= x.replays).all() and (x.swapped01 <= x.replays01).all()
    assert (x.swapped <= x.swapped_all_fits).all()
    assert x.sum_lag.between(8 * x.swapped, 24 * x.swapped).all()
    matrix = data.pivot(index=KEYS, columns="model", values="loss").sort_index()
    idle = x.set_index(KEYS).swapped_all_fits.eq(0)
    np.testing.assert_array_equal(matrix.loc[idle, "Auto"], matrix.loc[idle, "Delay"])
    assert np.isfinite(matrix.to_numpy()).all()
    return matrix


def effects(matrix):
    for n, law in product(SIZES, (*LAWS, "interactions")):
        table = matrix.loc[n]
        if law == "interactions":
            table = table.drop("noise", level="law").groupby(level="repeat").mean()
        else:
            table = table.loc[law]
        count = len(table)
        assert count == len(REPS)
        primary = n == 128 and law == "shift"
        level = 0.975 if primary else 0.95
        for other in ("Blocks", "Delay"):
            if other == "Blocks":
                baseline = 0.5 * (table.Blocks0 + table.Blocks1)
                # With m=2 randomizations, E[(X1-X2)^2] / 4 = Var((X1+X2)/2).
                random_se = np.sqrt(
                    ((table.Blocks0 - table.Blocks1) ** 2).mean() / (4 * count)
                )
            else:
                baseline = table.Delay
                random_se = 0.0
            paired = table.Auto - baseline
            est = paired.mean()
            mcse = paired.std(ddof=1) / np.sqrt(count)
            radius = t.ppf(0.5 + level / 2, count - 1) * mcse
            yield {
                "B": n,
                "law": law,
                "other": other,
                "primary": primary,
                "n": count,
                "auto": table.Auto.mean(),
                "control": baseline.mean(),
                "estimate": est,
                "mcse": mcse,
                "placement_se": random_se,
                "level": level,
                "lo": est - radius,
                "hi": est + radius,
                "median": paired.median(),
                "wins": int((paired < 0).sum()),
                "ties": int((paired == 0).sum()),
                "losses": int((paired > 0).sum()),
            }


def ratio(a, b):
    return a / b if b else np.nan


def trace(data):
    for (n, law), group in data.groupby(["B", "law"]):
        a = group[group.model == "Auto"]
        b = group[group.model.str.startswith("Blocks")]
        d = group[group.model == "Delay"]
        yield {
            "B": n,
            "law": law,
            "permits": a.permits.mean(),
            "runs": a.runs.mean(),
            "auto_replays": a.replays.mean(),
            "blocks_replays": b.replays.mean(),
            "auto_replays01": a.replays01.mean(),
            "blocks_replays01": b.replays01.mean(),
            "auto_wins01": a.wins01.mean(),
            "blocks_wins01": b.wins01.mean(),
            "delay_wins01": d.wins01.mean(),
            "auto_pair": a.pair.mean(),
            "blocks_pair": b.pair.mean(),
            "delay_pair": d.pair.mean(),
            "swapped": a.swapped.mean(),
            "swapped01": a.swapped01.mean(),
            "moved_fraction": ratio(a.swapped.sum(), a.replays.sum()),
            "moved_fraction01": ratio(a.swapped01.sum(), a.replays01.sum()),
            "mean_lag": ratio(a.sum_lag.sum(), a.swapped.sum()),
            "untouched_final": int(a.swapped.eq(0).sum()),
            "untouched_all": int(a.swapped_all_fits.eq(0).sum()),
        }


def run(check):
    data = pd.read_csv(ROWS, converters={"loss": float})
    matrix = verify(data)
    for name, rows in [("effects", effects(matrix)), ("trace", trace(data))]:
        frame = pd.DataFrame(rows)
        path = HERE / f"timing_{name}.csv"
        if check:
            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                frame,
                check_dtype=False,
                check_exact=False,
                atol=2.0e-12,
                rtol=1.0e-12,
            )
        else:
            frame.to_csv(path, index=False, float_format="%.17g")
        print(frame.round(7).to_string(index=False))
    print("verified", len(data), "API max error", data.api_error.max())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
