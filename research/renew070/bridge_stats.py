"""Verify old experiments and decompose their table-level contrasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "policy069"
KEY = ["panel", "task", "repeat", "B"]
META = [
    "seed",
    "p",
    "train_hash",
    "test_hash",
    "fold_hash",
    "data_hash",
    "positives",
    "test_count",
    "fallback",
]
RIVALS = ["CatWide", "Gate", "Off"]
COLS = KEY + META + ["member_seed", "digest", "step", "model", "loss", "fit_ns"]


def load(directory, n, target):
    curve = pd.read_csv(directory / "transfer_curve.csv.gz", usecols=COLS)
    methods = {"Probe", target, *RIVALS}
    curve = curve.loc[curve.model.isin(methods)]
    assert not curve.duplicated([*KEY, "model", "step"]).any()
    assert curve.groupby(KEY)[META].nunique().eq(1).all().all()
    cap = np.where(curve.p > 64, 3, 1) * 10**9
    cpu = curve[curve.fit_ns <= cap].groupby([*KEY, "model"]).tail(1)

    def pivot(rows):
        frame = rows.pivot(index=KEY, columns="model", values="loss").sort_index()
        assert (
            frame.shape == (98 * 2 * n, len(methods)) and np.isfinite(frame).all().all()
        )
        return frame

    a = pivot(cpu)
    reference = pd.read_csv(directory / "transfer_effects.csv")
    for rival in RIVALS:
        agree = reference.query(
            "panel=='all' and B==0 and rule=='cpu' and scope=='normal' and metric=='loss' and target==@target and other==@rival"
        )
        np.testing.assert_allclose(
            (a[target] - a[rival]).mean(), agree.estimate.item(), rtol=0, atol=1e-12
        )
    short = curve.loc[curve.step <= 3].copy()
    thirds = pivot(short[(short.step == 3) | (short.fallback == 1)])
    return a, thirds, short


def verify(short, new):
    raw = pd.read_csv(HERE / "bridge_cases.csv.gz").set_index(KEY).sort_index()
    assert len(raw) == 588 and raw.index.is_unique and raw.fallback.sum() == 24
    assert raw.groupby("task").size().eq(6).all()
    assert np.isfinite(raw.select_dtypes("number")).all().all()
    ref = short.drop_duplicates(KEY).set_index(KEY).sort_index()
    pd.testing.assert_frame_equal(raw[META], ref[META])
    assert (
        new.groupby("task")
        .data_hash.first()
        .equals(raw.groupby("task").data_hash.first())
    )
    mask = raw.fallback == 0
    assert raw.loc[mask, ["block1", "block2", "block3"]].nunique(axis=1).eq(3).all()
    assert raw.loc[~mask, ["block1", "block2", "block3"]].eq("none").all().all()
    assert (
        raw.loc[~mask, raw.columns.str.startswith(("fixed_", "varied_"))]
        .nunique(axis=1)
        .eq(1)
        .all()
    )
    for i in [1, 2, 3]:
        z = short[short.step == i].set_index(KEY)
        assert z.groupby(KEY).member_seed.nunique().eq(1).all()
        assert z.groupby(KEY).member_seed.first().eq(raw.loc[mask, f"seed{i}"]).all()
    for name in ("Off", "Probe", "Gate", "CatWide"):
        for i in range(1, 4) if name == "Off" else [1]:
            z = (
                short[
                    (short.model == name) & ((short.step == i) | (short.fallback == 1))
                ]
                .set_index(KEY)
                .sort_index()
            )
            k = f"{name}{i}"
            print(
                k,
                "matching digests",
                raw["hash_" + k].eq(z.digest).sum(),
                "max abs delta",
                max(abs(z.loss - raw[k])),
            )
            np.testing.assert_allclose(z.loss, raw[k], rtol=0, atol=1e-11)
    assert raw.Off3.equals(raw.fixed_Off)
    return raw


def summary(d):
    assert d.shape == (98,) and d.index.is_unique and np.isfinite(d).all()
    avg = d.mean()
    deltas = (d.sum() - d) / (len(d) - 1)
    m = len(d) - 1
    rss = ((d - avg) ** 2).sum() - (d - avg) ** 2 * ((m + 1) / m)
    drop_hi = deltas + t.ppf(0.9875, m - 1) * np.sqrt(rss.clip(lower=0) / (m * (m - 1)))
    h95, h975 = t.ppf([0.975, 0.9875], len(d) - 1) * d.sem()
    return {
        "mean": avg,
        "sd": d.std(),
        "lo95": avg - h95,
        "hi95": avg + h95,
        "lo975": avg - h975,
        "hi975": avg + h975,
        "wins": (d < -1e-12).sum(),
        "ties": (d.abs() <= 1e-12).sum(),
        "median": d.median(),
        "loo_min": deltas.min(),
        "loo_max": deltas.max(),
        "loo_hi975_max": drop_hi.max(),
        "loo_hi975_task": drop_hi.idxmax(),
        "best": d.idxmin(),
        "minimum": d.min(),
        "worst": d.idxmax(),
        "maximum": d.max(),
    }


def run(check):
    a, f, old = load(OLD, 3, "Probe")
    b, n, new = load(HERE, 4, "Pursuit")
    raw = verify(old, new)
    f["Pursuit"] = raw.fixed_Pursuit
    f["Off"] = raw.fixed_Off
    v = raw.filter(regex="^varied_").rename(columns=lambda x: x[7:])
    n3 = n.loc[n.index.get_level_values("repeat") < 3]
    stages = [
        ("69_cpu", "Probe", a),
        ("69_fixed", "Probe", f),
        ("69_method", "Pursuit", f),
        ("69_varied", "Pursuit", v),
        ("70_first3", "Pursuit", n3),
        ("70_all4", "Pursuit", n),
        ("70_cpu", "Pursuit", b),
        ("69_blocks", "Probe", v),
        ("70_probe", "Probe", n),
    ]
    pairs = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (0, 6),
        (1, 7),
        (7, 3),
        (1, 3),
        (3, 5),
        (8, 5),
    ]
    rows = []
    moves = []
    details = []
    for size in (0, 64, 128):

        def unit(df, size=size):
            return (df if not size else df.xs(size, level="B")).groupby("task").mean()

        frames = [unit(df) for _, _, df in stages]
        for rival in RIVALS:
            ds = {}
            for i, (name, model, _) in enumerate(stages):
                p = frames[i][model]
                q = frames[i][rival]
                d = p - q
                ds[name] = d
                rows.append(
                    dict(
                        B=size,
                        other=rival,
                        stage=name,
                        method=model,
                        left=p.mean(),
                        right=q.mean(),
                        **summary(d),
                    )
                )
            table = pd.DataFrame(ds)
            table["B"] = size
            table["other"] = rival
            details.append(table.reset_index())
            for i, j in pairs:
                before, l, _ = stages[i]
                after, r, _ = stages[j]
                d = ds[after] - ds[before]
                width_change = t.ppf(0.9875, len(d) - 1) * (
                    ds[after].sem() - ds[before].sem()
                )
                dl = frames[j][r] - frames[i][l]
                dr = frames[j][rival] - frames[i][rival]
                np.testing.assert_allclose(d, dl - dr, atol=1e-13)
                moves.append(
                    dict(
                        B=size,
                        other=rival,
                        before=before,
                        after=after,
                        left_change=dl.mean(),
                        right_change=dr.mean(),
                        half_width_change=width_change,
                        hi975_change=d.mean() + width_change,
                        **summary(d),
                    )
                )
    for name, df in (
        ("summary", pd.DataFrame(rows)),
        ("changes", pd.DataFrame(moves)),
        ("tasks", pd.concat(details, ignore_index=True)),
    ):
        file = HERE / f"bridge_{name}.csv"
        if check:
            pd.testing.assert_frame_equal(
                pd.read_csv(file), df, check_dtype=False, atol=1e-12, rtol=1e-12
            )
        else:
            df.to_csv(file, index=False, float_format="%.16g")
        print(name, len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
