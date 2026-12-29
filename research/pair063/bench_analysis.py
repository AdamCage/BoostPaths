"""063. Audit split alignment, construct benchmark tables and paired summaries."""

import argparse

import numpy as np
import pandas as pd
from bench_fit import HERE, KEY, META, METHODS, RAW, SCORES, study, version_key
from scipy.stats import t

OLD = HERE.parent / "maxbias"
GATE = HERE.parent / "gate062"
N_PANEL = {"dev": (42, 4), "new": (12, 6)}
BASE = ["Gate", "FB", "CatCV", "LGB"]
DEV = ["Early", "Rand", "CatCVx3"]


def archive(path, methods):
    data = study.read(path)
    d = data[(data.B == 128) & (data.model.isin(methods))].copy()
    assert set(d.model) == set(methods)
    d["origin"] = path.relative_to(HERE.parent).as_posix()
    if "seconds" not in d:
        d["seconds"] = np.nan
    return d[[*META, "model", *SCORES, "seconds", "origin"]]


def aligned():
    fits = study.read(RAW)
    assert len(fits) == 720 and set(fits.signature) == {version_key()}
    assert set(fits.model) == set(METHODS)
    assert not fits.duplicated(KEY).any()
    assert (fits.slope >= 0).all()
    assert (
        (
            fits[["seconds", "inner_seconds", "calibration_seconds", "final_seconds"]]
            >= 0
        )
        .all()
        .all()
    )
    np.testing.assert_allclose(
        fits.seconds,
        fits.inner_seconds + fits.calibration_seconds + fits.final_seconds,
        rtol=1.0e-10,
        atol=1.0e-11,
    )
    assert fits.raw_hash.str.fullmatch("[0-9a-f]{64}").all()
    assert fits.cal_hash.str.fullmatch("[0-9a-f]{64}").all()
    oof = fits[[f"oof{i}" for i in range(6)]]
    valid = fits.fallback.eq(0)
    assert fits.loc[valid, "oof_hash"].str.fullmatch("[0-9a-f]{64}").all()
    assert (
        (fits.fallback == 1) == ((fits.positives < 3) | (fits.positives > 125))
    ).all()
    assert not oof[valid].isna().any().any() and oof[~valid].isna().all().all()
    assert (fits.choice[~valid] == -1).all()
    np.testing.assert_array_equal(
        oof[valid].to_numpy().argmin(axis=1), fits.choice[valid]
    )
    data = pd.concat(
        [
            archive(RAW, list(METHODS)),
            archive(GATE / "dev_models.csv", ["Gate", "FB", "LGB", "Early"]),
            archive(GATE / "dev_cat.csv", ["CatCV", "CatCVx3"]),
            archive(GATE / "random_dev.csv", ["Rand"]),
            archive(OLD / "new.csv", ["Gate", "FB"]),
            archive(OLD / "competitors.csv", ["CatCV", "LGB"]),
        ],
        ignore_index=True,
    )
    assert len(data) == 2184 and not data.duplicated(KEY).any()
    assert data[META].drop_duplicates().shape[0] == 240
    assert np.isfinite(data[SCORES]).all().all()
    assert (data[["raw_loss", "loss"]] >= 0).all().all()
    for col in ("raw_auc", "auc", "brier", "raw_brier"):
        assert data[col].between(0.0, 1.0).all()
    missing = (data.panel == "new") & data.model.isin(["CatCV", "LGB"])
    assert data.seconds.isna().eq(missing).all()
    assert (data.loc[~missing, "seconds"] >= 0.0).all()
    for panel, (n, r) in N_PANEL.items():
        d = data[data.panel == panel]
        methods = set(BASE + list(METHODS) + (DEV if panel == "dev" else []))
        assert set(d.model) == methods
        assert d.task.nunique() == n and set(d.repeat) == set(range(r))
        assert (d.groupby(study.KEY).size() == len(methods)).all()
        assert (d.groupby(["task", "model"]).size() == r).all()
        for _, g in d[d.fallback == 1].groupby(study.KEY):
            np.testing.assert_allclose(
                g[SCORES].max(), g[SCORES].min(), atol=1.0e-12, rtol=0.0
            )
    return data.sort_values(KEY, ignore_index=True), fits


def count_and_time(fits):
    rows = []
    for (panel, name), g in fits.groupby(["panel", "model"]):
        d = g[g.fallback == 0]
        rows.append(
            dict(
                panel=panel,
                model=name,
                n_fits=len(d),
                fallback=len(g) - len(d),
                **{f"config{i}": int((d.choice == i).sum()) for i in range(6)},
                median_seconds=d.seconds.median(),
                p95_seconds=d.seconds.quantile(0.95),
                selection_seconds=d.inner_seconds.median(),
                calibration_seconds=d.calibration_seconds.median(),
                final_seconds=d.final_seconds.median(),
                median_slope=d.slope.median(),
                zero_slope=(d.slope == 0).sum(),
            )
        )
    return pd.DataFrame(rows)


def describe(diff):
    n = len(diff)
    mean = diff.mean()
    d = t.ppf(0.975, n - 1) * diff.sem()
    return {
        "n": n,
        "delta": mean,
        "low95": mean - d,
        "high95": mean + d,
        "median": diff.median(),
        "wins": (diff < -1e-12).sum(),
        "ties": (diff.abs() <= 1.0e-12).sum(),
        "harm": (diff > 0.01).sum(),
        "worst_task": diff.idxmax(),
        "worst": diff.max(),
        "loo_min": ((diff.sum() - diff) / (n - 1)).min(),
        "loo_max": ((diff.sum() - diff) / (n - 1)).max(),
    }


def summaries():
    data, fits = aligned()
    tasks = data.groupby(["panel", "task", "model"], as_index=False)[SCORES].mean()
    means = tasks.groupby(["panel", "model"], as_index=False)[SCORES].mean()
    pairs = []
    for panel, block in tasks.groupby("panel"):
        for metric in ("loss", "raw_loss", "brier", "raw_brier"):
            table = block.pivot(index="task", columns="model", values=metric)
            for a, b in [*((model, "Gate") for model in METHODS), ("LGBCV", "LGB")]:
                pairs.append(
                    dict(
                        panel=panel,
                        metric=metric,
                        term=a + "-" + b,
                        **describe(table[a] - table[b]),
                    )
                )
    pfn = study.read(OLD / "pfn.csv").query("B==128").copy()
    g = data[(data.model == "Gate") & (data.panel == "new")]
    target = pfn.merge(g[META + ["loss"]], on=META, validate="one_to_one")
    assert len(target) == 72 and set(target.model) == {"TabPFN"}
    print(
        "New, archival TabPFN without recalibration:",
        target.raw_loss.mean(),
        "Gate:",
        target.loss.mean(),
        "Gate wins:",
        (
            target.groupby("task").loss.mean() < target.groupby("task").raw_loss.mean()
        ).sum(),
    )
    return {
        "bench": data,
        "bench_tasks": tasks,
        "bench_summary": means,
        "bench_pairs": pd.DataFrame(pairs),
        "bench_time": count_and_time(fits),
    }


def main(check):
    for name, table in summaries().items():
        path = HERE / (name + ".csv")
        if check:
            pd.testing.assert_frame_equal(
                study.read(path),
                table,
                check_dtype=False,
                check_exact=False,
                atol=1.0e-11,
                rtol=1.0e-10,
            )
        else:
            table.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        print(name, len(table))
        if name in {"bench_summary", "bench_time"}:
            print(table.to_string(index=False))
        if name == "bench_pairs":
            print(table[table.metric == "loss"].to_string(index=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
