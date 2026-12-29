"""Rebuild or verify the 062 development summaries from published per-split results."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "maxbias"
BUDGET = HERE.parent / "budget"
KEY = [
    "task",
    "repeat",
    "B",
    "seed",
    "train_hash",
    "test_hash",
    "fold_hash",
    "fallback",
]
MODELS = [
    "Gate",
    "Early",
    "FB",
    "Gate3",
    "FB3",
    "F",
    "LRcv",
    "ET",
    "LGB",
    "Cat",
    "CatAuto",
    "CatCV",
    "CatCVx3",
]
METRICS = ["loss", "raw_loss", "brier", "raw_brier", "auc", "raw_auc"]
BINARY = ["chess", "mushroom", "tictactoe", "votes"]
PAIRS = [("Gate", other) for other in MODELS[1:]]
PAIRS.extend([("Gate3", "FB3"), ("CatCVx3", "CatCV")])
KEEP = {"Gate-Early", "Gate-FB", "Gate-CatCVx3"}


def read(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def check_signature(block, names):
    """Reconstruct the archived specification without requiring the training libraries."""
    spec = json.loads((OLD / "development_inputs.json").read_text(encoding="utf-8"))
    inputs = spec["sha256_lf"]
    for path in [HERE / "dev_plan.md", HERE / "dev_controls.py", *names]:
        inputs[path.relative_to(HERE.parents[1]).as_posix()] = None
    for name in inputs:
        payload = (HERE.parents[1] / name).read_bytes().replace(b"\r\n", b"\n")
        inputs[name] = sha256(payload).hexdigest()
    expected = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    assert block.signature.eq(expected).all(), (
        "Frozen inputs or package metadata changed"
    )


def aligned(a, b, pairs, extras=()):
    index = KEY + list(extras)
    a = a.set_index(index).sort_index()
    b = b.set_index(index).sort_index()
    assert len(a) == 168 and a.index.is_unique and b.index.is_unique
    pd.testing.assert_index_equal(a.index, b.index)
    for ca, cb in pairs:
        np.testing.assert_allclose(a[ca], b[cb], rtol=0.0, atol=1e-10)


def validate():
    measured = read(HERE / "dev_models.csv")
    cat = read(HERE / "dev_cat.csv")
    check_signature(measured, [HERE / "dev_models.py", HERE / "prefix.py"])
    check_signature(cat, [])
    d = pd.concat([measured, cat], ignore_index=True)
    old = read(OLD / "development.csv")
    archive = old[old.model == "FB"]
    assert len(d) == 168 * len(MODELS)
    assert set(d.model) == set(MODELS) and set(d.B) == {128}
    assert d.task.nunique() == 42 and set(d["repeat"]) == set(range(4))
    assert not d.duplicated(["task", "repeat", "model"]).any()
    assert np.isfinite(d[METRICS + ["seconds", "slope", "intercept"]]).all().all()
    assert (d.seconds >= 0).all() and (d.slope >= 0).all()
    assert d[["auc", "raw_auc", "brier", "raw_brier"]].ge(0.0).all().all()
    assert d[["auc", "raw_auc", "brier", "raw_brier"]].le(1.0).all().all()
    assert d[["loss", "raw_loss"]].ge(0.0).all().all()
    for c in ("raw_hash", "cal_hash"):
        assert d[c].str.fullmatch("[0-9a-f]{64}").all()
    assert d.fallback.sum() == len(MODELS)
    f = d[d.fallback == 1]
    np.testing.assert_allclose(f.loss, f.loss.iloc[0], atol=1e-12, rtol=0.0)
    for m in MODELS:
        aligned(d[d.model == m], archive, [], ("positives", "test_count", "p"))
    for m in ("Gate", "FB", "FB3"):
        aligned(
            d[d.model == m],
            old[old.model == m],
            [(c, c) for c in METRICS + ["slope", "intercept"]],
        )
    budget = read(BUDGET / "budget_runs.csv")
    aligned(
        d[d.model == "F"],
        budget[budget.model == "F"],
        [("loss", "logloss"), ("raw_loss", "raw"), ("auc", "auc"), ("brier", "brier")],
    )
    fixed_cat = read(BUDGET / "cat.csv")
    aligned(
        d[d.model == "Cat"],
        fixed_cat,
        list(
            zip(
                METRICS,
                [
                    "std_cal",
                    "std_full",
                    "bs_std_cal",
                    "bs_std_full",
                    "auc_std_cal",
                    "auc_std_full",
                ],
                strict=True,
            )
        ),
    )
    sel = read(BUDGET / "extra.csv")
    cv = d[d.model == "CatCV"].copy()
    # In 060 the fallback has placeholder index 0. Here -1 means no selection.
    cv.loc[cv.fallback == 1, "choice"] = 0
    comparisons = [
        ("loss", "selected"),
        ("raw_loss", "raw"),
        ("auc", "auc_selected"),
        ("brier", "bs_selected"),
        ("choice", "chosen"),
    ]
    comparisons += [(f"oof{i}", f"oof{i}") for i in range(4)]
    aligned(cv, sel, comparisons)
    aligned(d[d.model == "CatAuto"], sel, [("loss", "loss1")])
    aligned(
        d[d.model == "CatCVx3"],
        d[d.model == "CatCV"],
        [(k, k) for k in ["choice", "oof0", "oof1", "oof2", "oof3"]],
    )
    for model, choice in (("Cat", 0), ("CatAuto", 1)):
        same = d[(d.model == "CatCV") & (d.choice == choice)]
        fixed = d[d.model == model]
        for field in ("raw_hash", "cal_hash", "oof_hash"):
            assert len(same.merge(fixed, on=KEY + [field], validate="1:1")) == len(same)
    timed = cat[cat.fallback == 0]
    np.testing.assert_allclose(
        timed.seconds,
        timed.inner_seconds + timed.final_seconds + timed.cal_seconds,
        rtol=1e-12,
        atol=1e-12,
    )
    for m in ("CatCV", "CatCVx3", "LGB", "LRcv"):
        fit = d[(d.model == m) & (d.fallback == 0)]
        scores = fit[[f"oof{i}" for i in range(4)]].to_numpy()
        assert np.isfinite(scores).all()
        np.testing.assert_array_equal(np.argmin(scores, axis=1), fit.choice)
    fitted = d[d.trees.notna()]
    assert len(fitted) == 167 * 6 and fitted.trees.eq(1536).all()
    hist = fitted[[f"depth{i}" for i in range(8)]].to_numpy()
    np.testing.assert_array_equal(hist.sum(axis=1), fitted.trees)
    np.testing.assert_allclose(
        hist @ np.arange(8) / 1536, fitted.depth, rtol=0.0, atol=1e-13
    )
    gate = fitted[fitted.model == "Gate"]
    assert set(gate.loc[gate.profile == 7, "task"]) == set(BINARY)
    for name in ("Gate", "FB"):
        pivot = d[d.model.isin([name, name + "3"]) & ~d.task.isin(BINARY)]
        for field in ("raw_hash", "cal_hash"):
            assert pivot.groupby(["task", "repeat"])[field].nunique().eq(1).all()
    e = fitted[fitted.model == "Early"]
    assert e.recovered.eq(0).all()
    assert (e.full_scan_trials >= e.attempts).all()
    assert (e.full_scan_inner >= e.inner_attempts).all()
    print("Validated 168 paired splits, 13 methods and archived results from 060/061.")
    return d


def describe(z, metric, term, subset):
    n = len(z)
    delta = z.mean()
    se = z.std(ddof=1) / np.sqrt(n)
    nominal = se * t.ppf(0.975, n - 1)
    corrected = se * t.ppf(1.0 - 0.05 / 6, n - 1)
    adverse = -z if metric.endswith("auc") else z
    loo = (z.sum() - z) / (n - 1)
    return {
        "subset": subset,
        "metric": metric,
        "term": term,
        "n": n,
        "focus": subset == "all" and metric == "loss" and term in KEEP,
        "delta": delta,
        "low95": delta - nominal,
        "high95": delta + nominal,
        "low9833": delta - corrected,
        "high9833": delta + corrected,
        "median": z.median(),
        "wins": (adverse < -1e-12).sum(),
        "ties": (adverse.abs() <= 1e-12).sum(),
        "harm": (adverse > 0.01).sum(),
        "adverse_q90": adverse.quantile(0.9),
        "adverse_max": adverse.max(),
        "worst_task": adverse.idxmax(),
        "loo_min": loo.min(),
        "loo_max": loo.max(),
    }


def summaries(d):
    tasks = d.groupby(["task", "model"], as_index=False)[METRICS].mean()
    assert len(tasks) == 42 * 13
    means = tasks.groupby("model")[METRICS].mean().reindex(MODELS).reset_index()
    pairs = []
    for metric in METRICS:
        table = tasks.pivot(index="task", columns="model", values=metric)
        for a, b in PAIRS:
            z = table[a] - table[b]
            for name, vec in (
                ("all", z),
                ("without_binary", z.drop(BINARY)),
                ("binary", z.loc[BINARY]),
            ):
                pairs.append(describe(vec, metric, a + "-" + b, name))
    # Post hoc decomposition: contrasts of within-model changes, still paired by task.
    raw = tasks.pivot(index="task", columns="model", values="raw_loss")
    cal = tasks.pivot(index="task", columns="model", values="loss")
    calibration = []
    for a, b in PAIRS:
        before = raw[a] - raw[b]
        after = cal[a] - cal[b]
        change = after - before
        summary = describe(change, "change_after_calibration", a + "-" + b, "all")
        calibration.append(
            {
                "term": summary["term"],
                "first_change": (cal[a] - raw[a]).mean(),
                "second_change": (cal[b] - raw[b]).mean(),
                "raw": before.mean(),
                "calibrated": after.mean(),
                "delta": summary["delta"],
                "low95": summary["low95"],
                "high95": summary["high95"],
                "reversals": int((before * after < 0.0).sum()),
            }
        )
    perf, depth = [], []
    for method in MODELS:
        g = d[(d.model == method) & (d.fallback == 0)]
        assert len(g) == 167
        x = g.seconds
        perf.append(
            {
                "model": method,
                "n": len(x),
                "median": x.median(),
                "q90": x.quantile(0.9),
                "q95": x.quantile(0.95),
                "mean": x.mean(),
                "total": x.sum(),
                "median_inner": g.inner_seconds.dropna().median(),
                "median_final": g.final_seconds.dropna().median(),
                "median_calibration": g.cal_seconds.dropna().median(),
            }
        )
        if not g.trees.notna().any():
            continue
        for label, h in (
            ("all", g),
            ("binary", g[g.task.isin(BINARY)]),
            ("without_binary", g[~g.task.isin(BINARY)]),
        ):
            count = h.trees.sum()
            recovered = h.recovered.sum(min_count=1)
            depth.append(
                dict(
                    model=method,
                    subset=label,
                    fits=len(h),
                    trees=count,
                    recovered=recovered,
                    recovery_rate=recovered / count,
                    first_depth=h.first_depth.mean(),
                    depth=h.depth.mean(),
                    scored=h.scored.mean(),
                    occupied=h.occupied.sum() / count,
                    attempts=(h.attempts + h.inner_attempts).sum(),
                    full_scan=(h.full_scan_trials + h.full_scan_inner).sum(min_count=1),
                    **{f"depth{i}": h[f"depth{i}"].sum() for i in range(8)},
                )
            )
    return {
        "dev_tasks": tasks,
        "dev_summary": means,
        "dev_pairs": pd.DataFrame(pairs),
        "dev_calibration": pd.DataFrame(calibration),
        "dev_time": pd.DataFrame(perf),
        "dev_depth": pd.DataFrame(depth),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = summaries(validate())
    for name, table in results.items():
        path = HERE / (name + ".csv")
        if args.check:
            pd.testing.assert_frame_equal(
                table,
                read(path),
                check_dtype=False,
                check_exact=False,
                rtol=1e-10,
                atol=1e-12,
            )
        else:
            table.to_csv(path, index=False, lineterminator="\n")
    print(results["dev_summary"].to_string(index=False))
    print(results["dev_pairs"].query("focus").to_string(index=False))
