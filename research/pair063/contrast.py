"""Paired external contrasts for 063. Run from repository root with Python -B."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "maxbias"
KEY = ["panel", "task", "repeat", "B"]
META = KEY + [
    "p",
    "seed",
    "train_hash",
    "test_hash",
    "fold_hash",
    "positives",
    "test_count",
    "fallback",
]
METRICS = ["loss", "brier", "auc"]
RAW = ["raw_" + c for c in METRICS]
GROUP = ["series", "panel", "B", "method", "rival", "rival_output"]
DEPENDENT = {"balance", "concrete", "student", "optdigits"}
LJ = {"ljubljana"}
SUBSETS = {
    "all": set(),
    "omit_lj": LJ,
    "omit_four": DEPENDENT,
    "omit_five": DEPENDENT | LJ,
}


def read(path):
    x = pd.read_csv(path, keep_default_na=False, na_values=[""])
    assert not x.duplicated(KEY + ["model"]).any(), path
    assert not x[META].isna().any().any(), path
    return x


def match(a, b):
    # Reject dropped rows, duplicates, key substitutions and metadata disagreement.
    assert not a.duplicated(KEY).any() and not b.duplicated(KEY).any()
    x = a.rename(columns={c: c + "_a" for c in RAW + METRICS}).merge(
        b.rename(columns={c: c + "_b" for c in RAW + METRICS}),
        on=META,
        how="outer",
        validate="1:1",
        indicator=True,
    )
    assert x._merge.eq("both").all() and len(x) == len(a) == len(b)
    return x


def subset(x, name):
    return x[x.model == name][META + RAW + ([] if name == "TabPFN" else METRICS)]


def inputs():
    xtra = read(HERE / "extra.csv")
    cat = read(HERE / "extra_cat.csv")
    old = read(HERE / "real.csv")
    small = read(HERE / "small.csv")
    a = pd.concat([small, old[old.panel == "new"]], ignore_index=True)
    b = xtra[xtra.repeat < 2]
    base = subset(read(OLD / "new.csv"), "Gate")
    anchor = match(subset(a, "Gate"), base)
    for c in RAW + METRICS:
        np.testing.assert_allclose(
            anchor[c + "_a"], anchor[c + "_b"], atol=1e-12, rtol=0
        )
    assert set(a.panel) == {"new"} and set(a.B) == {64, 128}
    assert set(b.panel) == {"dev", "new"} and set(b.B) == {128}
    for panel, size in (("dev", 42), ("new", 12)):
        for data, n, k in [(b, 128, 2)] + (
            [(a, 64, 6), (a, 128, 6)] if panel == "new" else []
        ):
            z = subset(data, "PairGate")
            z = z[(z.panel == panel) & (z.B == n)]
            assert set(z.task) == set(old.loc[old.panel == panel, "task"])
            assert (
                z.task.nunique() == size
                and set(z.repeat) == set(range(k))
                and len(z) == size * k
            )
    pair = subset(a, "PairGate")
    shared = ["panel", "task", "p", "repeat", "test_hash", "test_count", "seed"]
    assert (
        len(pair[pair.B == 64].merge(pair[pair.B == 128], on=shared, validate="1:1"))
        == 72
    )
    assert not set(pair.train_hash) & set(b.train_hash)
    cmp = read(OLD / "competitors.csv")
    pfn = read(OLD / "pfn.csv")
    assert set(cmp.model) == {"Cat", "CatCV", "LGB", "ET"}
    assert set(pfn.model) == {"TabPFN"} and set(cat.model) == {"CatCVx3"}
    return {
        "original": (
            a,
            {
                **{m: subset(cmp, m) for m in sorted(set(cmp.model))},
                "TabPFN": subset(pfn, "TabPFN"),
            },
        ),
        "additional": (b, {"CatCVx3": subset(cat, "CatCVx3")}),
    }


def audit(data):
    # Optional data replay. Only the two public development batches in extension.py.
    import extension

    study = extension.study
    if not all((study.novel.CACHE / f"{i}.csv").exists() for i in study.novel.SPECS):
        raise FileNotFoundError("Populate the 061 UCI cache before running --splits")
    nested = {}
    overlaps = []
    for series, jobs in [
        ("original", study.jobs("new")),
        ("additional", extension.jobs(range(2))),
    ]:
        meta = []
        for job in jobs:
            panel, name, r, n, x, _, tr, te, _, _ = job
            meta.append(study.metadata(job))
            if series == "original":
                if n == 64:
                    nested[name, r] = tr, te
                else:
                    fit64, test64 = nested.pop((name, r))
                    np.testing.assert_array_equal(fit64, tr[:64])
                    np.testing.assert_array_equal(test64, te)
            if panel == "new" and name in {"balance", "concrete"}:
                if name == "balance":
                    train, query = x[tr], x[te][:, [2, 3, 0, 1]]
                else:
                    train, query = x[tr, :7], x[te, :7]
                known = set(map(tuple, train))
                overlaps.append(
                    {
                        "series": series,
                        "task": name,
                        "B": n,
                        "repeat": r,
                        "related": sum(tuple(q) in known for q in query),
                        "total": len(te),
                    }
                )
        match(subset(data[series][0], "PairGate"), pd.DataFrame(meta))
        print(series, len(meta), "metadata checks passed")
    assert not nested
    return (
        pd.DataFrame(overlaps)
        .sort_values(["series", "task", "B", "repeat"])
        .reset_index(drop=True)
    )


def task_means(data):
    parts = []
    for series, (scores, external) in data.items():
        anchor = subset(scores, "Gate")
        for method in ["PairGate", "Pair", "Gate"]:
            x = subset(scores, method)
            rivals = dict(external)
            if method == "PairGate":
                rivals["Gate"] = anchor
            for rival, y in rivals.items():
                z = match(x, y)
                assert np.isfinite(
                    z.filter(regex=r"^(raw_)?(loss|brier|auc)_[ab]$").values
                ).all()
                f = z[KEY + ["fallback"]].copy()
                f["series"], f["method"], f["rival"] = series, method, rival
                f["rival_output"] = "native" if rival == "TabPFN" else "oof_calibrated"
                agg = {"repeat": "size", "fallback": "sum"}
                for metric in METRICS + RAW:
                    col = (
                        "raw_" if rival == "TabPFN" and metric in METRICS else ""
                    ) + metric
                    f["method_" + metric] = z[metric + "_a"]
                    f["rival_" + metric] = z[col + "_b"]
                    f["delta_" + metric] = z[metric + "_a"] - z[col + "_b"]
                    if z.fallback.any():
                        np.testing.assert_allclose(
                            f.loc[z.fallback == 1, "delta_" + metric], 0, atol=1e-12
                        )
                    for prefix in ("method_", "rival_", "delta_"):
                        agg[prefix + metric] = "mean"
                parts.append(f.groupby(GROUP + ["task"], as_index=False).agg(agg))
    return pd.concat(parts, ignore_index=True).rename(columns={"repeat": "repeats"})


def estimate(x):
    delta = x.delta_loss
    lo, hi = t.interval(0.95, len(x) - 1, loc=delta.mean(), scale=delta.sem())
    loo = (delta.sum() - delta) / (len(x) - 1)
    return {
        "n": len(x),
        "method_loss": x.method_loss.mean(),
        "rival_loss": x.rival_loss.mean(),
        "delta_loss": delta.mean(),
        "lo95": lo,
        "hi95": hi,
        "median": delta.median(),
        "wins": sum(delta < 0),
        "ties": sum(delta == 0),
        "worse_over_01": sum(delta > 0.01),
        "worst": delta.max(),
        "worst_task": x.loc[delta.idxmax(), "task"],
        "loo_min": loo.min(),
        "loo_max": loo.max(),
        "delta_brier": x.delta_brier.mean(),
        "delta_auc": x.delta_auc.mean(),
        "method_raw_loss": x.method_raw_loss.mean(),
        "rival_raw_loss": x.rival_raw_loss.mean(),
        "delta_raw_loss": x.delta_raw_loss.mean(),
        "delta_raw_brier": x.delta_raw_brier.mean(),
        "delta_raw_auc": x.delta_raw_auc.mean(),
    }


def summarize(tasks):
    rows = []
    for key, frame in tasks.groupby(GROUP):
        for label, drop in SUBSETS.items():
            if drop and key[1] == "dev":
                continue
            assert drop.issubset(set(frame.task))
            part = frame[~frame.task.isin(drop)]
            rows.append(
                dict(
                    zip(GROUP, key, strict=True),
                    subset=label,
                    repeats=int(part.repeats.iloc[0]),
                    fallback=part.fallback.sum(),
                    **estimate(part),
                )
            )
    return pd.DataFrame(rows)


def change(tasks):
    """Difference in gaps on the same twelve sources and paired test rows."""
    rows = []
    orig = tasks[(tasks.series == "original") & (tasks.method == "PairGate")]
    for model, x in orig.groupby("rival"):
        panel = x.pivot(index="task", columns="B", values="delta_loss")
        assert panel.shape == (12, 2) and panel.notna().all().all()
        for label, drop in SUBSETS.items():
            a = panel.drop(index=list(drop))
            diff = a[128] - a[64]
            lo, hi = t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=diff.sem())
            rows.append(
                {
                    "rival": model,
                    "subset": label,
                    "n": len(a),
                    "delta64": a[64].mean(),
                    "delta128": a[128].mean(),
                    "delta128_minus_delta64": diff.mean(),
                    "lo95": lo,
                    "hi95": hi,
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--splits",
        action="store_true",
        help="Check splits from cached development matrices",
    )
    args = parser.parse_args()
    data = inputs()
    tasks = task_means(data)
    tables = {"tasks": tasks, "pairs": summarize(tasks), "sizes": change(tasks)}
    if args.splits:
        tables["overlap"] = audit(data)
    for name, result in tables.items():
        path = HERE / f"contrast_{name}.csv"
        if args.check:
            pd.testing.assert_frame_equal(
                read_output(path), result, check_dtype=False, atol=1e-11, rtol=0
            )
        else:
            result.to_csv(path, index=False, float_format="%.14g", lineterminator="\n")
        print(name, len(result), "checked" if args.check else "saved")


def read_output(path):
    return pd.read_csv(path, keep_default_na=False)


if __name__ == "__main__":
    main()
