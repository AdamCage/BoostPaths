"""Audit paired keys, reconstruct all task effects and history-level comparisons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

D = Path(__file__).resolve().parent
METRICS = ["loss", "raw_loss", "brier", "raw_brier", "auc", "raw_auc"]
SPLIT = ["panel", "task", "repeat"]
FIELDS = [
    "B",
    "p",
    "seed",
    "train_hash",
    "test_hash",
    "fold_hash",
    "positives",
    "test_count",
    "fallback",
]
SYN = ["B", "law", "p"]


def read(name):
    return pd.read_csv(D / (name + ".csv"))


def paired(left, right, level=0.95):
    x = left - right
    n = len(x)
    assert n > 1 and np.isfinite(x).all()
    half = t.ppf((1 + level) / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    loo = (x.sum() - x) / (n - 1)
    return {
        "n": n,
        "estimate": x.mean(),
        "level": level,
        "lo": x.mean() - half,
        "hi": x.mean() + half,
        "risk": left.mean(),
        "reference": right.mean(),
        "relative_pct": 100 * x.mean() / right.mean() if right.mean() else np.nan,
        "wins": int((x < -1e-12).sum()),
        "ties": int((x.abs() <= 1e-12).sum()),
        "median": x.median(),
        "large_losses": int((x > 0.01).sum()),
        "worst": x.idxmax(),
        "worst_delta": x.max(),
        "best": x.idxmin(),
        "best_delta": x.min(),
        "loo_low": loo.min(),
        "loo_high": loo.max(),
    }


def panels():
    real = read("real")
    bench = read("bench")
    extra = read("extra")
    gate = real.query("model=='Gate'").set_index(SPLIT).sort_index()
    old = bench.query("model=='Gate'").set_index(SPLIT).sort_index()
    pd.testing.assert_frame_equal(
        gate[METRICS], old[METRICS], atol=1e-10, rtol=1e-10, check_exact=False
    )
    yield "real", pd.concat([real, bench.query("model!='Gate'")]), {"dev": 4, "new": 6}
    yield "small", read("small"), {"new": 6}
    yield "extra", extra, {"dev": 6, "new": 6}
    yield (
        "extra_cat",
        pd.concat(
            [
                extra.query("repeat<2 and model in ['PairGate','Gate']"),
                read("extra_cat"),
            ]
        ),
        {"dev": 2, "new": 2},
    )
    for prefix in ("select", "guard", "median"):
        yield prefix + "_real", read(prefix + "_real"), {"dev": 4, "new": 4}


def actual():
    means, details, contrasts = [], [], []
    unique = []
    for series, f, counts in panels():
        assert not f.duplicated(SPLIT + ["model"]).any()
        assert f.groupby(SPLIT)[FIELDS].nunique(dropna=False).max().max() == 1
        if series == "median_real":
            prev = read("guard_real")
            cols = SPLIT + FIELDS + ["model"] + METRICS
            keys = SPLIT + ["model"]
            both = set(f.model).intersection(prev.model)
            assert len(both) == 7

            def same(data, both=both, cols=cols, keys=keys):
                return (
                    data.loc[data.model.isin(both), cols].set_index(keys).sort_index()
                )

            pd.testing.assert_frame_equal(
                same(f), same(prev), rtol=1e-10, atol=1e-11, check_exact=False
            )
        elif series != "extra_cat":
            unique.append(
                f.query("model=='Gate'")[["panel", "task", "B", "train_hash"]]
            )
        for panel, nrep in counts.items():
            z = f.loc[f.panel == panel]
            assert z.task.nunique() == (42 if panel == "dev" else 12)
            assert z.groupby(["task", "model"]).size().min() == nrep
            assert len(z) == z.task.nunique() * z.model.nunique() * nrep
            assert (
                np.isfinite(z[["loss", "raw_loss", "brier", "raw_brier"]]).all().all()
            )
            by = z.groupby(["task", "model"])[METRICS].mean()
            meta = {"series": series, "panel": panel, "repeats": nrep}
            details.append(by.reset_index().assign(**meta))
            means.append(by.groupby("model").mean().reset_index().assign(**meta))
            pairs = [
                ("PairGate", m) for m in sorted(z.model.unique()) if m != "PairGate"
            ]
            if series in ("real", "extra", "small"):
                pairs.extend(
                    [
                        ("Pair", "Joint"),
                        ("Pair", "Drop"),
                        ("Joint", "Fresh"),
                        ("Joint", "Greedy"),
                        ("FreshGate", "Gate"),
                        ("FreshGate", "GreedyGate"),
                        ("FreshGate", "PairGate"),
                    ]
                )
            for new in ("Selective", "Guard", "Median"):
                if new in z.model.unique():
                    for alt in ["Fresh", "Joint", "Permuted", "Selective", "Guard"]:
                        if alt == new or alt not in z.model.unique():
                            continue
                        pairs.extend(
                            [
                                (new, alt),
                                (
                                    new + "Gate",
                                    ("Pair" if alt == "Joint" else alt) + "Gate",
                                ),
                            ]
                        )
                    pairs.append((new + "Gate", "Gate"))
            for metric in METRICS:
                wide = by[metric].unstack()
                for target, other in pairs:
                    primary = (series, panel, metric, target) == (
                        "real",
                        "dev",
                        "loss",
                        "PairGate",
                    ) and other in ("Gate", "CatCVx3")
                    good = wide[[target, other]].dropna()
                    values = paired(
                        good[target], good[other], 0.975 if primary else 0.95
                    )
                    if metric.endswith("auc"):
                        values.update(paired(-good[target], -good[other]))
                        for k in ("risk", "reference", "relative_pct"):
                            values[k] *= -1
                    contrasts.append(
                        dict(
                            **meta,
                            primary=primary,
                            metric=metric,
                            target=target,
                            other=other,
                            **values,
                        )
                    )
    assert not pd.concat(unique).duplicated().any()
    return {
        "panel_means": pd.concat(means),
        "task_means": pd.concat(details),
        "effects": pd.DataFrame(contrasts),
    }


def simulations():
    means, contrasts, telemetry = [], [], []
    for name in ("sim", "transfer", "select_sim", "guard_sim", "median_sim"):
        f = read(name)
        assert not f.duplicated(SYN + ["repeat", "model"]).any()
        for key, z in f.groupby(SYN):
            meta = dict(series=name, **dict(zip(SYN, key, strict=True)))
            expected = (
                64
                if name in ("guard_sim", "median_sim")
                or (name == "sim" and key[0] == 128)
                else 32
            )
            assert (
                z.repeat.nunique() == expected
                and z.groupby("repeat").seed.nunique().max() == 1
            )
            means.append(
                z.groupby("model")[["loss", "raw_loss"]]
                .mean()
                .reset_index()
                .assign(**meta, n=expected)
            )
            pairs = []
            for target in [
                "PairGate",
                "Pair",
                "Joint",
                "SelectiveGate",
                "Selective",
                "GuardGate",
                "Guard",
                "MedianGate",
                "Median",
            ]:
                if target not in z.model.unique():
                    continue
                for other in sorted(z.model.unique()):
                    if target != other:
                        pairs.append((target, other))
            for metric in ["loss", "raw_loss"]:
                wide = z.pivot(index="repeat", columns="model", values=metric)
                assert np.isfinite(wide).all().all()
                if "MedianGate" in wide or "GuardGate" in wide:
                    mid = (wide.PairGate + wide.FreshGate) / 2
                    for method in ("MedianGate", "GuardGate"):
                        if method in wide:
                            contrasts.append(
                                dict(
                                    **meta,
                                    metric=metric,
                                    target=method,
                                    other="HalfGain",
                                    **paired(wide[method], mid),
                                )
                            )
                for target, other in pairs:
                    contrasts.append(
                        dict(
                            **meta,
                            metric=metric,
                            target=target,
                            other=other,
                            **paired(wide[target], wide[other]),
                        )
                    )
        if name != "transfer":
            q = read(name + "_paths")
            if "granted" in q:
                q["any_grant"] = (q.granted > 0).where(q.granted.notna()).astype(float)
            cols = [k for k in q if k not in SYN + ["repeat", "seed", "model"]]
            telemetry.append(
                q.groupby(SYN + ["model"])[cols]
                .mean()
                .reset_index()
                .assign(series=name)
            )
    return {
        "sim_means": pd.concat(means),
        "sim_effects": pd.DataFrame(contrasts),
        "path_means": pd.concat(telemetry),
    }


def main(check):
    for name, f in {**actual(), **simulations()}.items():
        f = f.reset_index(drop=True)
        if check:
            ref = read(name)
            if "worst" in ref:
                for k in ("worst", "best"):
                    ref[k] = ref[k].astype(str)
                    f[k] = f[k].astype(str)
            pd.testing.assert_frame_equal(
                ref, f, rtol=1e-10, atol=1e-11, check_dtype=False, check_exact=False
            )
        else:
            f.to_csv(D / (name + ".csv"), index=False, float_format="%.15g")
        print(name, len(f), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
