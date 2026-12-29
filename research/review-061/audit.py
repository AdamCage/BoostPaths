"""Recompute task effects from split-level public files, independent of analysis.py."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, nct, t

HERE = Path(__file__).resolve().parent
R = HERE.parent
MB = R / "maxbias"
KEY = ["task", "repeat", "B", "seed", "train_hash", "test_hash", "fold_hash"]
observed = set(
    pd.read_csv(R / "development-registry.csv").query("kind=='uci-observed'").task
)
rows = []


def describe(panel, n, name, diff, subset="all", metric="loss"):
    assert diff.index.is_unique and diff.notna().all()
    x = diff.to_numpy()
    k = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    loo = (x.sum() - x) / (k - 1)
    out = {
        "panel": panel,
        "B": n,
        "pair": name,
        "subset": subset,
        "metric": metric,
        "tasks": k,
        "mean": mean,
        "sd": sd,
        "median": np.median(x),
        "wins": (x < -1e-12).sum(),
        "ties": (abs(x) <= 1e-12).sum(),
        "harm": (x > 0.01).sum(),
        "min": x.min(),
        "max": x.max(),
        "loo_min": loo.min(),
        "loo_max": loo.max(),
    }
    for tag, q in [("95", 0.975), ("975", 0.9875)]:
        w = t.ppf(q, k - 1) * sd / np.sqrt(k)
        out["lo" + tag], out["hi" + tag] = mean - w, mean + w
    if k <= 12:
        s = np.asarray(list(itertools.product([-1, 1], repeat=k)))
        out["flip"] = np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-12)
    rows.append(out)
    return out


def development():
    s = R / "strong"
    key = [c for c in KEY if c != "fold_hash"]
    fresh = pd.read_csv(s / "fresh_runs.csv").merge(
        pd.read_csv(s / "fresh_cat_runs.csv"), on=key, validate="1:1"
    )
    assert len(fresh) == 168
    w = fresh.groupby("task").mean(numeric_only=True)
    for a, b in [
        ("cal_base", "std_cal"),
        ("cal_adapt_base", "std_cal"),
        ("cal_adapt_base", "cal_base"),
        ("cal_angle", "cal_base"),
    ]:
        d = w[a] - w[b]
        for tag, v in [
            ("all", d),
            ("no_ttt", d.drop("tictactoe")),
            ("observed", d[d.index.isin(observed)]),
        ]:
            describe("fresh", 128, a + "-" + b, v, tag)
    budget = R / "budget"
    c = pd.read_csv(budget / "cat.csv")
    extra = pd.read_csv(budget / "extra.csv")
    dev = pd.concat(
        [pd.read_csv(MB / "development.csv"), pd.read_csv(HERE / "scale_dev.csv")]
    )
    for series in ["budget", "sizes"]:
        raw = pd.read_csv(budget / (series + "_runs.csv"))
        idx = KEY if series == "budget" else key
        ref = (
            c if series == "budget" else pd.read_csv(R / "direction/real_cat_runs.csv")
        )
        mat = raw.pivot(index=idx, columns="model", values="logloss")
        mat["Cat"] = ref[ref.series == series].set_index(idx).std_cal
        if series == "budget":
            mat["CatCV"] = extra.set_index(KEY).selected
            z = dev.pivot(index=KEY, columns="model", values="loss").reindex(mat.index)
            np.testing.assert_allclose(z.FB, mat.FB, rtol=0.0, atol=1.0e-11)
            mat = mat.join(z.drop(columns="FB"))
        assert mat.notna().all().all() and len(mat) == (
            168 if series == "budget" else 352
        )
        tasks = mat.groupby(level=["B", "task"]).mean()
        if series == "sizes":
            v = tasks.F - tasks.Cat
            describe(series, "64-512", "F-Cat", v.loc[64] - v.loc[512])
            for n in [64, 128, 256, 512]:
                describe(series, n, "F-Cat", v.loc[n])
            continue
        tasks = tasks.loc[128]
        dev_means = tasks
        for term in [
            "FB-Cat",
            "FB-CatCV",
            "FB-F",
            "F-Cat",
            "F-CatCV",
            "A-F",
            "A-Cat",
            "A-K3",
            "FBC-FB",
            "FB3-CatCV",
            "FB3-Cat",
            "FB-FB3",
            "Gate-FB",
            "Max-FB",
            "Max-Gate",
            "Gate-CatCV",
            "K3-K16",
            "AB-A",
            "AC-A",
            "A-flat",
            "Gate3-CatCV",
            "Gate3-Gate",
            "Gate3-FB3",
            "Gate3-FB",
            "Scale3-Max3",
            "Scale3-Gate3",
            "Scale3-FB3",
            "Scale3-CatCV",
        ]:
            a, b = term.split("-")
            d = tasks[a] - tasks[b]
            for tag, v in [
                ("all", d),
                ("observed", d[d.index.isin(observed)]),
                ("constructed", d[~d.index.isin(observed)]),
                ("no_ttt", d.drop("tictactoe")),
            ]:
                describe(series, 128, term, v, tag)
    return dev_means


def additional():
    data = pd.concat(
        [
            pd.read_csv(x)
            for x in [
                MB / "new.csv",
                MB / "competitors.csv",
                MB / "pfn.csv",
                HERE / "controls.csv",
                HERE / "cat_auto.csv",
                HERE / "scale_check.csv",
            ]
        ]
    )
    # "as delivered": external PFN has no added recalibration.
    for metric in ("loss", "brier", "auc"):
        data[metric] = data[metric].fillna(data["raw_" + metric])
    data = data[data.model != "FB3check"]
    assert data.groupby(KEY).size().eq(20).all()
    wanted = [
        "Max-FB",
        "Max-CatCV",
        "Max-Gate",
        "Max-Shuffle",
        "FB-Cat",
        "FB-CatCV",
        "FB-LGB",
        "Gate-CatCV",
        "Gate-Cat",
        "Gate-LGB",
        "Gate-CatAutox3",
        "Gate-ET",
        "Gate-LRcv",
        "Gate-FB",
        "FB3-CatCV",
        "FB3-Cat",
        "FB3-LGB",
        "FB3-ET",
        "FB3-LRcv",
        "FB3-CatD3x3",
        "CatD3x3-CatD3",
        "FB3-FB3x1",
        "FB-FB3",
        "F-CatCV",
        "FB-F",
        "FB3-CatAutox3",
        "CatAutox3-CatAuto",
        "CatAuto-CatCV",
        "FB3-TabPFN",
        "Max-TabPFN",
        "FB-TabPFN",
        "Gate-TabPFN",
        "FB3-Max3",
        "FB3-Gate",
        "Scale3-Max3",
        "Scale3-Gate3",
        "Scale3-FB3",
        "Scale3-CatCV",
        "Gate3-FB3",
        "Gate3-CatCV",
        "Gate3-CatAutox3",
        "Gate3-TabPFN",
        "Scale3-TabPFN",
        "Gate3-Gate",
        "Gate3-FB",
        "Gate3-LGB",
        "Gate3-LRcv",
        "Gate3-ET",
        "Gate3-Cat",
        "Gate3-Max3",
    ]
    effects = pd.read_csv(MB / "effects.csv").query("primary").set_index("term")
    for metric in ("loss", "raw_loss", "brier", "auc"):
        m = data.pivot(index=KEY, columns="model", values=metric)
        assert m.shape == (144, 20) and m.notna().all().all()
        w = m.groupby(level=["B", "task"]).mean()
        if metric == "loss":
            task = w.copy()
        for pair in wanted:
            a, b = pair.split("-")
            diff = w[a] - w[b] if metric != "auc" else w[b] - w[a]
            if metric == "loss":
                describe("uci12", "64-128", pair, diff.loc[64] - diff.loc[128])
            for n in [64, 128]:
                d = diff.loc[n]
                out = describe("uci12", n, pair, d, metric=metric)
                if metric == "raw_loss" and b != "TabPFN":
                    change = task.loc[n, a] - task.loc[n, b] - d
                    describe("uci12", n, pair, change, metric="calibration_change")
                if metric == "loss" and n == 128:
                    if pair in effects.index:
                        for col, orig in [
                            ("mean", "delta"),
                            ("lo975", "low975"),
                            ("hi975", "high975"),
                            ("wins", "wins"),
                            ("harm", "harm"),
                            ("flip", "p_flip"),
                        ]:
                            np.testing.assert_allclose(
                                out[col], effects.loc[pair, orig], atol=1e-12, rtol=0.0
                            )
                    for tag, ex in [
                        ("no_binary", ["ljubljana"]),
                        ("no_shape", ["drybean", "raisin"]),
                        ("no_group4", ["balance", "concrete", "student", "optdigits"]),
                    ]:
                        describe("uci12", n, pair, d.drop(ex), tag)
                    raw = (m[a] - m[b]).xs(n, level="B").groupby(level="task")
                    out["repeat_var_over_6"] = raw.var().mean() / 6
    return task


def power(rows):
    # Marginal two-sided test. Multicomparison thresholds apply to one contrast at a time.
    out = []
    sizes = np.arange(3, 4001)
    pilots = {
        r["panel"] + "_" + r["pair"]: r["sd"]
        for r in rows
        if r["metric"] == "loss"
        and r["subset"] == "all"
        and r["B"] == 128
        and r["pair"]
        in (
            "FB-CatCV",
            "FB3-CatCV",
            "Max-FB",
            "Max-CatCV",
            "FB3-CatAutox3",
            "Gate-CatCV",
            "Gate-FB",
            "Gate3-CatCV",
            "Gate3-FB3",
        )
    }
    pilots.update({"s010": 0.010, "s015": 0.015, "s020": 0.020})
    for alpha in [0.05, 0.025]:
        crit = t.ppf(1 - alpha / 2, sizes - 1)
        for tag, s in pilots.items():
            deltas = [0.002, 0.003, 0.004, 0.005, 0.006]
            if tag.endswith(("Gate-FB", "Gate3-FB3")):
                deltas.extend([0.0006, 0.001])
            for d in deltas:
                nc = d * np.sqrt(sizes) / s
                pw = nct.sf(crit, sizes - 1, nc) + nct.cdf(-crit, sizes - 1, nc)
                out.append(
                    {
                        "source": tag,
                        "sd": s,
                        "delta": d,
                        "alpha": alpha,
                        "n80": sizes[pw >= 0.8][0],
                        "n90": sizes[pw >= 0.9][0],
                        "p12": pw[9],
                    }
                )
    return pd.DataFrame(out)


def tails():
    out = []
    for n in [12, 42, 60, 80, 100, 120, 160, 200, 250]:
        cap = int(0.10 * n)
        cap95 = max(
            [-1] + [x for x in range(cap + 1) if beta.ppf(0.95, x + 1, n - x) < 0.1]
        )
        out.append(
            {
                "n": n,
                "cap": cap,
                "upper95": beta.ppf(0.95, cap + 1, n - cap),
                "cap95": cap95,
                "pass05": binom.cdf(cap95, n, 0.05),
                "pass03": binom.cdf(cap95, n, 0.03),
            }
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    args = arg.parse_args()
    outputs = {
        "dev_means": development().reset_index(),
        "new_means": additional().reset_index(),
        "contrasts": pd.DataFrame(rows),
        "power": power(rows),
        "tails": tails(),
    }
    for name, df in outputs.items():
        path = HERE / (name + ".csv")
        content = df.to_csv(index=False, float_format="%.11g", lineterminator="\n")
        if args.check:
            assert path.read_text(encoding="utf-8") == content, name
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
        print(name, len(df))
