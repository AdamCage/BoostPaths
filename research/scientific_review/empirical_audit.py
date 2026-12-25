"""Reproduce the 052/053 audit from the repository root.

The default path uses only aggregate tables, NumPy and pandas. --controls also
fits logistic comparators and checks row overlap using verified local panels.
No data downloads or model refits of the nine original methods.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
LOGIT = Path(__file__).with_name("empirical_logistic.csv")
WORLDS = ("consumer", "business", "proxy")
PERIODS = ("train", "validation", "test", "holdout")
SCORES = ["S", "D", "holdout_loss", "holdout_auc", "holdout_C"]
UNIT = ["source", "window", "horizon", "n", "mode"]
CELL = [*UNIT, "repeat"]
STANDARD = ["lightgbm", "l2", "catboost", "xgboost", "sklearn"]
PENALTY = ["path", "weak"]
METHODS = STANDARD + PENALTY + ["zero", "shuffle"]
SETS = {"std2": STANDARD[:2], "path2": PENALTY, "std5": STANDARD, "all7": STANDARD + PENALTY}


def read(stage, file):
    return pd.read_csv(ROOT / "results" / f"{stage:03}" / file)


def show(name, frame):
    print("\n" + name, frame.to_string(float_format=lambda x: f"{x:.8f}"), sep="\n")


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


def match(result, expected, key):
    a = result.set_index(key).sort_index()
    b = expected.set_index(key).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    close(a[b.columns].to_numpy(float), b.to_numpy(float))


def load(stage):
    folder = ROOT / "results" / f"{stage:03}"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for name, digest in manifest["artifacts"].items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} checksum failed")
    runs = read(stage, "runs.csv.gz")
    if (runs.duplicated([*CELL, "method"]).any() or set(runs.method) != set(METHODS)
            or not runs.groupby(CELL).size().eq(9).all() or runs.isna().any().any()
            or len(runs) != {52: 31104, 53: 4590}[stage]):
        raise ValueError("Unexpected runs or pairing")
    if stage == 53:
        draw_key = ["source", "window", "repeat", "n"]
        log = read(stage, "sampling.csv").query("eligible == 1")
        match(runs[draw_key].drop_duplicates(), log[draw_key], draw_key)
        show("Events, eligible Train draws", log.query("n == 1000").groupby("source").events
             .agg(count="count", minimum="min", median="median", maximum="max",
                  under_ten=lambda v: (v < 10).sum()))
    loss = runs[[p + "_loss" for p in PERIODS]].to_numpy()
    auc = runs[[p + "_auc" for p in PERIODS]].to_numpy()
    close(runs.S, loss.std(axis=1))
    close(runs.future, loss[:, 3] - loss[:, 2])
    close(runs.D, np.abs(loss[:, 3] - loss[:, 2]))
    close(runs.auc_gap, auc[:, 0] - auc[:, 3])
    close(runs.auc_sd, auc.std(axis=1))
    paired_lengths = runs.pivot(index=[k for k in CELL if k != "mode"] + ["method"],
                                columns="mode", values=["rounds", "validation_loss"])
    close(paired_lengths["rounds"]["fixed"], 80)
    if (not paired_lengths["rounds"]["selected"].isin([10, 20, 40, 60, 80]).all()
            or (paired_lengths["validation_loss"]["selected"]
                > paired_lengths["validation_loss"]["fixed"]).any()):
        raise ValueError("Invalid selected prefix")
    # S^2 = V_later + V_train. Compute per fit before any averaging.
    runs["S3"] = loss[:, 1:].std(axis=1)
    runs["V_later"] = .75 * runs.S3**2
    runs["V_train"] = 3 / 16 * (loss[:, 0] - loss[:, 1:].mean(axis=1))**2
    close(runs.S**2, runs.V_later + runs.V_train)
    path = runs.query("method == 'path'").set_index(CELL).sort_index()
    base = runs.query("method == 'lightgbm'").set_index(CELL).sort_index()
    denom = path.S + base.S
    parts = (path[["V_later", "V_train"]] - base[["V_later", "V_train"]]).div(denom, axis=0)
    close(parts.sum(axis=1), path.S - base.S)
    # Post-hoc selectors never read Test or Holdout to select a candidate.
    extra = []
    for name, options in SETS.items():
        candidates = runs[runs.method.isin(options)].copy()
        candidates["priority"] = candidates.method.map({m: i for i, m in enumerate(options)})
        best = candidates.sort_values(["validation_loss", "priority"]).drop_duplicates(CELL)
        extra.append(best.drop(columns="priority").assign(method=name))
    avg = pd.concat([runs, *extra]).drop(columns="repeat").groupby([*UNIT, "method"]).mean()
    by_method = {m: avg.xs(m, level="method") for m in METHODS + list(SETS)}
    original = avg.reset_index().query("method in @METHODS")
    if stage == 53:
        match(original, read(stage, "windows.csv"), [*UNIT, "method"])
    else:
        original["source"] = "sim"
    means_key = ["source", "horizon", "n", "mode", "method"]
    match(original.groupby(means_key).mean().reset_index(), read(stage, "means.csv"), means_key)
    delta = by_method["path"] - by_method["lightgbm"]
    for ctrl in ("zero", "shuffle", "weak", "l2"):
        delta["S_vs_" + ctrl] = by_method["path"].S - by_method[ctrl].S
    match(delta.reset_index(), read(stage, "paired.csv"), UNIT)
    delta[["via_later", "via_train"]] = parts.groupby(level=UNIT).mean()
    effects = delta.reset_index()
    if stage == 52:
        effects["source"] = "sim"
    for key in SCORES:
        effects[key + "_wins"] = (effects[key] * (-1 if key == "holdout_auc" else 1) < 0)
    grouping = ["source", "horizon", "n", "mode"]
    grouped = effects.groupby(grouping)
    means = grouped.mean()
    means["units"] = grouped.size()
    wins = [s + "_wins" for s in SCORES]
    means[wins] = grouped[wins].sum()
    match(means.reset_index(), read(stage, "effects.csv"), grouping)
    print(f"0{stage}: {len(runs)} rows verified, {len(delta)} comparisons")
    return by_method, delta


def bootstrap(frame, seed, count):
    """Draw whole matched histories within each world in the registered order."""
    rng = np.random.default_rng(seed)
    draws = np.zeros((count, frame.shape[1]))
    for src in WORLDS:
        values = frame.loc[src].sort_index().to_numpy()
        if len(values) != 48:
            raise ValueError("Missing world histories")
        for start in range(0, count, 1000):
            ids = rng.integers(48, size=(min(1000, count - start), 48))
            draws[start:start+len(ids)] += values[ids].mean(axis=1) / 3
    tail = .05 / (2 * frame.shape[1])
    lo, hi = np.quantile(draws, (tail, 1 - tail), axis=0)
    return pd.DataFrame(dict(delta=frame.mean(), lower=lo, upper=hi))


def intervals(m, delta):
    small = delta.xs(("shift", 1000, "fixed"), level=["horizon", "n", "mode"])
    big = delta.xs(("shift", 10000, "fixed"), level=["horizon", "n", "mode"])
    primary = small[[*SCORES, "S_vs_zero", "S_vs_shuffle"]].copy()
    primary["S_1k_minus_10k"] = small.S - big.S
    ci = bootstrap(primary, 520051, 20000).rename_axis("contrast")
    match(ci.reset_index(), read(52, "intervals.csv"), ["contrast"])
    show("052 registered intervals", ci)
    contrasts = {}
    for mode in ("fixed", "selected"):
        for a, b in comparisons():
            diff = (m[a] - m[b]).holdout_loss.xs(("shift", 1000, mode),
                                                level=["horizon", "n", "mode"])
            contrasts[f"{mode} {a}-{b}"] = diff
        by_size = delta.holdout_loss.xs(("shift", mode), level=["horizon", "mode"]).unstack("n")
        contrasts[f"{mode} interaction 1k-10k"] = by_size[1000] - by_size[10000]
    show("052 exploratory Holdout loss contrasts with Bonferroni intervals",
         bootstrap(pd.DataFrame(contrasts), 5253001, 60000))


def comparisons():
    return [("path", ref) for ref in ("lightgbm", "zero", "shuffle", "l2", "catboost")] + [
        ("path2", "std2"), ("path2", "std5"), ("all7", "std5")]


def describe(stage, m, delta):
    h = "shift" if stage == 52 else "real"
    small = delta.xs((h, 1000), level=["horizon", "n"])
    cols = ["S", "via_train", "via_later", "S3", "D", "test_loss", "holdout_loss",
            "holdout_auc", "holdout_brier"]
    show("By source", small.groupby(level=["source", "mode"])[cols].mean())
    group = ["horizon"] if stage == 52 else ["source"]
    show("Size and prefix selection", delta.groupby(level=[*group, "mode", "n"])
         [["S", "D", "holdout_loss", "holdout_auc"]].mean())
    level = [*group, "mode"]
    for a, b in comparisons():
        contrast = (m[a] - m[b]).xs(1000, level="n")
        contrast = contrast[contrast.index.get_level_values("horizon") == h]
        grouped = contrast.groupby(level=level)
        table = grouped[["holdout_loss", "holdout_auc", "holdout_brier"]].mean()
        table["median_loss_delta"] = grouped.holdout_loss.median()
        table["loss_wins"] = (contrast.holdout_loss < 0).groupby(level=level).sum()
        table["ties"] = (contrast.holdout_loss == 0).groupby(level=level).sum()
        show(a + " - " + b, table)
    if stage == 52:
        show("052 overall", small.groupby(level="mode")[cols].mean())
        show("052 minimum of H-Test", pd.DataFrame({name: v.future.xs(
            ("shift", 1000, "fixed"), level=["horizon", "n", "mode"])
            for name, v in m.items() if name in ("path", "lightgbm")}).min().to_frame())
        return
    for (source, mode), block in small.groupby(level=["source", "mode"]):
        x = block[["S", "D", "holdout_loss", "holdout_auc"]].to_numpy()
        for length in ([1, 3] if source == "sba" else [1]):
            omit = np.array([np.delete(x, np.s_[i:i+length], axis=0).mean(axis=0)
                             for i in range(len(x) - length + 1)])
            show(f"{source} {mode} deleting {length} consecutive window(s)",
                 pd.DataFrame(omit, columns=["S", "D", "loss", "auc"]).agg(["min", "max"]))
            passes = ((omit[:, 0] < 0) & (omit[:, 1] <= 0) &
                      (omit[:, 2] <= .001) & (omit[:, 3] >= -.005))
            print("Point criteria met after deletion", int(passes.sum()), "of", len(omit))
    logs = read(53, "sampling.csv").query("eligible == 1 and n == 1000")
    holdout = read(53, "drift.csv").query("period == 'holdout'")
    temp = logs.merge(holdout[["source", "window", "rate"]], on=["source", "window"],
                      suffixes=("_train", "_h"), validate="many_to_one")
    q, p = temp.rate_h, temp.rate_train
    temp["constant_loss"] = -q * np.log(p) - (1-q) * np.log1p(-p)
    by_window = temp.groupby(["source", "window"]).constant_loss.mean()
    path = m["path"].holdout_loss.xs(("real", 1000, "fixed"), level=["horizon", "n", "mode"])
    show("Intercept from Train vs path 80",
         pd.DataFrame(dict(constant=by_window, path=path, path_wins=(path < by_window)))
         .groupby(level="source").agg({"constant":"mean", "path":"mean", "path_wins":"sum"}))


def controls(sim_only):
    """Exploratory paired logistic baseline. Use the same frozen blocks, no private output."""
    from boostpaths import penalty_real, penalty_trials, temporal_real
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    if Path.cwd() != ROOT:
        raise ValueError("Run --controls from the project root")
    sba, prosper = temporal_real.SOURCES.values()
    required = [sba._CACHE / x for x in sba._ARRAYS] + [
        prosper._CACHE / prosper._FILE, prosper._CACHE / f"prosper-{prosper.PANEL_SHA256[:16]}.npz"]
    if not sim_only and not all(p.is_file() for p in required):
        raise FileNotFoundError("Verified panels required. See research/penalty-data.md")
    sampling = read(53, "sampling.csv").set_index(["source", "window", "repeat", "n"])
    drift = read(53, "drift.csv").set_index(["source", "window", "period"])
    rows = []
    sources = dict.fromkeys(WORLDS, 48)
    if not sim_only:
        sources.update(sba=14, prosper=2)
    with threadpool_limits(1):
        for src, windows in sources.items():
            is_sim = src in WORLDS
            test, holdout, trains = [], [], []
            for window in range(windows):
                for r in range(1 if is_sim else 4):
                    if is_sim:
                        b = penalty_trials.simulation(src, window, 1000)
                        b["holdout"] = b["shift"]
                    else:
                        b = penalty_real.blocks(src, window, 1000, r)
                        idx = penalty_real._indices(src, window, 1000, r)
                        if r == 0:
                            test.append(set(idx["test"]))
                            holdout.append(set(idx["holdout"]))
                            trains.append(set())
                        close(sampling.loc[(src, window, r, 1000), "events"], b["train"].y.sum())
                        for k in PERIODS[1:]:
                            close(drift.loc[(src, window, k), "events"], b[k].y.sum())
                        if len(np.unique(b["train"].y)) < 2:
                            continue
                        trains[-1].update(idx["train"])
                    scaler = StandardScaler().fit(b["train"].X)
                    X = {k: scaler.transform(b[k].X) for k in PERIODS}
                    y = {k: b[k].y for k in PERIODS}

                    def loss(k, model):
                        z = model.decision_function(X[k])
                        return (np.logaddexp(0., z) - y[k] * z).mean()

                    grid = [LogisticRegression(C=c, solver="lbfgs", tol=1e-9, max_iter=5000)
                            .fit(X["train"], y["train"]) for c in (.001, .01, .1, 1., 10.)]
                    if any(model.n_iter_.max() >= 5000 for model in grid):
                        raise RuntimeError("Iteration limit reached")
                    best = min(grid, key=lambda model: loss("validation", model))
                    rows.append(dict(source=src, window=window, C=best.C, events=y["train"].sum(),
                                     test_loss=loss("test", best), holdout_loss=loss("holdout", best),
                                     holdout_auc=roc_auc_score(y["holdout"], best.decision_function(X["holdout"])),
                                     holdout_brier=np.square(best.predict_proba(X["holdout"])[:, 1]
                                                             - y["holdout"]).mean()))
            if not is_sim:
                print(src, "total and unique Holdout rows", sum(map(len, holdout)), len(set.union(*holdout)),
                      "Holdout also in a Test", len(set.union(*holdout) & set.union(*test)),
                      "overlap of adjacent Train unions",
                      [len(a & b) for a, b in zip(trains, trains[1:])])
    df = pd.DataFrame(rows)
    show("Selected C counts", pd.crosstab(df.source, df.C))
    show("Training events", df.groupby("source").events.agg(["min", "median", "max"]))
    return df.drop(columns=["C", "events"]).groupby(["source", "window"]).mean()


def report_logit(sim, real, logit):
    for name, block in (("sim", sim), ("real", real)):
        h = "shift" if name == "sim" else "real"
        ref = block["path"].xs((h, 1000, "selected"), level=["horizon", "n", "mode"])
        ref = ref[logit.columns]
        control = logit.loc[ref.index]
        diff = ref - control
        if name == "sim":
            show("Mean logistic 052", control.mean().to_frame().T)
            show("Mean path-logistic 052", diff.mean().to_frame().T)
            show("Mean path-logistic 052 by world", diff.groupby(level="source").mean())
            print("sim path wins", (diff.holdout_loss < 0).sum())
        else:
            show("Mean logistic 053", control.groupby(level="source").mean())
            show("Mean path-logistic 053", diff.groupby(level="source").mean())
            show("053 path wins", (diff.holdout_loss < 0).groupby(level="source").sum().to_frame())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--controls", action="store_true")
    group.add_argument("--sim-control", action="store_true")
    group.add_argument("--export-logit", type=Path, help="Write fresh aggregate scores to a new CSV")
    args = parser.parse_args()
    m52, d52 = load(52)
    m53, d53 = load(53)
    intervals(m52, d52)
    describe(52, m52, d52)
    describe(53, m53, d53)
    if args.export_logit:
        controls(False).to_csv(args.export_logit, mode="x", lineterminator="\n", float_format="%.14g")
        return
    logit = pd.read_csv(LOGIT).set_index(["source", "window"])
    if args.controls or args.sim_control:
        computed = controls(args.sim_control)
        expected = logit[logit.index.get_level_values("source").isin(WORLDS)] if args.sim_control else logit
        pd.testing.assert_index_equal(computed.index, expected.index)
        np.testing.assert_allclose(computed, expected, atol=1e-8, rtol=0)
        print("Logistic control verified for", len(computed), "histories or windows")
    report_logit(m52, m53, logit)


if __name__ == "__main__":
    main()
