"""Audit 063 budget restart data and compute target attainment without peeking."""

import argparse

import numpy as np
import pandas as pd
from bench_curve import BUDGETS, DEST, HERE, N_TRIALS, study
from bench_fit import META, RAW

NAMES = {"Light", "Cat", "Hist", "XGB", "Pair", "Joint", "PairGate"}
KEY = ["task", "model", "rounds"]


def verify():
    d = study.read(DEST)
    assert len(d) == 14 * 5 * 7 * N_TRIALS
    assert d.initial_cpu.between(0.0, 100.0).all() and d.initial_cpu.nunique() == 1
    assert d.cycle_cpu.between(0.0, 100.0).all()
    assert (
        d[["cv_seconds", "final_seconds", "raw_loss", "oof_loss", "L0"]]
        .gt(0.0)
        .all()
        .all()
    )
    assert set(d.trial) == set(range(N_TRIALS)) and set(d.rounds) == set(BUDGETS)
    assert set(d.model) == NAMES and d.task.nunique() == 14
    assert not d.duplicated([*KEY, "trial"]).any()
    assert (
        (
            d.groupby(KEY)[["raw_hash", "oof_hash", "raw_loss", "oof_loss"]].nunique()
            == 1
        )
        .all()
        .all()
    )
    assert (d.groupby("task").L0.nunique() == 1).all()
    archived = study.read(HERE.parent / "gate062" / "dev_timing.csv")
    cases = ["task", "repeat", "seed"]
    assert (
        len(
            d[cases]
            .drop_duplicates()
            .merge(archived[cases].drop_duplicates(), on=cases, validate="one_to_one")
        )
        == 14
    )
    other = d[(d.trial == 0) & (d["rounds"] == 128)].copy()
    main = study.read(HERE / "real.csv")
    joined = other.merge(main, on=[*META, "model"], validate="one_to_one")
    assert len(joined) == 42
    np.testing.assert_allclose(
        joined.raw_loss_x, joined.raw_loss_y, rtol=0.0, atol=2.0e-12
    )
    verify_fit = study.read(RAW).query("model in ('XGBCV','HistCV')").copy()
    verify_fit.model = verify_fit.model.str.replace("CV", "", regex=False)
    fixed = other.merge(verify_fit, on=[*META, "model"], validate="one_to_one")
    assert len(fixed) == 28
    np.testing.assert_allclose(fixed.oof_loss, fixed.oof0, rtol=0.0, atol=1.0e-12)
    best = fixed.choice == 0
    assert (fixed.raw_hash_x[best] == fixed.raw_hash_y[best]).all()
    return d


def metrics(data):
    return data.groupby(KEY, as_index=False)[
        ["L0", "oof_loss", "raw_loss", "cv_seconds", "final_seconds"]
    ].median()


def targets(data):
    records = []
    for reference in ("Light", "Cat"):
        for task, g in data.groupby("task"):
            l0 = g.L0.iloc[0]
            lstar = g[(g.model == reference) & (g["rounds"] == 128)].oof_loss.item()
            available = lstar < l0
            goal = l0 - 0.99 * (l0 - lstar) if available else np.nan
            for name, z in g.groupby("model"):
                z = z.sort_values("rounds")
                assert list(z["rounds"]) == list(BUDGETS)
                # Select on OOF values alone. Outside-test loss enters only after j is fixed.
                hits = (
                    np.flatnonzero(z.oof_loss.to_numpy() <= goal) if available else []
                )
                solved = len(hits) > 0
                j = hits[0] if solved else len(z) - 1
                chosen = z.iloc[j]
                terminal = z.iloc[-1]
                cumulative = z.cv_seconds.iloc[: j + 1].sum() + chosen.final_seconds
                records.append(
                    {
                        "reference": reference,
                        "task": task,
                        "model": name,
                        "L0": l0,
                        "Lstar": lstar,
                        "defined": available,
                        "T": goal,
                        "hit": solved,
                        "rounds": int(chosen["rounds"]),
                        "oof_loss": chosen.oof_loss,
                        "raw_loss": chosen.raw_loss,
                        "restart_seconds": cumulative,
                        "ttq": cumulative if solved else np.nan,
                        "hit_seconds": (chosen.cv_seconds + chosen.final_seconds)
                        if solved
                        else np.nan,
                        "terminal_seconds": terminal.cv_seconds
                        + terminal.final_seconds,
                        "terminal_raw": terminal.raw_loss,
                    }
                )
    return pd.DataFrame(records)


def summarize(table):
    rows = []
    for (ref, name), g in table.groupby(["reference", "model"]):
        r = table[(table.reference == ref) & (table.model == ref)].set_index("task")
        v = g.set_index("task")
        ok = v.defined
        hit = v.hit
        assert (r.hit == ok).all()
        delta = v.raw_loss - r.raw_loss
        rows.append(
            {
                "reference": ref,
                "model": name,
                "n": len(v),
                "defined": int(ok.sum()),
                "hits": int(hit.sum()),
                "missed": int((ok & ~hit).sum()),
                "median_rounds": v["rounds"][hit].median(),
                "median_ttq": v.ttq[hit].median(),
                "speed_when_hit": (r.ttq[hit] / v.ttq[hit]).median(),
                "mean_delta_hit": delta[hit].mean(),
                "mean_raw_hit": v.raw_loss[hit].mean(),
                "policy_seconds": v.restart_seconds.median(),
                "policy_loss": v.raw_loss.mean(),
                "policy_delta": delta.mean(),
                "policy_speed": (r.restart_seconds / v.restart_seconds).median(),
                "terminal_seconds": v.terminal_seconds.median(),
                "terminal_loss": v.terminal_raw.mean(),
            }
        )
    return pd.DataFrame(rows)


def main(check):
    data = verify()
    cycles = data.drop_duplicates(["task", "trial"])
    print(
        "CPU initial",
        data.initial_cpu.iloc[0],
        "median",
        cycles.cycle_cpu.median(),
        "max",
        cycles.cycle_cpu.max(),
    )
    print(
        "above 20%",
        cycles.loc[cycles.cycle_cpu >= 20, ["task", "trial", "cycle_cpu"]].to_dict(
            "records"
        ),
    )
    table = targets(metrics(data))
    summary = summarize(table)
    print(summary.round(6).to_string(index=False))
    sensitivity = []
    for label, idx in (
        ("lower", cycles.groupby("task").cycle_cpu.idxmin()),
        ("higher", cycles.groupby("task").cycle_cpu.idxmax()),
    ):
        runs = cycles.loc[idx, ["task", "trial", "cycle_cpu"]]
        one = data.merge(
            runs[["task", "trial"]], on=["task", "trial"], validate="many_to_one"
        )
        temp = summarize(targets(metrics(one)))
        assert (summary.hits == temp.hits).all()
        sensitivity.append(
            temp.assign(load_band=label, median_cpu=runs.cycle_cpu.median())
        )
    reduced = data[data.cycle_cpu < 20.0]
    if len(reduced) < len(data) and reduced.task.nunique() == 14:
        alt = summarize(targets(metrics(reduced)))
        assert (summary.hits == alt.hits).all()
        print(
            "Restricted timing",
            alt[["reference", "model", "policy_seconds", "speed_when_hit"]]
            .round(5)
            .to_string(index=False),
        )
    for name, frame in (
        ("bench_target_cases", table),
        ("bench_targets", summary),
        ("bench_sensitivity", pd.concat(sensitivity, ignore_index=True)),
    ):
        filename = HERE / (name + ".csv")
        if check:
            pd.testing.assert_frame_equal(
                study.read(filename),
                frame,
                check_dtype=False,
                check_exact=False,
                atol=1.0e-11,
                rtol=1.0e-10,
            )
        else:
            frame.to_csv(
                filename, index=False, float_format="%.17g", lineterminator="\n"
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
