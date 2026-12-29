"""Prespecified source sensitivity and diagnostics for the external panel."""

import argparse
from itertools import product

import pandas as pd
from analysis65 import HERE, SPLIT, compare, load, matched, output, stop


def summarize(contrast, scope, group, units, splits):
    n = len(units)
    assert n
    d = units.x - units.y
    nz = int((d.abs() > 1e-12).sum())
    return {
        "other": contrast,
        "scope": scope,
        "filter": group,
        "splits": splits,
        "nonzero": nz,
        **compare(units.x, units.y),
    }


def results():
    z, methods, cap = load("openwide")
    table = pd.read_csv(HERE / "panel_stats.csv")
    active = table[table.status == "include"]
    assert set(active.task) == set(z.task)
    empirical = set(active.task) - {"climate", "madelon"}
    compressed = set(active.loc[active.sensitive == 1, "task"])
    banks = {"poland", "twbank"}
    unknown = banks | {"scania", "adgeom"}
    physics = {"miniboone"}
    sensors = {"secom", "scania"}
    f = stop(z, "cpu", cap)
    full = f[f.task.isin(empirical)]
    reference = pd.read_csv(HERE / "openwide_tasks.csv").query(
        "metric=='loss' and B==0 and rule=='cpu' and panel=='all'"
    )
    for rival, scope in product(methods[1:], ("normal", "strict")):
        y = full[full.model == rival]
        x = (
            matched(z, y, methods[0])
            if scope == "strict"
            else full[full.model == methods[0]]
        )
        cols = [*SPLIT, "timeout", "loss", "fit_ns", "fallback"]
        pairs = x[cols].merge(y[cols], on=SPLIT, validate="one_to_one")
        if scope == "strict":
            pairs = pairs.loc[~pairs.timeout_x & ~pairs.timeout_y]
            assert pairs.fit_ns_x.le(pairs.fit_ns_y).all()
        assert pairs.fallback_x.eq(pairs.fallback_y).all()
        for group, remove in [
            ("empirical", set()),
            ("bank_family", set()),
            ("no_uncertain", unknown),
            ("no_physics", physics),
            ("no_sensors", sensors),
            ("at_least_80pct", compressed),
            ("combined", compressed | unknown | physics | sensors),
            ("fitted_only", set()),
        ]:
            q = pairs[~pairs.task.isin(remove)]
            if group == "fitted_only":
                q = q[q.fallback_x.eq(0) & ~q.timeout_x & ~q.timeout_y]
            q = q[q.groupby("task").B.transform("nunique").eq(2)]
            units = (
                q.groupby(["task", "B"])[["loss_x", "loss_y"]]
                .mean()
                .groupby(level="task")
                .mean()
                .rename(columns={"loss_x": "x", "loss_y": "y"})
            )
            if units.empty:
                continue
            if group == "empirical":
                expected = reference.loc[
                    reference.other.eq(rival)
                    & reference.scope.eq(scope)
                    & reference.task.isin(empirical)
                ].set_index("task")
                pd.testing.assert_series_equal(
                    units.x - units.y,
                    expected.delta.sort_index(),
                    check_names=False,
                    atol=1e-12,
                    rtol=1e-12,
                )
            if group == "bank_family":
                units = (
                    units.rename(index=dict.fromkeys(banks, "banks"))
                    .groupby(level=0)
                    .mean()
                )
            yield summarize(rival, scope, group, units, len(q))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    output(pd.DataFrame(results()), "openwide_sensitivity", p.parse_args().check)
