"""Descriptive binary rule, explicitly separated from primary comparisons."""

import argparse

import numpy as np
import pandas as pd
from analysis69 import HERE, compare, output
from budget69 import KEYS, digest, fit
from control69 import cases
from sim69 import KEYS as SIM_KEYS


def training():
    t = pd.read_csv(HERE / "pilot_rows.csv").query("search=='path'")
    return t.rename(
        columns={
            "score": "S",
            "radius": "V",
            "force": "Force",
            "off": "Off",
            "soft": "Probe",
        }
    )


def decide(z, c, m):
    return z.candidate.eq(1) & z.support.ge(m) & (z.S > c * np.sqrt(z.V))


def grid():
    p = training()
    g = p.groupby("law")
    base = g[["Off", "Force"]].mean().min(axis=1)
    for c in np.arange(1.0, 4.01, 0.25):
        for m in range(4):
            choose = decide(p, c, m)
            ll = p.Force.where(choose, p.Off).groupby(p.law).mean()
            regret = ll - base
            deltas = ll - g.Off.mean()
            excess = deltas[["noise", "main", "real"]].max() - 0.0005
            yield {
                "c": c,
                "m": m,
                "excess": max(0.0, excess),
                "worst": regret.max(),
                "average": regret.mean(),
                "active": choose.sum(),
                **deltas.to_dict(),
            }


def first(tag):
    sim = tag == "sim"
    keys = SIM_KEYS if sim else KEYS
    z = pd.read_csv(HERE / (tag + "_curve.csv.gz"))
    f = (
        z[(z.step == 1) | ((z.step == 0) & (z.fallback == 1))]
        if not sim
        else z[z.step == 1]
    )
    sub = f[f.model.isin(["Probe", "Off", "Force"])]
    q = sub.pivot(index=keys, columns="model", values="loss")
    assert q.notna().all().all()
    cols = ["S", "V", "candidate", "support"] if not sim else ["digest"]
    a = sub[sub.model == "Probe"].set_index(keys)[cols]
    out = q.join(a).reset_index()
    if not sim:
        out["law"] = "real"
    return out


def recover(sim):
    index = sim.set_index(SIM_KEYS)
    for job in cases(690203, 1):
        key = job[:5]
        x, y, test, _, folds, seed = job[-1]
        model = fit("Probe", x, y, folds, seed)
        assert digest(model.decision_function(test)) == index.loc[key, "digest"]
        d = model.decision_
        yield {
            **dict(zip(SIM_KEYS, key, strict=True)),
            "S": sum(d.scores),
            "V": sum(d.radii),
            "support": d.support,
            "candidate": int(d.pair is not None),
            "digest": index.loc[key, "digest"],
        }


def report(name, z, c, m):
    f = z.copy()
    f["chosen"] = decide(f, c, m)
    f["Binary"] = f.Force.where(f.chosen, f.Off)
    for law, g in [("all", f), *f.groupby("law" if name != "transfer" else "cohort")]:
        for b in (0, 64, 128):
            h = g if not b else g[g.B == b]
            q = h.groupby("task")[["Binary", "Off", "Force", "Probe"]].mean()
            for other in ("Off", "Force", "Probe"):
                yield {
                    "panel": name,
                    "law": law,
                    "B": b,
                    "other": other,
                    "splits": len(h),
                    "active": h.chosen.sum(),
                    "helped": (h.Binary < h.Off - 1.0e-12).sum(),
                    "costly": (h.Binary > h.Off + 0.01).sum(),
                    "large_gain": (h.Binary < h.Off - 0.01).sum(),
                    **compare(q.Binary, q[other]),
                }


def main(check, rebuild):
    tab = (
        pd.DataFrame(grid())
        .sort_values(
            ["excess", "worst", "average", "c", "m"],
            ascending=[True, True, True, False, False],
        )
        .reset_index(drop=True)
    )
    output(tab, "binary_grid", check)
    c, m = float(tab.c.iloc[0]), int(tab.m.iloc[0])
    print("choice", c, m, flush=True)
    ctrl = pd.read_csv(HERE / "control_rows.csv").rename(
        columns={"score": "S", "matched": "support"}
    )
    trial = first("transfer")
    trial["cohort"] = np.where(trial.panel == "late68", "late46", "prior52")
    sim = first("sim")
    if check and not rebuild:
        meta = pd.read_csv(HERE / "binary_meta.csv")
    else:
        meta = pd.DataFrame(recover(sim))
        output(meta, "binary_meta", check)
    sim = sim.merge(meta, on=[*SIM_KEYS, "digest"], validate="one_to_one")
    assert len(sim) == 360 and len(trial) == 588
    rows = []
    for name, z in [("control", ctrl), ("transfer", trial), ("sim", sim)]:
        rows.extend(report(name, z, c, m))
    output(pd.DataFrame(rows), "binary_summary", check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--rebuild", action="store_true")
    args = cli.parse_args()
    main(args.check, args.rebuild)
