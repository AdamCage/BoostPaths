"""067. Exploratory contrast of fresh versus repeated paths in 066 pilot data."""

import argparse
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "signal066"))
import numpy as np
import pandas as pd
from data66 import OUT, location
from gain66 import path
from scale66 import KEY, read, risk
from scipy.special import expit
from threadpoolctl import threadpool_limits

from boostpaths.signalpair import baseline, calibration

PRIMARY = "local_i_1_4"
BASELINES = ["Signal", "Fresh", "Off", "Local", "Always"]
SETTINGS = list(product(["local", "always"], ["i", "ai"], [1, 0.5], [4, 16]))
LOSSES = [
    "loss",
    "signal",
    "fresh",
    "off",
    "active",
    "weight",
    "permit",
    "used",
    "count",
    "changed",
    "changed_signal",
    "added",
]


def rule(y, z, d, tau, reg):
    v = 0.25 * (d @ d)
    u = d @ (y - expit(z))
    return min(1.0, max(0.0, (u - tau * np.sqrt(v)) / (v + reg)))


def logit(matrix, w, step, rho, pair=None):
    gate = matrix[:, [2, 4]] @ [1 - rho, rho]
    z = gate * w[0] + matrix[:, 5] * w[1] + w[2]
    if pair is not None:
        z += pair @ step - gate * step[0]
    return z


def route(approved, agreement):
    if approved:
        return "add_local_ai_0.5_4"
    return "always_ai_0.5_16" if agreement >= 1 else "Fresh"


def one(key):
    y, yt, cv, full, counts, fb = read(key)
    with (
        np.load(path(key), allow_pickle=False) as data,
        np.load(location(key), allow_pickle=False) as original,
    ):
        assert data["seed"] == original["seed"]
        sg = data["pred"][:, :2]
        sc = data["counts"][0, 1]
        allowed = data["counts"][0, 0] > 0
    w, step, agreement, rho, _ = calibration(y, cv[:, [2, 4, 5, 10, 11]])
    active = bool(max(step) > 0)
    if fb:
        assert not active and np.all(full == 0.0)
        w[2] = baseline(y)
    cf = cv[:, 6:8]
    ff = full[:, 6:8]
    z = logit(cv, w, step, rho, cf)
    off = logit(full, w, step, rho)
    fresh = logit(full, w, step, rho, ff)
    signal = logit(full, w, step, rho, sg)
    assert np.isfinite(signal).all()
    loss = [risk(yt, m) for m in (signal, fresh, off)]

    def output(label, q, a, b, p, count, added=0):
        return [
            *key,
            label,
            risk(yt, q),
            *loss,
            int(a),
            b,
            int(p),
            int(count > 0),
            int(count),
            int(np.max(abs(q - fresh)) > 1e-12),
            int(np.max(abs(q - signal)) > 1e-12),
            int(added),
            route(allowed, agreement),
        ]

    yield output("Signal", signal, active, 0.0, 0, active * sc)
    yield output("Fresh", fresh, active, 0.0, 0, 0)
    yield output("Off", off, False, 0.0, 0, 0)
    for k, j, name in [(2, 10, "Local"), (1, 8, "Always")]:
        yield output(
            name,
            logit(full, w, step, rho, full[:, j : j + 2]),
            active,
            0.0,
            0,
            active * counts[k, 1],
        )
    for name, part, tau, reg in SETTINGS:
        j, k = (10, 2) if name == "local" else (8, 1)
        cols = [float(part == "ai"), 1.0]
        direction = (cv[:, j : j + 2] - cf) @ cols
        weight = rule(y, z, direction, tau, reg)
        delta = weight * ((full[:, j : j + 2] - ff) @ cols)
        label = f"{name}_{part}_{tau}_{reg}"
        plus = int(np.max(abs(delta)) > 1e-12)
        count = counts[k, 1] * (weight > 0)
        if count == 0:
            assert not plus
        yield output(
            label, fresh + delta, active or weight > 0, weight, weight > 0, count, plus
        )
        yield output(
            "add_" + label,
            signal + delta,
            active or weight > 0,
            weight,
            weight > 0,
            count + sc * active,
            plus,
        )


def keys():
    rows = []
    for f in sorted((OUT / "pilot").glob("*.npz")):
        panel, rest = f.stem.split("_", 1)
        task, r, b = rest.rsplit("_", 2)
        assert panel in ("sim", "dev", "new", "external")
        assert int(b) in (64, 128)
        assert 9000 <= int(r) < 9040 if panel == "sim" else 0 <= int(r) < 4
        rows.append((panel, task, int(r), int(b)))
    assert len(rows) == 1016
    return rows


def verify(data):
    for tag in ("pilot", "synthetic"):
        source = pd.read_csv(RESEARCH / "signal066" / f"refine_{tag}.csv.gz")
        truth = source.query("hi==1.125 and mode==3")
        for model, ref in zip(
            BASELINES, ["g2", "fresh", "fresh", "local", "always"], strict=True
        ):
            old = truth.query("policy==@ref").set_index(KEY)
            new = data.query("model==@model").set_index(KEY).loc[old.index]
            np.testing.assert_allclose(
                new.loss, old.base if model == "Off" else old.loss, rtol=0, atol=3e-10
            )
            if model != "Off":
                np.testing.assert_array_equal(new["count"], old["count"])
    assert data.groupby(KEY).size().eq(len(BASELINES) + 2 * len(SETTINGS) + 1).all()
    pd.testing.assert_frame_equal(
        data[data.model == "Route"].set_index(KEY)[LOSSES].sort_index(),
        data[data.model == data.branch].set_index(KEY)[LOSSES].sort_index(),
    )
    assert not data.duplicated([*KEY, "model"]).any()


def summary(data):
    pilot = data[data.panel != "sim"]
    synthetic = data[data.panel == "sim"]
    assert pilot.task.nunique() == 67 and synthetic.repeat.nunique() == 40
    out = []
    for g, v in [
        ("pilot", pilot),
        ("three", synthetic[synthetic.task.isin(["xor", "switch", "shift"])]),
        *synthetic.groupby("task"),
    ]:
        idx = "task" if g == "pilot" else "repeat"
        for b, s in [(0, v), *v.groupby("B")]:
            units = s.groupby([idx, "model"])[LOSSES].mean()
            avg = units.groupby("model").mean()
            diff = (units.loss - units.signal).unstack("model")
            n = len(diff)
            avg["n"] = n
            avg["diff"] = diff.mean()
            avg["diff_fresh"] = avg.loss - avg.fresh
            avg["diff_off"] = avg.loss - avg.off
            avg["wins"] = (diff < -1e-12).sum()
            avg["ties"] = (diff.abs() <= 1e-12).sum()
            avg["loo_high"] = ((diff.sum() - diff) / (n - 1)).max()
            avg["se"] = diff.std() / np.sqrt(n)
            avg["splits"] = len(s) // len(avg)
            out.append(avg.reset_index().assign(group=g, B=b))
    return pd.concat(out, ignore_index=True)


def save(d, f, check):
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(f), d, check_dtype=False, atol=2e-10, rtol=1e-10
        )
    else:
        d.to_csv(
            f,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0} if f.suffix == ".gz" else None,
        )


def run(check, aggregate):
    dest = HERE / "replay_rows.csv.gz"
    if aggregate:
        rows = pd.read_csv(dest)
    else:
        rows = pd.DataFrame(
            [r for k in keys() for r in one(k)],
            columns=[*KEY, "model", *LOSSES, "branch"],
        )
        rows = pd.concat(
            [rows, rows[rows.model == rows.branch].assign(model="Route")],
            ignore_index=True,
        )
        save(rows, dest, check)
    verify(rows)
    stats = summary(rows)
    save(stats, HERE / "replay_summary.csv", check or aggregate)
    print("verified", len(rows), "rows", len(stats), "summaries")
    show = BASELINES + [PRIMARY]
    print(
        stats[stats.group.eq("pilot") & stats.B.eq(0) & stats.model.isin(show)][
            ["model", "loss", "diff", "active", "used", "changed"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    opts = parser.parse_args()
    with threadpool_limits(1):
        run(opts.check, opts.aggregate)
