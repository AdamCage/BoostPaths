"""Verify the frozen paired 070 design and recompute all descriptive summaries."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
KEY = ["task", "law", "repeat", "balanced", "B"]
POLICIES = ["A1", "N1", "A3", "N3", "A1s", "N1s", "A3s", "N3s"]
PRIMARY = [("N1", "A1"), ("N3", "A3"), ("N3s", "A1")]
OTHER = [
    ("N1s", "A1s"),
    ("N3s", "A3s"),
    ("A3", "A1"),
    ("N3", "N1"),
    ("A3s", "A1s"),
    ("N3s", "N1s"),
    ("A1s", "A1"),
    ("N1s", "N1"),
    ("A3s", "A3"),
    ("N3s", "N3"),
]
INTERACTIONS = ["weak", "strong", "mixed"]


def read(stage):
    f = pd.read_csv(HERE / f"nested_{stage}.csv.gz")
    assert not f.duplicated(KEY).any() and not f.isna().any().any()
    assert set(f.B) == {64, 128} and f.held.gt(0).all() and f.p.gt(0).all()
    assert f.groupby(["task", "repeat"]).seed.nunique().eq(1).all()
    if stage == "real":
        assert len(f) == 402 and f.task.nunique() == 67
        assert (
            set(f.balanced) == {-1}
            and set(f.law) == {"real"}
            and set(f.repeat) == {0, 1, 2}
        )
        for z in f.itertuples():
            key = int.from_bytes(z.task.encode(), "little")
            r = np.random.default_rng([700301, key, z.repeat])
            r.permutation(128 + z.held)
            assert int(r.integers(1 << 30)) == z.seed
    else:
        assert len(f) == 720 and f.task.nunique() == 18
        assert set(f.balanced) == {0, 1} and set(f.repeat) == {0, 1}
        assert set(f.law) == {"noise", "main", *INTERACTIONS}
        for z in f.itertuples():
            key = int.from_bytes(z.task.encode(), "little")
            seed = np.random.default_rng([69, 3, 700302, z.repeat, key]).integers(
                1 << 30
            )
            assert seed == z.seed
    assert f.hit.le(f.candidate).all()
    assert f.loc[~f.law.isin(INTERACTIONS), "hit"].eq(0).all()
    assert f.checked.eq(f.fallback.eq(0) & f.B.eq(64) & f.repeat.eq(0)).all()
    assert f.filter(regex="_cpu$|_wall$").ge(0).all().all()
    assert f.filter(regex="^support|^inner_fallback").isin([0, 1, 2, 3]).all().all()
    assert (
        f.loc[f.candidate.eq(0), ["support0", "support1", "support2"]].eq(0).all().all()
    )
    assert f.filter(regex="^radius|^ref_mse").ge(0).all().all()
    for name in POLICIES:
        k = int(name[1])
        s = f[["s" + name[0].lower() + str(i) for i in range(k)]].mean(axis=1)
        v = f[["radius" + str(i) for i in range(k)]].mean(axis=1)
        support = f[["support" + str(i) for i in range(k)]].sum(axis=1)
        gate = f.candidate.eq(1)
        if name.endswith("s"):
            gate &= support.ge(2 * k)
        expected = ((s - np.sqrt(v)) / (4 + v)).clip(0, 1).where(gate, 0.0)
        np.testing.assert_allclose(f[name + "_w"], expected, rtol=0, atol=1e-12)
        off = f[name + "_w"].eq(0)
        np.testing.assert_array_equal(f.loc[off, name], f.loc[off, "off"])
        if name.endswith("s"):
            np.testing.assert_array_equal(f.loc[~off, name], f.loc[~off, name[:2]])
        assert np.isfinite(f[name]).all() and f[name].ge(0).all()
    # Every variant uses the same held-out base and scalar direction.
    # Convexity of logistic loss bounds intermediate points by the chord.
    names = ["off", *POLICIES]
    w = np.column_stack([np.zeros(len(f)), *[f[a + "_w"] for a in POLICIES]])
    y = f[names].to_numpy()
    idx = np.argsort(w, axis=1)
    w = np.take_along_axis(w, idx, axis=1)
    y = np.take_along_axis(y, idx, axis=1)
    dw, dy = np.diff(w, axis=1), np.diff(y, axis=1)
    assert np.abs(dy[dw == 0]).max(initial=0) < 1e-12
    for wi, yi in zip(w, y, strict=True):
        _, use = np.unique(wi, return_index=True)
        a, b = np.diff(wi[use]), np.diff(yi[use])
        assert (a[:-1] * b[1:] - a[1:] * b[:-1] >= -1e-12).all()
    f["off_w"] = 0.0
    return f


def summarize(x):
    delta = x.to_numpy()
    mean = delta.mean()
    half = student.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
    return {
        "n": len(delta),
        "delta": mean,
        "lo": mean - half,
        "hi": mean + half,
        "wins": (delta < -1e-12).sum(),
        "ties": (np.abs(delta) <= 1e-12).sum(),
        "losses": (delta > 1e-12).sum(),
        "loo_min": (delta.sum() - delta.max()) / (len(delta) - 1),
        "loo_max": (delta.sum() - delta.min()) / (len(delta) - 1),
    }


def splits(frame):
    for law in ["real", "interaction", *INTERACTIONS, "main", "noise"]:
        part = frame[
            frame.law.isin(INTERACTIONS) if law == "interaction" else frame.law.eq(law)
        ]
        for b in (0, 64, 128):
            selected = part if b == 0 else part[part.B == b]
            for design in (
                ["both", "natural", "balanced"] if law != "real" else ["original"]
            ):
                block = selected
                if design in ("natural", "balanced"):
                    block = selected[selected.balanced.eq(int(design == "balanced"))]
                yield {"law": law, "B": b, "design": design, "cases": len(block)}, block


def contrasts(keys, part):
    means = part.groupby("task")[["off", *POLICIES]].mean()
    assert part.groupby("task").size().nunique() == 1
    for a, b in PRIMARY + OTHER + [(name, "off") for name in POLICIES]:
        act = part[a + "_w"] > 0
        ctrl = part[b + "_w"] > 0
        yield {
            **keys,
            "model": a,
            "other": b,
            "primary": int((a, b) in PRIMARY),
            "left": means[a].mean(),
            "right": means[b].mean(),
            **summarize(means[a] - means[b]),
            "on": act.sum(),
            "joint": (act & ctrl).sum(),
            "added": (act & ~ctrl).sum(),
            "dropped": (~act & ctrl).sum(),
            "weight_changed": (np.abs(part[a + "_w"] - part[b + "_w"]) > 1e-12).sum(),
            "case_wins": (part[a] < part[b] - 1e-12).sum(),
            "case_losses": (part[a] > part[b] + 1e-12).sum(),
            "correct": (act & part.hit.eq(1)).sum(),
            "mean_weight": part[a + "_w"].mean(),
        }


def ref_stats(keys, data):
    q = data[data.fallback == 0]
    for k in (1, 3):

        def aggregate(label, k=k):
            return q[[label + str(i) for i in range(k)]].mean(axis=1)

        a = aggregate("proxy_loss")
        n = aggregate("nested_loss")
        yield {
            **keys,
            "triples": k,
            "trained": len(q),
            "verified": q.checked.sum(),
            "proxy": a.mean(),
            "nested": n.mean(),
            "mean_change": (n - a).mean(),
            "rms_change": np.sqrt(aggregate("ref_mse").mean()),
            "candidate": q.candidate.sum(),
            "hits": q.hit.sum(),
            "supported": aggregate("support").ge(2).sum(),
            "inner_constant": round(aggregate("inner_fallback").sum() * k),
            "inner_fits": 3 * len(q) * k,
            "wrap": round(aggregate("wrap").sum() * k),
        }


def attribution(keys, data):
    """Post hoc decomposition of the paired effect, keeping the full denominator."""
    for a, b in [*PRIMARY, ("A3", "A1"), ("N3", "N1"), ("N3s", "N3")]:
        first, second = data[a + "_w"].gt(0), data[b + "_w"].gt(0)
        delta = data[a] - data[b]
        total = 0.0
        for reason, selected in (
            ("weight", first & second),
            ("added", first & ~second),
            ("dropped", ~first & second),
        ):
            by_task = delta.where(selected, 0.0).groupby(data.task).mean()
            total += by_task.mean()
            yield {
                **keys,
                "model": a,
                "other": b,
                "reason": reason,
                "count": selected.sum(),
                "true_count": (selected & data.hit.eq(1)).sum(),
                "true_contribution": delta.where(selected & data.hit.eq(1), 0.0).mean()
                if keys["law"] in ["interaction", *INTERACTIONS]
                else np.nan,
                **summarize(by_task),
            }
        assert abs(total - delta.mean()) < 1.0e-12


def timing(stage, data):
    for b in (0, 64, 128):
        q = data[data.fallback == 0]
        if b:
            q = q[q.B == b]
        for clock in ("cpu", "wall"):
            for name in POLICIES[:4]:
                k = int(name[1])
                ref = "proxy" if name[0] == "A" else "nested"
                # Base OOF columns for A1 are already part of the shared Off.
                selection = sum(q[f"nominate{i}_{clock}"] for i in range(k))
                reference = sum(q[f"{ref}{i}_{clock}"] for i in range(k))
                shared = q["base_" + clock] + q["final_" + clock]
                total = shared + selection + reference
                yield {
                    "source": stage,
                    "B": b,
                    "cases": len(q),
                    "clock": clock,
                    "model": name,
                    "base_ms": q["base_" + clock].mean() / 1e6,
                    "final_ms": q["final_" + clock].mean() / 1e6,
                    "nomination_ms": selection.mean() / 1e6,
                    "reference_ms": reference.mean() / 1e6,
                    "total_ms": total.mean() / 1e6,
                    "total_s": total.sum() / 1e9,
                }


def collect():
    real, injected = read("real"), read("injected")
    pooled = pd.concat([real, injected], ignore_index=True)
    metadata = list(splits(pooled))
    return {
        "effects": pd.DataFrame([r for k, q in metadata for r in contrasts(k, q)]),
        "references": pd.DataFrame([r for k, q in metadata for r in ref_stats(k, q)]),
        "timing": pd.DataFrame([*timing("real", real), *timing("injected", injected)]),
        "attribution": pd.DataFrame(
            [r for k, q in metadata if k["B"] == 0 for r in attribution(k, q)]
        ),
    }


def verify(check):
    for name, table in collect().items():
        path = HERE / ("nested_" + name + ".csv")
        if not check:
            table.to_csv(path, mode="x", index=False)
        pd.testing.assert_frame_equal(
            pd.read_csv(path), table, check_dtype=False, atol=1e-12, rtol=1e-12
        )
        print(name, len(table))
        if name == "effects":
            view = table[
                (table.B == 0)
                & table.design.isin(("both", "original"))
                & table.law.isin(("real", "interaction"))
            ]
            print(
                view[
                    [
                        "law",
                        "model",
                        "other",
                        "delta",
                        "lo",
                        "hi",
                        "on",
                        "correct",
                        "added",
                        "dropped",
                    ]
                ]
                .round(7)
                .to_string(index=False)
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    verify(cli.parse_args().check)
