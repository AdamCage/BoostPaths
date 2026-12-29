"""Verify the frozen pilot aggregates and reconstruct the paired fold diagnostics."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
MODELS = ("Probe", "Off", "Gate", "CatWide")
KEY = ["task", "repeat", "B"]
SCHEMES = ("fixed", "varied")
EPS = 1e-12


def load():
    raw = pd.read_csv(HERE / "fold_cases.csv.gz")
    assert len(raw) == 402 * 5 and raw.task.nunique() == 67
    assert set(raw.model) == {*MODELS, "Adjustment"}
    assert set(raw.B) == {64, 128} and set(raw.repeat) == {0, 1, 2}
    assert not raw.duplicated([*KEY, "model"]).any()
    assert raw.groupby(KEY).size().eq(5).all()
    assert raw.groupby(["task", "model"]).size().eq(6).all()
    assert raw.groupby(KEY)[["seed", "fallback", "held"]].nunique().eq(1).all().all()
    assert raw.groupby(["task", "repeat"]).seed.nunique().eq(1).all()
    assert raw.held.gt(0).all()
    models = raw[raw.model != "Adjustment"]
    probe = raw[raw.model == "Probe"]
    for r in probe.itertuples():
        key = int.from_bytes(r.task.encode("utf8"), "little")
        rng = np.random.default_rng([690501, key, r.repeat])
        rng.permutation(r.held + 128)
        assert int(rng.integers(1 << 30)) == r.seed
    for s in SCHEMES:
        assert raw[s + "_variance"].ge(0).all()
        assert raw[s + "_energy"].ge(0).all()
        assert models[s + "_gap"].ge(-EPS).all()
        # Logistic curvature <= 1/4, four logits, sample variance divisor 3.
        assert (models[s + "_gap"] <= (3 / 32) * models[s + "_variance"] + EPS).all()
        np.testing.assert_allclose(
            models[s + "_gap"], models[s + "_members"] - models[s + "_loss"], atol=EPS
        )
        assert probe[s + "_mask"].between(0, 15).all()
        assert probe[s + "_weight"].between(0, 1).all()
        assert probe[s + "_mask"].gt(0).eq(probe[s + "_weight"].gt(0)).all()
    assert models.fixed_single.eq(models.varied_single).all()
    assert (
        (models.fixed_loss - models.varied_loss).abs()
        <= np.sqrt(2 * models.ensemble_shift) + EPS
    ).all()
    assert (raw.ensemble_shift <= 9 * raw.member_shift / 16 + EPS).all()
    assert raw[raw.fallback == 1].member_shift.eq(0).all()
    assert (
        probe.fixed_mask.astype(int)
        .mod(2)
        .eq(probe.varied_mask.astype(int).mod(2))
        .all()
    )
    tables = {
        m: raw[raw.model == m].set_index(KEY).sort_index() for m in raw.model.unique()
    }
    for field in (
        "member_shift",
        "ensemble_shift",
        "fixed_energy",
        "varied_energy",
        "fixed_variance",
        "varied_variance",
    ):
        # Probe = Off + Adjustment also holds for centered logits and shifts.
        a, b, d = [np.sqrt(tables[m][field]) for m in ("Probe", "Off", "Adjustment")]
        assert ((a - b).abs() <= d + EPS).all() and (d <= a + b + EPS).all()
    for s in SCHEMES:
        off = tables["Probe"][s + "_mask"] == 0
        assert tables["Adjustment"].loc[off, s + "_energy"].eq(0).all()
        assert (
            tables["Probe"]
            .loc[off, s + "_loss"]
            .eq(tables["Off"].loc[off, s + "_loss"])
            .all()
        )
    return tables


def mean(v):
    return float(v.groupby(level="task").mean().mean())


def contrast(change):
    per_task = change.groupby(level="task").mean()
    width = student.ppf(0.975, len(per_task) - 1) * per_task.sem()
    value = per_task.mean()
    assert len(per_task) == 67
    return {
        "estimate": value,
        "lo": value - width,
        "hi": value + width,
        "median": per_task.median(),
        "wins": (per_task < -EPS).sum(),
        "ties": (per_task.abs() <= EPS).sum(),
        "losses": (per_task > EPS).sum(),
        "min": per_task.min(),
        "max": per_task.max(),
    }


def effects(frames):
    for name in MODELS:
        q = frames[name]
        diff = q.varied_loss - q.fixed_loss
        np.testing.assert_allclose(
            diff,
            q.varied_members - q.fixed_members - q.varied_gap + q.fixed_gap,
            atol=EPS,
        )
        yield {"effect": f"{name}: varied - fixed", **contrast(diff)}
    p = frames["Probe"]
    for control in MODELS[1:]:
        c = frames[control]
        for s in SCHEMES:
            yield {
                "effect": f"{s}: Probe - {control}",
                **contrast(p[s + "_loss"] - c[s + "_loss"]),
            }
        yield {
            "effect": f"change in Probe - {control}",
            **contrast((p.varied_loss - c.varied_loss) - (p.fixed_loss - c.fixed_loss)),
        }


def precision(name, q):
    v0, v1 = mean(q.fixed_variance), mean(q.varied_variance)
    saving = contrast(0.75 * (q.varied_variance - q.fixed_variance))
    m, e = mean(q.member_shift), mean(q.ensemble_shift)
    ratio = e / m if m else np.nan
    record = {
        "model": name,
        "member_shift": m,
        "ensemble_shift": e,
        "ratio": ratio,
        "shift_reduction": 1 - ratio,
        "fixed_variance": v0,
        "varied_variance": v1,
        "fixed_variance_saved": 0.75 * v0,
        "varied_variance_saved": 0.75 * v1,
        "shared_fold_component": v1 - v0,
        "extra_variance_saved": 0.75 * (v1 - v0),
        "saving_lo": saving["lo"],
        "saving_hi": saving["hi"],
        "fixed_rms": np.sqrt(mean(q.fixed_energy)),
        "varied_rms": np.sqrt(mean(q.varied_energy)),
    }
    if name != "Adjustment":
        record.update(
            {
                "first": mean(q.fixed_single),
                "fixed_loss": mean(q.fixed_loss),
                "varied_loss": mean(q.varied_loss),
                "fixed_members": mean(q.fixed_members),
                "varied_members": mean(q.varied_members),
                "fixed_gap": mean(q.fixed_gap),
                "varied_gap": mean(q.varied_gap),
                "gap_change": mean(q.varied_gap - q.fixed_gap),
                "members_change": mean(q.varied_members - q.fixed_members),
            }
        )
    return record


def agreement(q):
    q = q.loc[q.fallback == 0]
    masks = [q[s + "_mask"].to_numpy(dtype=int) for s in SCHEMES]
    groups = [((m[:, None] >> np.arange(4)) & 1).astype(bool) for m in masks]
    for i, scenario in enumerate((*SCHEMES, "same_seed")):
        row = {"comparison": scenario, "cases": len(q)}
        if i < 2:
            bits = groups[i]
            pairs = np.array(list(combinations(range(4), 2)))
            left, right = bits[:, pairs[:, 0]], bits[:, pairs[:, 1]]
            count = bits.sum(1)
            row.update(
                {
                    "yes": bits.sum(),
                    "votes": bits.size,
                    "rate": bits.mean(),
                    "all_off": (count == 0).sum(),
                    "all_on": (count == 4).sum(),
                    "one": (count == 1).sum(),
                    "two": (count == 2).sum(),
                    "three": (count == 3).sum(),
                    "unanimous": np.mean((count == 0) | (count == 4)),
                    "weight": q[scenario + "_weight"].mean(),
                }
            )
            assert (left != right).sum() == np.sum(count * (4 - count))
        else:
            left, right = groups[0][:, 1:], groups[1][:, 1:]
            assert (left != right).sum() == sum(
                int(a ^ b).bit_count() for a, b in zip(*masks, strict=True)
            )
        both = (left & right).sum()
        either = (left | right).sum()
        yield {
            **row,
            "pairs": left.size,
            "both_yes": both,
            "both_no": left.size - either,
            "yes_no": (left & ~right).sum(),
            "no_yes": (~left & right).sum(),
            "equal": (left == right).mean(),
            "jaccard": both / either if either else np.nan,
        }


def impact(frames):
    probe, off, adj = [frames[m] for m in ("Probe", "Off", "Adjustment")]
    keep = probe.fallback.eq(0)
    for s in SCHEMES:
        dist = probe[s + "_loss"] - off[s + "_loss"]
        acts = probe[s + "_mask"].astype(int).map(int.bit_count)
        for tag, select in [
            ("all", keep),
            ("any", acts.gt(0)),
            ("one", acts.eq(1)),
            ("several", acts.gt(1)),
        ]:
            r = dist[select]
            yield {
                "mode": s,
                "scope": tag,
                "splits": len(r),
                "changed": (adj.loc[select, s + "_energy"] > 1e-24).sum(),
                "wins": (r < -EPS).sum(),
                "ties": (r.abs() <= EPS).sum(),
                "losses": (r > EPS).sum(),
                "split_mean": r.mean(),
                "contribution": mean(dist.where(select, 0.0)),
            }
    effect = (probe.varied_loss - off.varied_loss) - (probe.fixed_loss - off.fixed_loss)
    flips = probe.varied_mask.ne(probe.fixed_mask)
    any_use = (probe.varied_mask + probe.fixed_mask).gt(0)
    assert effect.loc[~any_use].eq(0).all()
    for tag, select in (("flips", flips), ("unchanged_active", ~flips & any_use)):
        z = effect[select]
        yield {
            "mode": "varied_minus_fixed",
            "scope": tag,
            "splits": len(z),
            "changed": (adj.loc[select, "ensemble_shift"] > 1e-24).sum(),
            "wins": (z < -EPS).sum(),
            "ties": (z.abs() <= EPS).sum(),
            "losses": (z > EPS).sum(),
            "split_mean": z.mean(),
            "contribution": mean(effect.where(select, 0.0)),
        }


def collect():
    data = load()
    records = {"effects": [], "variance": [], "agreement": [], "impact": []}
    for b in (0, 64, 128):
        frames = {
            m: (t if not b else t[t.index.get_level_values("B") == b])
            for m, t in data.items()
        }
        for name, rows in (
            ("effects", effects(frames)),
            ("variance", (precision(m, frames[m]) for m in (*MODELS, "Adjustment"))),
            ("agreement", agreement(frames["Probe"])),
            ("impact", impact(frames)),
        ):
            records[name].extend({"B": b, **rec} for rec in rows)
    return {k: pd.DataFrame(v) for k, v in records.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for stem, frame in collect().items():
        path = HERE / ("fold_" + stem + ".csv")
        if not args.check:
            frame.to_csv(path, index=False, mode="x")
        pd.testing.assert_frame_equal(
            pd.read_csv(path), frame, check_dtype=False, rtol=1e-12, atol=1e-12
        )
        print(stem)
        print(frame[frame.B == 0].round(7).to_string(index=False))
