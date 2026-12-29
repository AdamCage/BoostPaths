"""Verify split identity, summarize paired effects, and audit depth clipping in 062."""

import argparse

import numpy as np
import pandas as pd
from dev_analysis import BINARY, HERE, KEY, METRICS, check_signature, describe, read


def load():
    rand = read(HERE / "random_dev.csv")
    gate = read(HERE / "dev_models.csv").query("model == 'Gate'")
    for data, name in [(gate, "dev_models"), (rand, "random_dev")]:
        check_signature(data, [HERE / f"{name}.py", HERE / "prefix.py"])
        assert len(data) == 168 and data.task.nunique() == 42
        assert data.groupby("task").size().eq(4).all()
        assert np.isfinite(data[METRICS]).all().all()
        assert not data.duplicated(["task", "repeat"]).any()
        assert data.fallback.sum() == 1
    assert rand.model.eq("Rand").all()
    both = rand.merge(
        gate,
        on=KEY + ["positives", "test_count", "p"],
        validate="1:1",
        suffixes=("_rand", "_gate"),
    )
    assert len(both) == 168
    assert both.gate_raw.eq(both.raw_hash_gate).all()
    assert both.gate_cal.eq(both.cal_hash_gate).all()
    fitted = both.query("fallback == 0")
    assert fitted.trees.eq(1536).all()
    np.testing.assert_array_equal(
        fitted.full_gate,
        fitted[[f"depth{i}" for i in range(8)]].to_numpy() @ np.arange(8),
    )
    for k in ("full", "inner0", "inner1", "inner2"):
        assert (
            fitted[k + "_gate"] - fitted[k + "_rand"] == fitted[k + "_shortfall"]
        ).all()
        assert (fitted[k + "_clipped"] <= fitted[k + "_shortfall"]).all()
        assert (fitted[k + "_clipped"] >= fitted[k + "_blocks"]).all()
        assert ((fitted[k + "_clipped"] > 0) == (fitted[k + "_blocks"] > 0)).all()
    for metric in METRICS:
        both[metric] = both[metric + "_gate"] - both[metric + "_rand"]
        assert both.loc[both.fallback == 1, metric].abs().max() < 1e-12
    return both


def depths(data, subset, names):
    fitted = data.query("fallback == 0")
    count = len(fitted) * len(names) * 1536

    def values(k):
        return fitted[[name + "_" + k for name in names]].to_numpy(dtype=int)

    clipped = values("clipped")
    return {
        "subset": subset,
        "kind": "full" if names[0] == "full" else "inner",
        "fits": clipped.size,
        "trees": count,
        "clipped": clipped.sum(),
        "clip_rate": clipped.sum() / count,
        "affected_fits": (clipped > 0).sum(),
        "affected_tasks": fitted.loc[clipped.sum(axis=1) > 0, "task"].nunique(),
        "blocks_with_clip": values("blocks").sum(),
        "total_blocks": count // 16,
        "lost_levels": values("shortfall").sum(),
        "different_depth": values("changed").sum(),
        "gate_mean": values("gate").sum() / count,
        "rand_mean": values("rand").sum() / count,
    }


def tables():
    d = load()
    columns = [k + tail for k in METRICS for tail in ("_gate", "_rand", "")]
    tasks = d.groupby("task")[columns].mean()
    tasks["full_clipped"] = d.groupby("task").full_clipped.sum().astype(int)
    tasks["inner_clipped"] = (
        d.groupby("task")[[f"inner{k}_clipped" for k in range(3)]]
        .sum()
        .sum(axis=1)
        .astype(int)
    )
    exact = tasks.full_clipped + tasks.inner_clipped == 0
    summary, counts = [], []
    for subset, group in [
        ("all", tasks),
        ("without_binary", tasks.drop(BINARY)),
        ("binary", tasks.loc[BINARY]),
        ("no_clip", tasks.loc[exact]),
        ("any_clip", tasks.loc[~exact]),
    ]:
        x = d[d.task.isin(group.index)]
        for names in (["full"], ["inner0", "inner1", "inner2"]):
            counts.append(depths(x, subset, names))
        for met in METRICS:
            row = describe(group[met], met, "Gate-Rand", subset)
            for key in ("focus", "low9833", "high9833"):
                del row[key]
            row.update(
                gate=group[met + "_gate"].mean(), rand=group[met + "_rand"].mean()
            )
            summary.append(row)
    return {
        "tasks": tasks.reset_index(),
        "pairs": pd.DataFrame(summary),
        "depth": pd.DataFrame(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    result = tables()
    for key, table in result.items():
        dest = HERE / f"random_dev_{key}.csv"
        if opt.check:
            pd.testing.assert_frame_equal(
                table,
                read(dest),
                check_dtype=False,
                check_exact=False,
                atol=1e-12,
                rtol=1e-12,
            )
        else:
            table.to_csv(dest, index=False, lineterminator="\n")
    print(result["pairs"].query("metric in ('loss','raw_loss')").to_string(index=False))
    print(result["depth"].to_string(index=False))
