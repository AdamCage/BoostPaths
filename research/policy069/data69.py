"""Known matrices withheld from the 069 policy pilot."""

import hashlib
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / n) for n in ("signal066", "confirm068", "explore067")]
import data66
import panel68


def tables():
    for source in ("transfer", "external"):
        for panel, name, x, y in data66.tables(source):
            yield ("late66" if source == "external" else panel), name, x, y
    for _, name, x, y in panel68.tables():
        yield "late68", name, x, y


def inventory():
    meta = pd.read_csv(HERE.parent / "confirm068/panel_stats.csv").set_index("task")
    prior = pd.read_csv(HERE.parent / "confirm068/prior.csv").set_index("task")
    pilot = set(prior.index[:67])
    assert prior.index.is_unique and meta.index.is_unique
    for group, k, x, y in tables():
        assert k not in pilot
        row = meta.loc[k] if group == "late68" else prior.loc[k]
        sha = hashlib.sha256(
            x.astype("<f8").tobytes() + y.astype("i1").tobytes()
        ).hexdigest()
        assert sha == row.sha256 and (row.n, row.p) == x.shape
        registry = group == "late68" and (row.panel == "civic" or k in panel68.CITIES)
        yield {
            "panel": group,
            "task": k,
            "n": len(y),
            "p": x.shape[1],
            "sha256": sha,
            "family": ("old_" + k) if group != "late68" else row.family,
            "registry": int(registry),
            "status": "include",
        }


if __name__ == "__main__":
    df = pd.DataFrame(inventory())
    assert df.task.nunique() == df.sha256.nunique() == len(df) == 98
    assert df.family.nunique() == 74 and df.registry.sum() == 17
    print(df.groupby("panel").size())
    dest = HERE / "panel_stats.csv"
    if not dest.exists():
        df.to_csv(dest, index=False, mode="x")
    pd.testing.assert_frame_equal(pd.read_csv(dest), df)
