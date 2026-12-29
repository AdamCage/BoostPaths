"""Descriptive cross-panel comparison of the frozen PrefixPair algorithm."""

import argparse

import pandas as pd
from analysis64 import D, compare, save
from prefix_stats import FAMILY, SKIP


def rows():
    names = ("prefix", "further", "third")
    all_tasks = pd.concat([pd.read_csv(D / f"{n}_tasks.csv") for n in names])
    assert (all_tasks.groupby("task").panel.nunique() == 1).all()
    family = dict(FAMILY)
    family.update(dict.fromkeys(["pines", "goldenrod"], "field_center"))
    family.update(
        dict.fromkeys(
            ["caschools", "placement", "catholic", "distance", "econmath"],
            "education",
        )
    )
    family["saratoga"] = "real_estate"
    family.update(dict.fromkeys(["spam", "email12"], "mail"))
    third = pd.read_csv(D / "third_stats.csv")
    skip = {item for q in SKIP.values() for item in q}
    skip.update(third.loc[third.sensitive.eq(1), "name"])
    assert set(third.name).issuperset(
        set(all_tasks.loc[all_tasks.panel == "third", "task"])
    )
    for label, panels in (
        ("third", ["third"]),
        ("transfer", ["further", "third"]),
        ("all", ["dev", "new", "external", "further", "third"]),
    ):
        t = all_tasks.loc[all_tasks.panel.isin(panels)]
        for (rule, scope, other, b), z in t.groupby(["rule", "scope", "other", "B"]):
            if rule not in ("cpu1000", "cpu500", "query1000", "first"):
                continue
            assert not z.task.duplicated().any()
            for cut in ["all", "family", "filtered", "family_filtered"]:
                if cut != "all" and (rule != "cpu1000" or b != 0):
                    continue
                q = z.set_index("task")[["auto", "rival"]]
                if cut.endswith("filtered"):
                    q = q[~q.index.isin(skip)]
                if cut.startswith("family"):
                    q = q.rename(index=family).groupby(level=0).mean()
                level = (
                    0.975
                    if label == "transfer"
                    and rule == "cpu1000"
                    and scope == "normal"
                    and not b
                    and cut == "all"
                    and other in ("Gate", "CatPath")
                    else 0.95
                )
                assert len(q) > 1
                yield dict(
                    panel=label,
                    rule=rule,
                    scope=scope,
                    other=other,
                    B=b,
                    slice=cut,
                    **compare(q.auto, q.rival, level),
                    relative_pct=100 * (1 - q.auto.mean() / q.rival.mean()),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    save("pooled", pd.DataFrame(rows()), p.parse_args().check)
