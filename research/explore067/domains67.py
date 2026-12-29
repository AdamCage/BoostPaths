"""Additional, post hoc group weighting and nonparametric checks on the transfer series."""

import argparse

import numpy as np
import pandas as pd
from analysis67 import compare, output
from decompose67 import load
from scipy.stats import binomtest

DOMAINS = {
    "education": "caschools distance econmath placement cps laarts",
    "built": "ames windsor saratoga camperm",
    "mobility": "cars04 airports roads23 brcrash waev winnipeg",
    "finance": "creditcard poland twbank crowdfund",
    "wildlife": "gunnels hawks penguins portal squirrels",
    "trees": "pines wilt austree nytrees",
    "work": "injury jobs jtrain2 autobi",
    "surveys": "botswana cowles pulse flying weather",
    "industry": "scania secom steel ctess",
    "media": "adgeom email12 sports dota bechdel",
    "consumer": "hotel lego charity",
    "physics": "miniboone",
    "health": "pima",
}


def summarize(data):
    groups = {
        task: domain for domain, names in DOMAINS.items() for task in names.split()
    }
    assert len(groups) == len(data) == sum(len(s.split()) for s in DOMAINS.values())
    assert set(groups) == set(data.index)
    grouped = data.rename(index=groups).groupby(level=0).mean()
    tasks = data.assign(domain=data.index.map(groups))
    out = []
    draws = np.random.default_rng(670803).integers(len(data), size=(50000, len(data)))
    for other in (
        "Gate",
        "CatWide",
        "GateFull",
        "CatPath",
        "Signal",
        "Off",
        "Fresh",
        "Always",
    ):
        level = 0.975 if other in ("Gate", "CatWide") else 0.95
        d = (data.Blend - data[other]).to_numpy()
        left = (d < -1e-12).sum()
        right = (d > 1e-12).sum()
        q = (1.0 - level) * 0.5
        a, b = np.quantile(d[draws].mean(axis=1), [q, 1 - q])
        vec = tasks.Blend - tasks[other]
        loo = {k: vec[tasks.domain.ne(k)].mean() for k in DOMAINS}
        out.append(
            {
                "other": other,
                "sign_two_sided": binomtest(left, left + right).pvalue,
                "bootstrap_low": a,
                "bootstrap_high": b,
                "worst_drop": max(loo, key=loo.get),
                "worst_value": max(loo.values()),
                **compare(grouped.Blend, grouped[other], level),
            }
        )
    return tasks.reset_index().rename_axis(columns=None), pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    tasks, out = summarize(load("transfer"))
    output(tasks, "transfer_domains", args.check)
    output(out, "transfer_domain_effects", args.check)
    print(
        out[
            [
                "other",
                "sign_two_sided",
                "bootstrap_low",
                "bootstrap_high",
                "worst_drop",
                "worst_value",
                "estimate",
                "lo",
                "hi",
                "wins",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
