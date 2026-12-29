"""Frozen comparison grid of 065."""

from inputs65 import HERE, ROOT

from boostpaths.decisionpair import DecisionPairBoost

POLICIES = {
    "Decision": "auto",
    "DirectFresh": "fresh",
    "DirectAlways": "coverage",
    "DirectOff": "off",
}


def series_profile(tag):
    methods = (*POLICIES, "Gate", "GateFull", "CatPath", "CatWide")
    if tag == "known":
        return (*methods, "PrefixPair"), "known", 650301, 4
    if tag == "openwide":
        return methods, "open", 650302, 6
    raise ValueError(tag)


def sources(tag):
    files = [
        HERE / f for f in ("model65.py", "plan.md", "cost_plan.md", "catwide65.py")
    ]
    files.extend(
        ROOT / "src" / "boostpaths" / f
        for f in ("decision_kernel.py", "decisionpair.py")
    )
    if tag == "openwide":
        files.extend(HERE / name for name in ("panel_plan.md", "panel65.py"))
    return files


def fit_model(name, x, y, folds, seed):
    if name == "CatWide":
        import catwide65

        return catwide65.fit(x, y, folds, seed)
    return DecisionPairBoost(policy=POLICIES[name], seed=seed).fit(x, y, folds=folds)
