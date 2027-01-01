"""Sensitivity calculations must preserve whole-family weighting."""
import pytest

from research.consolidation import factorial_bridge as study


def test_bridge_and_nonduplicated_families():
    registered, native = [], []
    for task, family in (("x", "a"), ("y", "a"), ("z", "b")):
        row = dict(task=task, family=family, folds=3, failures=0, panel="D")
        for arm in study.f.EXPECTED:
            registered.append(dict(row, mode="factorial", method=arm, loss=.5))
        for arm, method in study.BRIDGE.items():
            value = .1 if arm=="A" and family=="a" else 0.
            native.append(dict(row, mode="fixed", method=method, loss=.5+value))
    tasks, effects = study.summarize(registered, native)
    assert len(tasks) == 12
    assert len(effects) == 8
    for r in effects:
        assert r["families"] == 2 and r["original"] == 0.
        if r["contrast"] == "B-A":
            assert r["substitute"] == pytest.approx(-.05)
    with pytest.raises(ValueError):
        study.summarize(registered, native[:-1])
    with pytest.raises(ValueError):
        study.summarize(registered, native+native[:1])
