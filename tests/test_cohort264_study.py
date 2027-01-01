"""Audit the fit-before-score boundary, matched controls and the study ledger."""
from copy import deepcopy

import numpy as np
import pytest

from research.cohort264 import checks, ledger as l, run, tables


@pytest.mark.parametrize("arm", ["cohort", "global", "replica", "balanced", "row_local", *l.LIBS])
def test_separate_test_access_and_check_before_predictions(monkeypatch, arm):
    seen = []
    X = np.arange(240).reshape(40, 6)
    y = np.arange(40) % 2
    ids = np.arange(40)

    def fake(*args):
        seen.extend([0, 1])
        return X, {"fit": {"effective": 4}}, 12, lambda x: x[:, 0]*.01

    def custom(*args):
        x, record, cpu, predict = fake()
        return x, record, cpu, {arm: predict}, {}

    def read(t, j, role, info):
        assert role == 2
        seen.append(role)
        return X, y, ids, ids

    monkeypatch.setattr(run.native, "fit", fake)
    monkeypatch.setattr(run, "fit_paths", custom)
    monkeypatch.setattr(run.data, "part", read)
    monkeypatch.setattr(run.games, "audit", lambda *args: {})
    key = "circor", 0, arm
    saved = run.job(key, {}, [], "select", None)["fit"]
    assert seen == [0, 1]
    for stage in ("score", "replay"):
        seen.clear()
        with pytest.raises(ValueError, match="Validation trajectories"):
            run.job(key, {}, [], stage, {"fit": {"effective": 3}})
        assert seen == [0, 1]
        seen.clear()
        out = run.job(key, {}, [], stage, saved)
        assert seen == [0, 1, 2] and out["distinct_ids"] == 32
        assert out["results"][arm]["score"]["units"] == 40


def test_small_panel_limits_and_ties():
    assert tables.paired([-.1, -.2])["p"] == .5
    assert tables.paired([-.1]*4)["p"] == .125
    stats = tables.paired([1.e-12, -1.])
    assert stats["wins"] == stats["ties"] == 1 and stats["low2"] == stats["high2"] == ""
    assert stats["low1"] == -1. and stats["high1"] == 1.e-12


def test_sources_and_reused_arms():
    d = l.planned()
    keys = l.keys(d["meta"])
    assert len(keys) == len(set(keys)) == 75
    for task in d["meta"]:
        for m in l.METHODS:
            reused, a, _ = tables.matched(task, m)
            if not reused:
                assert (task, 0, a) in keys
            if m in l.LIBS:
                assert reused == (task not in l.VARIABLE)
            if m == "balanced":
                assert reused == (task not in l.VARIABLE)
            if m == "row_local":
                assert not reused and a == ("row_local" if task in l.VARIABLE else "cohort")


@pytest.mark.skipif(not l.LOCK.exists(), reason="No completed validation yet")
def test_reject_broken_information_and_legacy_prefix():
    d, records = checks.fits()
    info = d["meta"]["mice"][0]
    tree = deepcopy(records["mice", 0, "cohort"]["fit"]["structure"][0])
    tree["minimum"] = .001
    with pytest.raises(ValueError):
        checks.factor(tree, info, "mice", "cohort")
    fit = deepcopy(records["mice", 0, "replica"]["fit"])
    prev = l.read(l.prev.FIT)["mice", 0, "weave"]["fit"]
    checks.same_fit(fit, prev)
    fit["outputs"]["tree"]["validation"] = "0"*64
    with pytest.raises(ValueError, match="deployment drift"):
        checks.same_fit(fit, prev)
