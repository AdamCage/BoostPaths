"""Protocol and audit checks. No access to source observations is needed."""
import json

import pytest

from research.weave262 import ledger as l, checks, tables


def test_protocol_and_pilot():
    doc = l.design()
    assert json.loads(l.PLAN.read_bytes()) == doc
    assert l.hash_file(l.PLAN) == checks.PROTOCOL
    assert len(l.keys(l.locked())) == 69
    assert len((l.OUT/"pilot.csv").read_bytes().splitlines()) == 415
    for name, grid in doc["grid"].items():
        assert [v["kappa"] for v in grid] == [l.ARMS[name][0]]*2+[0.]*4
        assert all(v["defer"] == l.ARMS[name][1] for v in grid)


def test_reject_inconsistent_growth():
    item = dict(nodes=4, selected=3, multiple=1, deferred=1, resumed=1, trees=1,
                fused=0, attenuated=0, before=.5, after=.5, levels="a"*64)
    config = dict(defer=True, max_depth=3, kappa=0.)
    checks.growth(item, config)
    for change in (dict(resumed=2), dict(attenuated=1), dict(after=.4), dict(nodes=2),
                   dict(selected=4), dict(before=float("nan")), dict(fused=1)):
        with pytest.raises(ValueError):
            checks.growth(dict(item, **change), config)
    with pytest.raises(ValueError):
        checks.growth(item, dict(config, defer=False))


def test_reconstruct_controls_from_saved_validation():
    _, _, _, fits = checks.fits()
    growth, calibration, resources = tables.diagnostics(fits)
    assert (len(growth), len(calibration), len(resources)) == (1242, 828, 207)
    for arm in l.ARMS:
        group = [v for v in growth if v["method"] == arm]
        assert any(v["resumed"] for v in group) == (arm != "shrink")
        assert any(v["fused"] for v in group) == (arm != "defer")
        assert all(v["before"] == v["after"] for v in group if v["setting"] >= 2)
