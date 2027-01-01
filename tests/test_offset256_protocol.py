"""Audit the fixed comparison and its inference separately from model fitting."""
from copy import deepcopy
from itertools import product
from math import sqrt

import pytest

from research.offset256 import constant, ledger as l, proof, tables


def test_common_grid_and_masks():
    doc = l.plan()
    assert len(l.keys(doc)) == len(set(l.keys(doc))) == 486
    for (task, j, m) in l.keys(doc):
        grids = doc["grid"][task][j]
        assert len(grids[m]) == 6
        if m not in l.LIBS:
            for primary, control in zip(grids["offset"], grids[m], strict=True):
                assert {**control, **{k: primary[k] for k in ("evidence", "offset", "strength")}} == primary
                assert primary["offset"] == 2 and primary["strength"] == .2
                assert control["evidence"] == (m in ("offset", "cold", "encoded"))
                assert control["strength"] == (0 if m in ("bare", "encoded") else .4 if m == "hard" else .2)
                assert control["offset"] == (0 if m in ("hard", "cold") else 2)


def test_validation_and_ties():
    sample = dict(paths=[dict(best=x) for x in [3., 1., 1., 4., 7., 2.]])
    rules = l.choose({m: sample for m in l.MODES})["modes"]
    assert all(v == dict(mean=list(range(6)), best=[1], first=[0]) for v in rules.values())
    with pytest.raises(ValueError):
        l.validate(dict(key=["task", 0, "offset"], paths=[]), [])
    assert tables.compare([1.e-12, -1.e-12, 0.])["p"] == 1.


def test_exact_sign_and_multiple_testing():
    cohort = list(range(18))
    rivals = (*l.MODES, "native")
    data = [dict(task=t, method=m, rule=r, loss=.5 + (.01 if m != "offset" else 0))
            for t, m, r in product(cohort, rivals, tables.RULES)]
    for row in tables.contrasts(cohort, data, []):
        assert row["wins"] == 18 and row["p"] == 2/2**18
        correction = row["holm4"]
        assert correction == (8/2**18 if row["rival"] in tables.RIVALS else "")
    assert tables.holm({"a": .02, "b": .021, "c": .1}) == {"a": .06, "b": .06, "c": .1}


def test_envelope_limits_and_scale_covariance():
    for factor in (.25, 1., 10.):
        original = [.15, .12, 1., .4, .45]
        result = proof.path([x*factor for x in original], 2*factor, factor)
        assert result == pytest.approx([v*factor**2 for v in proof.path(original, 2., 1.)])
        s, bound, opt = result
        assert 64/65*opt <= s <= opt and bound <= s
    sequential, sharp, single = proof.path([sqrt(.01)]*1000, 2., 1.)
    assert 0 < sequential-sharp < .001
    assert single == pytest.approx(proof.path([sqrt(10.)], 2., 1.)[0])


def test_certificate_and_countercheck(monkeypatch):
    a = constant.check()
    m = float(a["normalized_mass"][0])
    value = proof.envelope(m, 2., 1.)/proof.solve(sqrt(m), 2., 1.)[1]
    assert abs(a["ratio"] - value) < 1.e-14
    monkeypatch.setattr(constant, "RATIO", ("0.991", "0.992"))
    with pytest.raises(ArithmeticError, match="Ratio"):
        constant.check()


def test_lock_and_negative_control():
    if not l.LOCK.exists():
        pytest.skip("Needs the completed validation trajectories")
    trials = l.read(l.TRIALS)
    doc = l.plan()
    assert l.encode(l.decisions(doc, trials)) == l.LOCK.read_bytes()
    invalid = deepcopy(next(iter(trials.values())))
    t, j, m = invalid["key"]
    invalid["paths"][0]["curve"][0] += .02
    with pytest.raises(ValueError, match="Trajectory"):
        l.validate(invalid, doc["grid"][t][j][m])
    if l.FITS.exists():
        fits = l.read(l.FITS)
        t, j, m = next(k for k, r in fits.items() if k[2] == "offset" and not r["structure"][0]["eligible"])
        fits[t, j, m]["scores"][0]["digest"] = "0"*64
        with pytest.raises(ValueError, match="Unexpected evidence effect"):
            tables.mechanisms([t], [], fits, trials)
