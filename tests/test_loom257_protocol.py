"""Verify equal settings and reject invalid trajectories or explanations."""
from copy import deepcopy

import numpy as np
import pytest

from research.loom257 import ledger as l, proof, run, tables


def test_six_paths_and_ablations():
    doc = l.plan()
    assert len(l.keys(doc)) == len(set(l.keys(doc))) == 486
    for task, records in doc["grid"].items():
        for j, grids in enumerate(records):
            n = doc["meta"][task][j]["n"][0]
            assert set(grids) == set(l.MODES)
            for name in l.MODES:
                assert len(grids[name]) == 6 and grids[name] == run.grid(name, n)
            for i, p in enumerate(grids["loom"]):
                assert p["random_state"] == 257011+i
                assert p["max_pairs"] == 18 and p["coupled"] and not p["pair_targets"]
                assert grids["solo"][i] == dict(p, max_pairs=0)
                assert grids["detached"][i] == dict(p, coupled=False)
                assert grids["flat"][i] == dict(p, strength=0.)
                assert grids["targets"][i] == dict(p, pair_targets=True)


def test_nonuniform_virtual_bound_and_triangle():
    report = proof.check()
    assert report["lists"] == 512 and report["strict_projection"] > 0
    assert report["triangle_ratios"][-1] == pytest.approx(.9903512235, abs=1.e-10)
    roots, tau = [2., 2.], 1.
    inputs = [(11., [1., 0.]), (2., [.5, .5]), (1., [0., 1.]), (5., [.5, .5])]
    steps = []
    charges = []
    for a, weights in inputs:
        i, j = (0, 1) if weights[0] == .5 else (weights.index(1.),)*2
        r, s, new = proof.step(a, roots, weights, tau)
        steps.append([1, 0, 0, a*a, s, r/a, roots[i]**2, r*r, roots[j]**2])
        roots = new
        charges.append([i, j])
    trace = np.array(steps)
    result = run.copies(trace, np.array(charges), np.square(roots), tau)
    assert result["excess"] > 0 and result["distance"] > 0
    joint, _ = proof.joint(inputs, 2, 2., tau)
    assert trace[:, 4].sum() <= joint <= result["upper"] - result["distance"] + 1.e-10
    trace[1, 8] *= 2.
    with pytest.raises(ValueError, match="Stationarity"):
        run.copies(trace, np.array(charges), np.square(roots), tau)


def test_first_minimum_and_sign_tests():
    sample = dict(paths=[dict(best=x) for x in [3., 1., 1., 4., 7., 2.]])
    rules = l.choose({m: sample for m in l.MODES})["modes"]
    assert all(v == dict(mean=list(range(6)), best=[1], first=[0]) for v in rules.values())
    assert tables.compare([1.e-12, -1.e-12, 0.])["p"] == 1.
    assert tables.compare([-1.]*5)["p"] == 2/32


@pytest.mark.skipif(not l.FITS.exists(), reason="Published evaluations required")
def test_reject_tampering():
    trials = l.read(l.TRIALS)
    doc = l.plan()
    assert l.encode(l.decisions(doc, trials)) == l.LOCK.read_bytes()
    invalid = deepcopy(next(iter(trials.values())))
    t, j, m = invalid["key"]
    invalid["paths"][0]["curve"][0] += .02
    with pytest.raises(ValueError, match="Trajectory"):
        l.validate(invalid, doc["grid"][t][j][m])
    fits = l.read(l.FITS)
    t, j, m = next(k for k, r in fits.items() if k[2] == "loom" and not r["structure"][0]["pairs"])
    fits[t, j, m]["results"]["mean"]["display"]["digest"] = "0"*64
    with pytest.raises(ValueError, match="Unexpected pair effect"):
        tables.equivalent(fits, trials, t, j, "detached")
