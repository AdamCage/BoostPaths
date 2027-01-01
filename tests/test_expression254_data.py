"""Reconstruct latent decisions and check independent profile assignment."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from research.expression254.data import REAL, SYNTH, load


def _decision(X, op, idx, t):
    a = X[:, idx[0]]
    if op == "axis":
        return a > t
    b = X[:, idx[1]]
    if op == "ratio":
        # Check signed division via the equivalent inequality, including zeros.
        return ((b > 0) & (a > t*b)) | ((b < 0) & (a < t*b))
    if op == "prod":
        return a*b > t
    if op == "radius":
        return np.hypot(a, b) > np.sqrt(t)
    den = X[:, idx[2]]
    if op == "diff_sum":
        den = den + X[:, idx[3]]
    assert (den > 0).all()
    return (a*b if op == "prod_div" else a-b) > t*den


@pytest.mark.parametrize("name", SYNTH)
def test_hidden_signal_and_paired_control(name):
    full, replay, small = load(name, 19), load(name, 19), load(name, 19, True)
    assert full.train.X.shape == (1200, 20)
    assert small.train.X.shape == (1200, 5 if name == "segment" else 4)
    assert (full.shift is not None) == (name == "ros")
    assert (full.segment is not None) == (name == "segment")
    roles = ("train", "valid", "test") + (("shift",) if full.shift is not None else ())
    for r, s in combinations(roles, 2):
        assert not np.intersect1d(getattr(full, r).ids, getattr(full, s).ids).size
    for role in roles:
        split = getattr(full, role)
        X = split.X
        np.testing.assert_array_equal(X, getattr(replay, role).X)
        np.testing.assert_array_equal(split.y, getattr(small, role).y)
        np.testing.assert_array_equal(split.p, getattr(small, role).p)
        assert np.isfinite(split.p).all() and set(split.y) == {0, 1}
        assert np.isnan(X).any() == (name == "stress")
        if name in ("noise", "permuted"):
            assert (split.p == .5).all() and not full.truth
        elif name == "additive":
            assert len(np.unique(split.p)) == len(X) and not full.truth
        else:
            cuts = [_decision(X, op, cols, t)
                    for (op, cols), t in zip(full.truth, full.thresholds, strict=True)]
            assert all(full.eligible[list(cols)].all() for _, cols in full.truth)
            eta = np.where(cuts[0], 1.8, -1.8)
            if name == "segment":
                assert not full.eligible[full.segment]
                segment = X[:, full.segment]
                eta = np.where(segment, np.where(cuts[1], 1.8, -1.8)+.85, eta-.85)
            np.testing.assert_allclose(np.log(split.p/(1.-split.p)), eta, atol=1e-14)
    if name == "ros":
        _, (profit, sales) = full.truth[0]
        assert full.shift.X[:, sales].min() > full.train.X[:, sales].max()
        margin = full.shift.X[:, profit]/full.shift.X[:, sales]
        assert np.all((margin >= -.3) & (margin <= .7))


@pytest.mark.parametrize("name", REAL)
def test_real_roles_and_codes(name):
    ids = {"wdbc": 17, "ionosphere": 52, "donation": 176, "credit": 350}
    if name in ids and not Path(f"outputs/holdout-data/{ids[name]}.csv").exists():
        pytest.skip("Run python -m research.expression254.data to verify the cached files")
    panel = load(name, 254)
    assert (panel.cats == (1, 2, 3)) == (name == "credit")
    if name == "credit":
        assert np.flatnonzero(panel.eligible).tolist() == [0, 4, *range(11, 23)]
    assert not {"ID", "Monetary", "Attribute2"} & set(panel.names)
    assert not panel.truth and panel.shift is None
    profiles = []
    for role in ("train", "valid", "test"):
        part = getattr(panel, role)
        assert part.p is None and np.isfinite(part.X).all()
        assert len(part.X) <= 2400 and set(part.y) == {0, 1}
        assert len(panel.names) == part.X.shape[1] == len(panel.eligible)
        np.testing.assert_array_equal(part.ids, getattr(load(name, 254), role).ids)
        profiles.append(set(map(tuple, part.X.astype(np.float32))))
    assert all(not a.intersection(b) for a, b in combinations(profiles, 2))
    assert not np.array_equal(panel.train.ids, load(name, 255).train.ids)
