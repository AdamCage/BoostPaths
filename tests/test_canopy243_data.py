"""Local data checks only. These tests never download data or train models."""
from hashlib import sha256
import json
import os

import numpy as np
import pytest

from research.canopy243 import data


@pytest.mark.parametrize("task,seed", [("missing", 243011), ("sgemm", 0), ("year", 243011.)])
def test_unknown_request_is_rejected_before_fetch(task, seed):
    with pytest.raises(ValueError):
        data.load(task, seed)


def test_profile_identity_and_invalid_values():
    x = np.array([[0., 1.], [1., 1.], [-0., 1.], [0., 2.]])
    a, b, c, d = data._profiles(x)
    assert a == c and len({a, b, d}) == 3
    with pytest.raises(ValueError):
        data._profiles(np.array([[np.inf]]))


def test_blocks_never_straddle_the_split():
    groups = np.repeat(np.arange(20), np.arange(1, 21))
    for seed in data.SEEDS:
        train, valid = data._grouped(groups, seed)
        assert not set(groups[train]).intersection(groups[valid])
        assert len(set(groups[valid])) == 4
        assert np.array_equal(np.sort(np.r_[train, valid]), np.arange(len(groups)))


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_243_AUDIT") != "1", reason="Needs the three cached archives")
def test_complete_local_audit():
    summaries = []
    for name in ("year", "sgemm", "cook"):
        first = None
        for seed in data.SEEDS:
            parts, meta = data.load(name, seed)
            summaries.append(meta)
            x, y, test, yt, tr, va, groups = parts
            assert all(a.flags.c_contiguous for a in parts)
            assert x.dtype == test.dtype == np.float64 and x.shape[1] == test.shape[1]
            assert all(a.ndim == 1 and a.dtype == np.int64 for a in (y, yt, tr, va, groups))
            assert np.array_equal(groups, np.arange(x.shape[1]))
            assert np.isfinite(x).all() and np.isfinite(test).all()
            assert all(set(np.unique(u)) == {0, 1} for u in (y[tr], y[va], yt))
            assert np.all(np.diff(tr) > 0) and np.all(np.diff(va) > 0)
            assert np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(y)))
            if first is None:
                first = parts
            else:
                assert all(np.array_equal(a, b) for a, b in zip(parts[:4], first[:4]))
                assert not np.array_equal(va, first[5])
            if name == "cook":
                assert set(data.COOK) == {"age", "hd_sf", "rooms", "fbath", "hbath", "frpl",
                                          "o_hare_noise", "near_major_road", "floodplain"}
                assert np.all(x[:, 1] > 0) and np.all(test[:, 1] > 0)
            if name == "year":
                assert len(test) == 51630 and len(groups) == 90
            if name == "sgemm":
                assert len(y)+len(yt) == 241600 and len(groups) == 14
    encoded = json.dumps(summaries, sort_keys=True, separators=(",", ":")).encode()
    assert sha256(encoded).hexdigest() == "7ea817ca7aaacde0b6002008679134436bdd6b72dbf83a1df42fd1fc438f670e"


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_243_AUDIT") != "1", reason="Needs the Cook archive")
def test_held_out_neighborhoods_are_disjoint_at_both_levels():
    raw, _, train, test, towns = data._cook(data.CACHE / data.SOURCES["cook"][0])
    lookup = {tuple(x): town for x, town in zip(raw, towns, strict=True)}
    assert len(lookup) == len(raw)
    held = set(towns[test])
    assert len(held) == 55 and not set(towns[train]).intersection(held)
    for seed in data.SEEDS:
        (x, _, z, _, tr, va, _), _ = data.load("cook", seed)
        assert {lookup[tuple(row)] for row in z} == held
        inside = {lookup[tuple(row)] for row in x[tr]}
        valid = {lookup[tuple(row)] for row in x[va]}
        assert len(valid) == 44
        assert len(inside | valid | held) == len(inside)+len(valid)+len(held) == 274
