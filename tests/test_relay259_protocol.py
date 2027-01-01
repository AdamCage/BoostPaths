"""Protocol invariants and deliberate violations of group independence."""
from math import log
import json

import numpy as np
import pytest

from boostpaths.sieve_paths.bounds import penalties
from boostpaths.sieve_paths.gate import solve
from research.relay259 import common as c, search, libraries
from research.relay259 import tables


def test_hidden_dependence_can_reverse_the_certificate():
    # Two independent halves. Forty rows driven by one hidden bit per half.
    d = np.r_[np.ones(20), -np.ones(20)][:, None]
    f, y = np.zeros(40), (d[:, 0] > 0).astype(float)
    wrong = penalties(f, d, y, np.arange(40), .05)[0]
    grouped = penalties(f, d, y, np.zeros(40, dtype=int), .05)[0]
    # Both bits equal one with probability 1/4. The rows are still balanced.
    observed = 80*(log(2.)-np.logaddexp(0., 1.)+1.)
    actual = observed-40.
    assert actual < -9. and observed - 2*wrong[0] > 13.
    assert observed - 2*grouped[0] < 0.
    beta, _, _ = solve(np.tile(f, 2), np.vstack((d, d)), np.tile(y, 2), 2*grouped)
    assert beta[0] == 0.


def test_shared_trials_and_ablation_settings():
    a, b = c.plan("libraries"), c.plan("sieve")
    assert a["meta"] == b["meta"]
    assert c.encode(libraries.design()) == c.encode(a)
    assert c.encode(search.design()) == c.encode(b)
    assert len(c.keys(a)) == 207 and len(c.keys(b)) == 345
    for t, folds in b["grid"].items():
        for j, modes in enumerate(folds):
            for i, params in enumerate(modes["sieve"]):
                for m in ("loose", "main"):
                    assert modes[m][i] == dict(params, policy=m)
                original = {k: v for k, v in params.items() if k not in ("alpha", "policy")}
                assert modes["loom"][i] == dict(original, pair_targets=False, coupled=True)
                assert modes["solo"][i] == dict(modes["loom"][i], max_pairs=0)
                for m in c.LIBS:
                    assert len(a["grid"][t][j][m]) == 6


def test_price_above_both_methods_rejected():
    record = dict(pairs=[[0, 1]], levels=2, nodes=3, digest="f"*64)
    gate = dict(active=0, gain=0., gap=0., trace=[[1., 3., 2., 4., 0., 0.]]*2)
    row = dict(structure=[dict(record, gates=[gate]*6)]*6)
    with pytest.raises(ValueError, match="Coordinate"):
        list(tables.check_gates(("example", 0, "sieve"), row, dict(cats=[0, 1], levels=[3, 5])))


def test_inconsistent_component_hash_or_prefix_fails():
    doc = c.plan("libraries")
    row = json.loads(c.location("libraries", "validation.jsonl").read_bytes().splitlines()[0])
    t, j, m = row["key"]
    grid = doc["grid"][t][j][m]
    assert len(c.choice(row, grid)["mean"]) == 6
    row["paths"][2]["curve"][0] += .5
    with pytest.raises(ValueError, match="Trajectory"):
        c.choice(row, grid)
