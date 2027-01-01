"""Native categorical sensitivity, no benchmark fits."""
from copy import deepcopy

import numpy as np
import pytest

from research.energy255 import data, native
from research.gate252 import arena, search


def test_inverse_training_codes():
    fields = [np.arange(15.), np.array(list("abcdefghi??abz?")),
              np.array(list("abcabcabcabcazb")), np.array(list("ababababababaza"))]
    x, groups = arena._encode(fields, np.arange(13))
    out = native.frame(x, groups, [1, 2, 3])
    np.testing.assert_array_equal(out["0"], fields[0])
    for j in (1, 2, 3):
        codes = out[str(j)].to_numpy()
        assert codes.dtype.kind == "i" and codes[13] == 0
        # All observed levels survive, including '?' and every high-cardinality rank.
        assert np.array_equal(np.equal.outer(codes[:13], codes[:13]),
                              np.equal.outer(fields[j][:13], fields[j][:13]))
    assert out["1"][14] == out["1"][9] != 0
    numeric = x[:, :1]
    assert native.frame(numeric, [0], []) is numeric
    x[0, 2:5] = 1.
    with pytest.raises(ValueError, match="categorical block"):
        native.frame(x, groups, [1, 2, 3])


@pytest.mark.skipif(not data.META.exists(), reason="Run python -m research.energy255.data --fetch")
def test_source_types_and_grid():
    doc = native.protocol()
    assert {t for t, cols in doc["cats"].items() if not cols} == {
        "hazelnut", "heloc", "jm1", "polish", "taiwan"}
    for t, s in arena.SOURCES.items():
        fields, _, _ = arena._source(s)
        cats = doc["cats"][t]
        assert cats == [i for i, v in enumerate(fields) if v.dtype.kind != "f"]
        for j, info in enumerate(doc["meta"][t]):
            x, _ = data.part(t, j, 0, info)
            assert native.frame(x, info["groups_x"], cats).shape == (len(x), s.fields)
            params = doc["grid"][t][j]["catboost"]
            assert [dict(p, **({"cat_features": cats} if cats else {}))
                    for p in search.parameters("catboost", len(x))] == params


def test_validation_gate_and_replay_on_synthetic_data(monkeypatch):
    rng = np.random.default_rng(42)
    n = 450
    fields = [rng.normal(size=n), rng.integers(10, size=n).astype(str),
              rng.integers(4, size=n).astype(str), rng.integers(2, size=n).astype(str)]
    x, groups = arena._encode(fields, np.arange(250))
    y = (fields[0] + rng.normal(size=n) > 0).astype(np.int64)
    roles = [slice(250), slice(250, 350), slice(350, None)]
    calls = []

    def part(t, j, z, info):
        calls.append(z)
        return x[roles[z]], y[roles[z]]

    monkeypatch.setattr(data, "part", part)
    monkeypatch.setattr(native.l, "CAP", 5)
    cats = [1, 2, 3]
    grid = [dict(p, cat_features=cats) for p in search.parameters("catboost", 250)]
    args = ("toy", 0, "catboost"), dict(groups_x=groups), cats, grid
    trial = native._job(*args)
    native.l.validate(trial, dict(grid={"toy": [dict(catboost=grid)]}))
    assert calls == [0, 1]
    bad = deepcopy(trial)
    bad["paths"][0]["digest"] = "0"*64
    with pytest.raises(ValueError, match="refit mismatch"):
        native._job(*args, bad)
    assert calls == [0, 1, 0, 1]
    fit = native._job(*args, trial)
    assert calls[-3:] == [0, 1, 2]
    native.validate_fit(fit, trial)
    assert native._job(*args, trial) == fit
    fit["results"]["mean"]["loss"] = 100.
    with pytest.raises(ValueError, match="Jensen"):
        native.validate_fit(fit, trial)
