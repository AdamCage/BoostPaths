import json

import numpy as np
import pytest

from boostpaths import engines, lean


@pytest.fixture(scope="module", params=engines.ALGORITHMS)
def example(request):
    name = request.param
    pytest.importorskip(name)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(550, 6))
    y = (x[:, 0] + x[:, 1] + x[:, 2] * x[:, 3] > .7).astype(int)
    q = rng.normal(size=(15, 6))
    return name, engines.fit(name, x, y, 42, iterations=10), x, q


@pytest.mark.parametrize("size", [1, 15])
def test_lean_blocks_need_no_shap_or_prefixes(example, monkeypatch, size):
    name, model, train, query = example
    reference = engines.blocks(name, model, train, query[:size], seed=27)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected path or SHAP call")

    for symbol in ("blocks", "_ordered", "prediction_path", "extract_path", "_shap"):
        monkeypatch.setattr(engines, symbol, forbidden)
    result = lean.blocks(name, model, train, query[:size])
    assert set(result) == {"score", "distance", "bag", "leaves"}
    for key in result:
        np.testing.assert_array_equal(result[key], reference[key])


def test_added_shap_matches_native_summaries(example):
    name, model, train, query = example
    reference = engines.blocks(name, model, train, query, seed=13)
    result = lean._with_shap(name, model, train, query)
    assert set(result) == {"score", "distance", "bag", "leaves", "shap"}
    for key in result:
        np.testing.assert_array_equal(result[key], reference[key])


def test_measurement_records_interleaved_samples_and_quantiles(example):
    batch = lean._measure(*example, seed=24, warmups=1, repeats=3)
    json.dumps(batch, allow_nan=False)
    assert set(batch["methods"]) == {"raw", "shap", "lean", "lean_shap"}
    assert len(batch["round_order"]) == 3
    for order in batch["round_order"]:
        assert sorted(order) == sorted(batch["methods"])
    assert len(batch["max_abs_error"]) == 9
    assert max(batch["max_abs_error"].values()) == 0
    for row in batch["methods"].values():
        samples = row["samples_ms"]
        assert len(samples) == 3 and min(samples) > 0
        assert row["median_ms"] == np.median(samples)
        assert row["q1_ms"] <= row["median_ms"] <= row["q3_ms"]
        assert row["iqr_ms"] == row["q3_ms"] - row["q1_ms"]
