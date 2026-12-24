import json

import numpy as np

from boostpaths.benchmark import benchmark


def test_small_benchmark_checks_predictions_and_records_quantiles():
    config = dict(seed=42, sizes=[90], credit_high=4, model={"iterations": 6, "depth": 3})
    result = benchmark(config, sizes=(2, 8), warmups=1, repeats=3)
    json.dumps(result, allow_nan=False)
    assert result["threads"] == 1
    assert [b["rows"] for b in result["batches"]] == [2, 8]
    for batch in result["batches"]:
        assert set(batch["max_abs_error"]) == {"prefixes", "final", "shap_sum"}
        assert max(batch["max_abs_error"].values()) <= 1e-10
        assert set(batch["methods"]) == {
            "raw", "extract_path", "staged_predict", "final_shap", "build_features",
        }
        for timing in batch["methods"].values():
            samples = timing["samples_ms"]
            assert len(samples) == result["repeats"]
            assert min(samples) > 0
            assert timing["median_ms"] == np.median(samples)
            assert timing["q1_ms"] <= timing["median_ms"] <= timing["q3_ms"]
            assert timing["iqr_ms"] == timing["q3_ms"] - timing["q1_ms"]
