"""Compare the five unchanged CARTE predictors using only public evaluation logs."""
import json
from pathlib import Path

import pytest


RESULTS = Path(__file__).resolve().parents[1] / "results"
CARTE = ("michelin", "roger_ebert", "us_accidents_severity", "whisky", "zomato")


def _read(path):
    rows = {}
    for row in map(json.loads, path.read_bytes().splitlines()):
        key = tuple(row["key"])
        assert key not in rows, key
        rows[key] = row
    return rows


@pytest.mark.parametrize("arm,methods", [
    ("libraries", ("catboost", "lightgbm", "xgboost")),
    ("sieve", ("loom", "solo")),
])
def test_carte_predictor_parity(arm, methods):
    old = RESULTS / "258/evaluations.jsonl"
    new = RESULTS / f"259/{arm}_evaluations.jsonl"
    if not old.is_file() or not new.is_file():
        pytest.skip("Both experiments' evaluation logs are required")
    before, after = _read(old), _read(new)
    keys = {(t, j, m) for t in CARTE for j in range(3) for m in methods}
    assert before.keys() & after.keys() == keys
    for key in sorted(keys):
        a, b = before[key], after[key]
        # Exact equality includes the digests of each vector of external logits.
        assert len(a["scores"]) == 6 and a["scores"] == b["scores"], key
        assert set(b["results"]) == {"first", "best", "mean"}
        assert {k: v["score"] for k, v in a["results"].items()} == b["results"], key
        # The two structural hashes serialize energy and levels in opposite order.
        for u, v in zip(a["structure"], b["structure"], strict=True):
            assert all(u[k] == v[k] for k in ("pairs", "levels", "nodes")), key

        u, v = a["results"]["mean"]["display"], b["display"]
        assert v["kind"] == "exact" and v["exact_display"] is None
        assert all(u[k] == v[k] for k in ("design", "size", "active", "k", "fixed10", "free10")), key
        # 258 averages the six explanations. 259 explains the mean logit.
        # Floating-point summation order affects the attribution byte digest.
        assert all(abs(u[k]-v[k]) < 1.e-12 for k in ("gap", "residual", "relative")), key
        assert 0. <= u["error"] < 1.e-12 and 0. <= v["error"] < 1.e-12, key
        if arm == "sieve":
            assert 0. <= v["mae"] <= v["cross"] < 1.e-12, key
        if u["hybrid"] != v["hybrid"]:
            # This digest also includes the ordered top-k indices. The logged
            # predictions reconstructed from them have zero residual in both runs.
            assert key == ("whisky", 2, "loom") and u["residual"] == v["residual"] == 0., key
