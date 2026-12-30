"""080. Generator, isolation, memory, prediction and retained-measurement checks."""
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")

from research.scale080 import run


def test_known_law_with_boundary_ties_and_irrelevant_inputs():
    x = np.random.default_rng(42).normal(size=(20, 16))
    x[0, 4:9] = [0.4, -0.6, 0.0, 0.0, 0.0]
    manual = []
    for row in x:
        z = (row[0] - row[1] + row[2] + row[3]) / 2
        z += 0.85 if row[4] > 0.4 else -0.85
        z += -0.65 if row[5] > -0.6 else 0.65
        z += 1.2 if sum(col > 0 for col in row[6:9]) % 2 else -1.2
        manual.append(1 / (1 + math.exp(-z)))
    np.testing.assert_allclose(run.probability(x), manual, atol=1e-14)
    x[:, 9:] = 1000
    np.testing.assert_allclose(run.probability(x), manual, atol=1e-14)


def test_nested_train_and_separate_test(monkeypatch):
    monkeypatch.setattr(run, "TEST", 96)
    x, y = run.training(108, 96)
    big, labels = run.training(108, 197)
    test, prob = run.testing(108)
    np.testing.assert_array_equal(x, big[:96])
    np.testing.assert_array_equal(y, labels[:96])
    np.testing.assert_array_equal(prob, run.probability(test))
    assert not np.array_equal(test, x)
    assert x.dtype == np.float64 and x.flags.c_contiguous
    assert len(set(y)) == 2


def test_isolated_fit_returns_reproducible_predictions():
    pytest.importorskip("numba")
    result = run.isolated(("pulse", 404, 512))
    assert result["pid"] != os.getpid()
    assert 0 < result["pre_peak_mib"] <= result["fit_peak_mib"] <= result["peak_mib"]
    assert 0 <= result["max_error"] <= 1e-9
    x, y = run.training(404, 512)
    test, p = run.testing(404)
    with threadpool_limits(limits=1):
        model = run.PulsePath(random_state=404, n_estimators=64).fit(x, y)
        z = model.decision_function(test)
    assert result["pred_hash"] == run.digest(z)
    expected = p * np.logaddexp(0.0, -z) + (1 - p) * np.logaddexp(0.0, z)
    assert expected.mean() == pytest.approx(result["logloss"], abs=1e-12)
    assert result["logloss"] >= result["oracle"]


def test_retained_measurements():
    root = run.ROOT
    assert json.loads((root / "checksums.json").read_bytes()) == run.checksums()
    protocol = json.loads((root / "protocol.json").read_bytes())
    for path, digest in protocol["files"].items():
        assert sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
    with (root / "runs.csv").open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 45
    run.audit(rows)
    assert run.csv_bytes(run.summary(rows)) == (root / "summary.csv").read_bytes()
    for metric in ("train_hash", "test_hash", "max_error"):
        changed = [dict(row) for row in rows]
        changed[0][metric] = "0" * 64 if metric.endswith("hash") else "0.001"
        with pytest.raises(ValueError):
            run.audit(changed)
