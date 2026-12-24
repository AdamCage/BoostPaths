import csv
import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths.credit import _diagnostics, _recall, run


def test_contrast_uses_all_trees_and_distinguishes_cancellation_from_inactivity():
    v = np.array([[0., 0, 0, 0], [1, -1, 0, 0], [0, 0, 2, 1]])
    endpoints = np.array([[0., 0], [0, 0], [-1, 2]])
    methods, stats = _diagnostics(np.ones((3, 10)), endpoints, v, 3)
    np.testing.assert_array_equal(stats["active"], [0, 2, 2])
    np.testing.assert_array_equal(stats["cancellation"], [0., 2., 0.])
    np.testing.assert_allclose(stats["top_share"], [0, 0.5, 2/3])
    np.testing.assert_allclose(methods["gap"][0], methods["gap"][1])
    np.testing.assert_array_equal(methods["ordered"][:, :-4], methods["permuted"][:, :-4])
    assert not np.array_equal(methods["ordered"], methods["permuted"])
    with pytest.raises(AssertionError):
        _diagnostics(np.ones((3, 10)), endpoints, v + 1, 3)


def test_review_budget_and_tie_breaks():
    truth = np.arange(20, dtype=float)
    assert _recall(truth, truth) == 1
    assert _recall(truth, np.zeros(20)) == 0
    assert _recall(truth, np.roll(truth, 1)) == 0.5


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_paired_credit_smoke(tmp_path):
    config = json.loads((Path(__file__).parents[1] / "experiments/002.json").read_text())
    config.update(n_train=128, n_high=[0, 9], queries=30, replicates=2, seed=155,
                  bootstrap_resamples=30)
    config["model"].update(iterations=8, depth=2)
    config["regressor"].update(n_estimators=5)
    result = run(config, tmp_path)
    assert result["rows"] == 120
    assert result["pairs"] == 4
    cells = _read(tmp_path / "credit_replicates.csv")
    rows = _read(tmp_path / "credit_rows.csv")
    summary = _read(tmp_path / "credit_summary.csv")
    assert len(rows) == 120 and len(cells) == 4 and len(summary) == 2
    assert [r["amount"] for r in rows[:30]] == [r["amount"] for r in rows[30:60]]
    assert [r["revenue"] for r in rows[:30]] != [r["revenue"] for r in rows[60:90]]
    errors = [abs(float(r["p50"]) - float(r["p25"])
                  - (float(r["q50"]) - float(r["q25"]))) for r in rows[:30]]
    assert float(cells[0]["mae_gap"]) == pytest.approx(np.mean(errors))
    for cell in cells:
        assert float(cell["gain"]) == pytest.approx(
            float(cell["recall_contrast"]) - float(cell["recall_profile"])
        )
    assert result["gain"] == pytest.approx(np.mean([float(r["gain"]) for r in cells]))
    with pytest.raises(FileExistsError):
        run(config, tmp_path)
