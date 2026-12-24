import csv
import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths.public import _load, _split, run


@pytest.fixture
def cfg():
    root = Path(__file__).parents[1]
    data = json.loads((root / "experiments/003.json").read_text())
    data["data"] = root / data["data"]
    return data


def test_uci_capture_and_encoding(cfg):
    X, y, ids = _load(cfg)
    original = np.loadtxt(cfg["data"], skiprows=1)
    assert X.shape == (1000, 50)
    assert y.sum() == 300
    np.testing.assert_array_equal(y, 1 - original[:, -1])
    np.testing.assert_array_equal(ids, np.arange(1000))
    np.testing.assert_array_equal(X[:, :4].sum(axis=1), np.ones(1000))
    assert np.unique(X, axis=0).shape == X.shape
    with pytest.raises(ValueError, match="SHA-256"):
        _load(dict(cfg, sha256="0"*64))


def test_public_splits_do_not_overlap():
    parts = _split(1000, 300, 190, np.random.SeedSequence(8))
    assert list(map(len, parts)) == [300, 190, 300, 190]
    assert np.unique(np.concatenate(parts)).size == 980
    with pytest.raises(ValueError):
        _split(979, 300, 190, np.random.SeedSequence(8))


def test_public_smoke_and_raw_recall(cfg, tmp_path):
    cfg.update(seed=77, n_train=80, queries=20, replicates=2, refits=3)
    cfg["model"].update(iterations=8, depth=2)
    cfg["regressor"].update(n_estimators=5)
    summary = run(cfg, tmp_path)
    assert summary["rows"] == 40
    assert summary["gain"] == pytest.approx(summary["recall"]["leaves"] - summary["recall"]["distance"])
    with (tmp_path / "public_rows.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with (tmp_path / "public_replicates.csv").open(encoding="utf-8") as file:
        metrics = list(csv.DictReader(file))
    assert len(rows) == 40 and len(metrics) == 2
    for cell in metrics:
        test = [r for r in rows if r["replicate"] == cell["replicate"]]
        assert len({r["source_row"] for r in test}) == 20

        def worst_two(name):
            return {r["row"] for r in sorted(test, key=lambda x: -float(x[name]))[:2]}

        for method in summary["recall"]:
            assert float(cell[method]) == len(worst_two("instability") & worst_two(method)) / 2
