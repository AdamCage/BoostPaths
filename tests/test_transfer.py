import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths import cycle2, transfer
from boostpaths.transfer_metrics import summarize


@pytest.fixture
def cfg():
    return json.loads(Path("experiments/005.json").read_text(encoding="utf-8"))


def test_source_excludes_both_axes(cfg):
    assert len(transfer.panels(cfg)) == 96
    for d, a, n, r in transfer.panels(cfg):
        sources = transfer.source_keys(cfg, (d, a, n, r))
        assert len(set(sources)) == 6
        assert all(t != d and b != a and m == n and i == r for t, b, m, i in sources)
        assert len(transfer.source_keys(cfg, (None, a, 700, r))) == 8


def test_rank_transformation():
    ranked = transfer.ranks([[5, 1], [6, 1], [6, 1], [9, 1]])
    np.testing.assert_array_equal(ranked, [[.125, .5], [.5, .5], [.5, .5], [.875, .5]])
    with pytest.raises(ValueError):
        transfer.ranks([1, np.nan])


def test_pairing_and_holdout(cfg):
    ids = transfer.sampling(cfg, ("german", "catboost", 300, 0), 1000)
    other = transfer.sampling(cfg, ("german", "xgboost", 300, 0), 1000)
    for a, b in zip(ids, other, strict=True):
        np.testing.assert_array_equal(a, b)
    tr, te, *_ = transfer.sampling(cfg, ("german", "lightgbm", 700, 0), 1000)
    assert set(tr).isdisjoint(te)
    np.testing.assert_array_equal(ids[0], tr[:300])
    np.testing.assert_array_equal(ids[1], te)


def test_locks_and_evidence(tmp_path, monkeypatch, cfg):
    cycle2.freeze("005", tmp_path)
    assert cycle2.check_plan("005", tmp_path)[0] == cfg
    with pytest.raises(ValueError):
        cycle2.freeze("005", tmp_path)
    monkeypatch.setattr(cycle2, "plan", lambda _: (cfg, {"protocol_sha256": "changed"}))
    with pytest.raises(ValueError, match="Frozen inputs"):
        cycle2.check_plan("005", tmp_path)


def test_small_end_to_end_and_corruption(cfg, tmp_path):
    pytest.importorskip("xgboost")
    cfg.update(datasets=["german", "banknote"], algorithms=["catboost", "xgboost"],
               sizes=[100], queries=30, refits=4, replicates=1, iterations=5,
               regressor={"n_estimators": 3, "min_samples_leaf": 2})
    result = transfer.run(cfg, tmp_path, jobs=2)
    assert result == transfer.verify(cfg, tmp_path)
    assert result["groups"] == 4
    with pytest.raises(ValueError, match="Incomplete panel"):
        summarize(cfg, [])
    scores = tmp_path / "scores.csv"
    original = scores.read_bytes()
    lines = original.splitlines(keepends=True)
    lines[1] = lines[2]
    scores.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="order"):
        transfer.verify(cfg, tmp_path)
    scores.write_bytes(original)
    with (tmp_path / "metrics.csv").open("a", encoding="utf-8") as file:
        file.write("wrong\n")
    with pytest.raises(ValueError, match="metrics differ"):
        transfer.verify(cfg, tmp_path)
