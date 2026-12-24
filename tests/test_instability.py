import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths.checks import verify_panels
from boostpaths.cli import sha
from boostpaths.instability import METHODS, _panel, run
from boostpaths.metrics import evaluate, paired, recall, summarize


def test_recall_is_paired_top_decile_and_tiebreak_is_stable():
    assert recall(np.arange(20), np.arange(20)) == 1
    assert recall(np.arange(20), np.zeros(20)) == 0
    assert recall(np.arange(20), np.roll(np.arange(20), 1)) == .5
    with pytest.raises(ValueError):
        recall(np.zeros(9), np.zeros(9))
    with pytest.raises(ValueError):
        recall(np.full(20, np.nan), np.zeros(20))


def test_resampling_keeps_strata_and_pairs():
    stats = paired([[1, 1, 1], [-1, -1, -1]], 11, 100)
    assert stats == {"mean": 0.0, "low": 0.0, "high": 0.0}


def test_decision_rules():
    cfg = dict(worlds=["credit"], sizes=[100], replicates=2, seed=3,
               min_gain=.05, bootstrap_resamples=20)
    for increase, expected in ((.1, "advance"), (.0, "below_target"), (.05, "inconclusive")):
        rows = [dict(world="credit", n_train=100, replicate=i, method=k,
                     recall=increase if k == "full" else 0.) for i in [0, 1] for k in METHODS]
        assert summarize(cfg, rows)["decision"] == expected


def test_repeatable_separated_tasks_with_fresh_bootstraps(tmp_path):
    cfg = json.loads(Path("experiments/001.json").read_bytes())
    cfg.update(worlds=["linear"], sizes=[100], replicates=2, queries=20, refits=3)
    cfg["model"]["iterations"] = 6
    cfg["regressor"].update(n_estimators=5, min_samples_leaf=2)
    run(cfg, tmp_path, 1)
    scores = tmp_path / "scores.csv"
    record = dict(scores_sha256=sha(scores), files={"scores.csv": sha(scores)})
    verify_panels(cfg, tmp_path, record)
    copy = tmp_path / "copy.npz"
    _panel(cfg, ("linear", 100, 0), copy)
    with np.load(tmp_path / "panels/linear-100-0.npz") as original, np.load(copy) as repeat:
        assert not np.array_equal(repeat["ref_a"], repeat["ref_b"])
        for key in original.files:
            np.testing.assert_allclose(original[key], repeat[key], rtol=0, atol=1e-12)
    scores.write_bytes(scores.read_bytes().rsplit(b"\n", 2)[0])
    with pytest.raises(ValueError):
        evaluate(cfg, scores)
