import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("xgboost")
from boostpaths import length_check as lc


def test_separated_calibration_and_validation_and_common_data():
    cfg = json.loads(Path("experiments/012.json").read_text())
    cfg.update(seed=9876543, train=110, calibration=100, queries=130, validation=80)
    blocks = lc.panel(cfg, "linear", 0)
    assert len(set(map(tuple, np.vstack([v.X for v in blocks[:4]])))) == 420
    assert np.array_equal(np.sort(blocks[4]), np.arange(cfg["train"]))
    settings = json.loads(Path("experiments/010.json").read_text())
    for profile in settings["profiles"]:
        profile["rounds"] = 4
    trials, scores = lc.task((cfg, settings, "linear", 0))
    assert len(trials) == 48 and len(scores) == 8
    for s in scores:
        same = [t for t in trials if t["method"] == s["method"] and t["noise"] == s["noise"]]
        assert s["trial"] == min(same, key=lambda x: (x["val_loss"], x["trial"]))["trial"]
        assert s["expected"] > 0 and s["calibrated"] > 0
