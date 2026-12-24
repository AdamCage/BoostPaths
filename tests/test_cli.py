import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths.cli import freeze, sha, verify, verify_plan


def test_frozen_basis_rejects_edits_and_reuse(tmp_path):
    freeze("001", tmp_path)
    verify_plan("001", tmp_path)
    with pytest.raises(ValueError, match="empty directory"):
        freeze("001", tmp_path)
    path = tmp_path / "protocol.lock.json"
    saved = json.loads(path.read_bytes())
    saved["inputs"]["experiments/001.json"] = "0"*64
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        verify_plan("001", tmp_path)


@pytest.mark.parametrize("number", ["001", "002", "003", "004"])
def test_study_record_matches_raw_data(number):
    verify(number, Path("results") / number)


def test_replayed_artifacts_are_present_and_unchanged():
    replay = json.loads(Path("results/replay.json").read_bytes())
    assert replay["all_listed_files_identical"]
    for number, item in replay["experiments"].items():
        root = Path("results") / number
        manifest = json.loads((root / "manifest.json").read_bytes())
        assert item["protocol_sha256"] == manifest["protocol_sha256"]
        expected = set(manifest["files"])
        if number == "001":
            expected |= {p.relative_to(root).as_posix() for p in (root / "panels").glob("*.npz")}
        assert expected == item["files"].keys()
        for name, checksum in item["files"].items():
            assert sha(root / name) == checksum


def test_reference_views_and_method_forecasts_are_matched():
    from boostpaths.reference import _evaluate

    cfg = json.loads(Path("experiments/004.json").read_bytes())
    with np.load("results/004/reference.npz") as file:
        raw = file["logits"]
    assert not np.array_equal(raw[:, 0], raw[:, 1])
    with pytest.raises(ValueError, match="Invalid reference"):
        _evaluate(cfg, raw[:, :1])
    _, summary = _evaluate(cfg, np.repeat(raw[:, :1], 2, axis=1))
    for k in cfg["reference_sizes"]:
        assert summary[f"overlap_{k}"] == 1
