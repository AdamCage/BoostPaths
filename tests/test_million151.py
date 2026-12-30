import json
from pathlib import Path

import numpy as np
import pytest

from research.million151 import panel, run


def test_registration_correction_is_one_line():
    files = [run.OUT/name for name in ("protocol-v1.json", "protocol.json")]
    if not all(p.is_file() for p in files):
        pytest.skip("Need both historical protocols")
    old, new = (json.loads(p.read_bytes()) for p in files)
    path = "research/million151/run.py"
    assert new["files"].pop(path) == run.series.hash_file(path)
    blob = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"bench.run.digest(", b"bench.digest(")
    assert old["files"].pop(path) == run.series.sha256(blob).hexdigest()
    assert new == old


def test_training_adapter_and_disjoint_numeric_cache(monkeypatch, tmp_path):
    a = np.random.default_rng(42).integers(0, 8, (400, len(panel.FIELDS)+2), dtype=np.uint8)
    a[:, -2] %= 2
    a[:, -1] = np.arange(len(a)) % 25
    monkeypatch.setattr(panel, "SIZE", len(a))
    monkeypatch.setattr(panel, "CACHE", tmp_path/"data.npy")
    np.save(panel.CACHE, a)
    meta = panel.details()
    x, y, test, yt, tr, val = panel.load()
    assert len(tr) == meta["inner"] and len(val) == meta["valid"] and len(test) == meta["test"]
    np.testing.assert_array_equal(x[tr], a[a[:, -1] >= 8, :-2])
    np.testing.assert_array_equal(yt, a[a[:, -1] < 4, -2])
    model, report = run.train("streamed", x, y, tr, val, 4)
    assert report["evaluated"] == [4]*6 and len(report["curves_hash"]) == 64
    assert np.isfinite(model.decision_function(test)).all()
