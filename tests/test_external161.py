import json

import numpy as np
import pytest

from research.external161 import run


def synthetic(n=400):
    x = np.random.default_rng(42).standard_normal((n, 6))
    y = (x[:, 0]*x[:, 1]+x[:, 3]-.4*x[:, 5] > 0).astype(np.int64)
    return x[60:], y[60:], x[:60], y[:60], np.arange(60, n-60), np.arange(60), np.array([0, 1, 1, 2, 3, 4])


def test_synthetic_end_to_end_and_changed_identities(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "CAP", 3)
    data = synthetic()
    names = ["left", "right"]
    meta = {k: run.metadata(k, data) for k in names}
    (tmp_path/"protocol.json").write_text(json.dumps(dict(order=names, data=meta)))
    rows = [run.measure(k, s, m, data, 3) for k, s, m in run.jobs()]
    results = run.tables(rows)
    assert len(results["tasks"]) == 12
    assert len(results["effects"]) == 20
    assert int(results["decision"].fits.iloc[0]) == 24
    assert results["means"].group_error.max() < 1e-10
    for changed in (dict(data_hash="bad"), dict(groups=1), dict(weights=[1]), dict(seed=0)):
        with pytest.raises(ValueError):
            run.tables([dict(rows[0], **changed), *rows[1:]])
    rows[0]["attribution"]["oracle"]["groups"]["error"] = 1.
    with pytest.raises(ValueError):
        run.tables(rows)


def test_invalid_training_arrays():
    x, y, test, yt, tr, val, groups = synthetic()
    for data in ((x, y, test, yt, tr, tr, groups), (x, y, x, yt, tr, val, groups),
                 (x, y, test, yt, tr, val, groups*0), (x, y, test, yt*0, tr, val, groups)):
        with pytest.raises(ValueError):
            run.metadata("invalid", data)
