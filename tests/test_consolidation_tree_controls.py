"""Blinded tree controls, with no reads of study data."""
import io
import json

import numpy as np
import pytest

from research.consolidation import tree_controls as tc


def fixture():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((512, 6))
    y = (x[:, 0]*x[:, 1]+rng.standard_normal(512) > 0.).astype(int)
    x[::17, 0] = np.nan

    def part(i, j):
        return dict(x=x[i:j], y=y[i:j], g=np.arange(i, j)//2)

    meta = dict(task="fixture", panel="D", family="toy", fold=0, cats=[],
                n=[384, 96, 32], p=6, temporal=False)
    return meta, part(0, 384), part(384, 480), {"x": x[480:]}


def test_cost_cap_and_node_matching():
    curves = {"shared248": dict(nodes=[1, 3, 5], cpu=[.1, .2, .4]),
              "local248": dict(nodes=[3, 6, 9], cpu=[.1, .3, .5])}
    assert tc.prefixes(curves, "nodes") == (5, {"shared248": (3, 5), "local248": (2, 6)})
    assert tc.prefixes(curves, "cpu") == (.4, {"shared248": (3, .4), "local248": (2, .3)})


def test_logit_l2_fixed_routes_and_telescope():
    meta, train, _, _ = fixture()
    x = tc.adapters.Encoder().fit(train["x"]).transform(train["x"])
    y = train["y"]
    for arm, k in (("free252", 0.), ("prior252", .05)):
        model = tc.fit(arm, x, y, 10)
        replay, info = tc.refit_fixed(model, x, y, k)
        assert info["max_update_difference"] < 1e-10
        assert info["telescoping_error"] < 1e-10
        np.testing.assert_allclose(model.decision_function(x), replay.decision_function(x), atol=1e-10)
    swapped, _ = tc.refit_fixed(model, x, y, 0.)
    np.testing.assert_array_equal(model.rules_, swapped.rules_)
    assert np.abs(model.decision_function(x)-swapped.decision_function(x)).max() > 1e-5


def test_sealed_models_and_independent_calibration(monkeypatch, tmp_path):
    meta, train, valid, query = fixture()
    monkeypatch.setattr(tc, "HOME", tmp_path)
    monkeypatch.setattr(tc, "MAX_REPEATS", 2)
    encoder, models, rows = tc.train_all(meta, train, valid, rounds=6)
    assert set(models) == set(tc.ARMS)
    assert rows["free252"]["rule_hash"] == rows["prior_fixed"]["rule_hash"]
    assert rows["free252"]["rule_hash"] == rows["shared248"]["rule_hash"]
    assert rows["local248"]["splits"] != rows["shared248"]["splits"]
    blob = tc.pack(meta, "plan", encoder, models, rows)
    restored, checked, summary = tc.restore(io.BytesIO(blob))
    assert json.loads(tc.encode(rows)) == summary["models"]
    for a, m in models.items():
        np.testing.assert_array_equal(m.decision_function(encoder.transform(query["x"])),
                                      checked[a].decision_function(restored.transform(query["x"])))
    tc.publish(tc.path_for(meta, "plan"), blob)
    rec = tc.record(meta, "plan")
    assert set(rec["models"]) == set(tc.ARMS)
    with pytest.raises(PermissionError):
        list(tc.predict_fold(meta, valid, "plan"))
    ledger = list(tc.predict_fold(meta, query, "plan"))
    assert len(ledger) == 2*len(tc.ARMS)
    assert ledger == list(tc.predict_fold(meta, query, "plan", replay=True))
    for r in ledger:
        a, suffix = r["method"].rsplit("_", 1)
        f = models[a].decision_function(encoder.transform(query["x"]))
        if suffix == "cal":
            f = rows[a]["slope"]*f+rows[a]["offset"]
        np.testing.assert_array_equal(np.load(tmp_path/r["filename"]), f)
    (tmp_path/ledger[-1]["filename"]).write_bytes(b"damage")
    with pytest.raises(ValueError):
        list(tc.predict_fold(meta, query, "plan"))


def test_wrong_roster_rejected():
    meta, train, valid, _ = fixture()
    with pytest.raises(ValueError):
        tc.train_all(dict(meta, cats=[1]), train, valid, rounds=1)
    with pytest.raises(ValueError):
        tc.train_all(dict(meta, panel="S"), train, valid, rounds=1)
