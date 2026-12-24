import csv
import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths import shift


@pytest.fixture
def cfg():
    config = json.loads((Path(__file__).parents[1] / "experiments/006.json").read_text())
    return dict(config, algorithms=["catboost"], queries=20, n_train=120, iterations=4,
                seed=31, replicates=1, refits=4, n_high=[0, 9])


def _dummy(blocks, algorithm, replicate):
    # Smoke checks the transfer boundary without consulting any experiment 005 runs.
    assert set(blocks) == set(shift._BLOCKS)
    assert all(len(a) == 20 for a in blocks.values())
    return {k: (blocks["score"][:, 2] if k == "support" else np.zeros(20))
            for k in shift._METHODS}


def test_shift_pairing(cfg):
    low, q0, _, seed, perm, boot = shift._inputs(cfg, ("catboost", 0, 0))
    high, q9, _, seed9, perm9, boot9 = shift._inputs(cfg, ("lightgbm", 0, 9))
    assert np.count_nonzero(high.amount > 25) == 9
    assert np.all(q0.amount > 25)
    assert seed == seed9 and perm == perm9
    np.testing.assert_array_equal(low.revenue, high.revenue)
    np.testing.assert_array_equal(q0.X, q9.X)
    np.testing.assert_array_equal(boot.generate_state(8), boot9.generate_state(8))
    assert shift._inputs(cfg, ("catboost", 1, 0))[3] != seed


def test_shift_aggregates_scenarios_and_refits(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(shift, "predict_external", _dummy)
    outcome = shift.run(cfg, tmp_path, jobs=1)
    assert outcome == shift.verify(cfg, tmp_path)
    assert outcome["panels"] == 2 and outcome["rows"] == 40
    with (tmp_path / "shift_rows.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 40
    assert all(not row["seed_only"] for row in rows[:20])
    assert [r["p_high"] for r in rows[:20]] == [r["p_high"] for r in rows[20:]]
    with np.load(tmp_path / "shift_panels/catboost-0-9.npz", allow_pickle=False) as data:
        for field in ("mixed", "seed_only", "rows_only"):
            expected = data[field].std(axis=0, ddof=1)
            name = "instability" if field == "mixed" else field
            np.testing.assert_allclose([float(r[name]) for r in rows[20:]], expected)
    with (tmp_path / "shift_scenarios.csv").open(encoding="utf-8") as file:
        scenarios = list(csv.DictReader(file))
    q = np.array([[float(r[f"q{x}"]) for x in cfg["amounts"]] for r in rows[20:]])
    assert int(scenarios[-1]["inversions"]) == np.sum(np.diff(q, axis=1) < -1e-12)
    assert int(scenarios[-1]["reverse"]) == np.sum(q[:, -1] - q[:, 0] < -1e-12)
    path = tmp_path / "shift_metrics.csv"
    with path.open(encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    assert len(metrics) == 7
    assert set(r["target"] for r in metrics if r["n_high"] == "9") == set(shift._TARGETS)
    assert outcome["gain"] == float(metrics[2]["gain"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write("unexpected\n")
    with pytest.raises(ValueError):
        shift.verify(cfg, tmp_path)


@pytest.mark.parametrize("algorithm", ["xgboost", "lightgbm"])
def test_extra_engines_smoke_and_archive_validation(algorithm, cfg, monkeypatch, tmp_path):
    pytest.importorskip(algorithm)
    monkeypatch.setattr(shift, "predict_external", _dummy)
    cfg.update(algorithms=[algorithm], n_high=[9])
    outcome = shift.run(cfg, tmp_path, jobs=1)
    assert outcome == shift.verify(cfg, tmp_path)
    with pytest.raises(ValueError, match="identity"):
        shift.verify(dict(cfg, seed=55), tmp_path)
    path = shift._path(tmp_path, (algorithm, 0, 9))
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["mixed"][0, 0] = np.nan
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Invalid panel array"):
        shift.verify(cfg, tmp_path)


def test_external_transfer_uses_only_other_engines_and_fixed_size(cfg, tmp_path, monkeypatch):
    # Tiny synthetic archives stand in for the source tables. No CatBoost source
    # archive exists, so inclusion of the target engine would fail this test.
    monkeypatch.chdir(tmp_path)
    source = {
        "algorithms": ["catboost", "xgboost", "lightgbm"],
        "replicates": 1, "datasets": ["a", "b"], "queries": 20,
        "seed": 91, "refits": 4, "regressor": {"n_estimators": 3},
    }
    Path("experiments").mkdir()
    Path("experiments/005.json").write_text(json.dumps(source), encoding="utf-8")
    panels = Path("results/005/panels")
    panels.mkdir(parents=True)
    rng = np.random.default_rng(128)
    for engine in ("xgboost", "lightgbm"):
        for dataset in source["datasets"]:
            inputs = {k: rng.normal(size=(20, w)) for k, w in shift.WIDTH.items()}
            np.savez(panels / f"{dataset}-{engine}-700-0.npz",
                     logits=rng.normal(size=(4, 20)), **inputs)
    result = shift.run(cfg, tmp_path, jobs=2)
    assert result == shift.verify(cfg, tmp_path)
