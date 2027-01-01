from hashlib import sha256
import json

import numpy as np
import pytest

from research.carte258 import ledger as l, measure, run
from research.loom257 import run as original


def fixture_data(folder):
    rng = np.random.default_rng(42)
    a, b = rng.integers(1, 21, size=580), rng.integers(1, 5, size=580)
    x = np.column_stack((a, b, rng.normal(size=580)))
    y = (rng.normal(size=580)+0.4*x[:, 2]+(a % 3 == b)-0.25 > 0).astype(np.int64)
    x[405::3, 0] = 0
    info = dict(width=3, groups_x=[0, 1, 2], cats=[0, 1], sha256=[], n=[400, 100, 80])
    (folder/"arrays").mkdir()
    for i, ids in enumerate((slice(None, 400), slice(400, 500), slice(500, None))):
        dest = folder/"arrays"/f"synth-0-{i}.npz"
        np.savez(dest, x=x[ids], y=y[ids])
        info["sha256"].append(sha256(dest.read_bytes()).hexdigest())
    return info


@pytest.mark.parametrize("m", l.MODES)
def test_complete_job(m, tmp_path, monkeypatch):
    monkeypatch.setattr(l, "CACHE", tmp_path)
    info = fixture_data(tmp_path)
    k = ("synth", 0, m)
    grid = original.grid(m.removeprefix("rank_"), 400)
    trial = json.loads(l.encode(run.job(k, grid, info)))
    l.validate(trial, grid)
    rules = dict(mean=list(range(6)), first=[0])
    score = run.job(k, grid, info, (trial["paths"], rules))
    assert score["results"]["mean"]["display"]["error"] < 1.e-8
    assert score["scores"][0] == score["results"]["first"]["score"]
    if m == "loom":
        assert score["cross"] < 1.e-8
    with pytest.raises(ValueError, match="Refit changed"):
        run.job(k, grid[:1], info, ([], rules))


def test_select_does_not_read_external_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(l, "CACHE", tmp_path)
    info = fixture_data(tmp_path)
    (tmp_path/"arrays"/"synth-0-2.npz").write_bytes(b"unavailable")
    grid = original.grid("loom", 400)[:1]
    result = run.job(("synth", 0, "loom"), grid, info)
    with pytest.raises(ValueError, match="Changed role"):
        run.job(("synth", 0, "loom"), grid, info, (result["paths"], {"first": [0]}))


def test_insertion_and_stability():
    x = np.tile([5., -2., 1.], (32, 1))
    refs = np.zeros((8, 3))
    game = measure.display(np.zeros(8), np.tile(x, (8, 1, 1)), x.sum(1), x, refs, "design",
                           lambda a: a.sum(1), 0.)
    assert game["k"] == 2 and game["relative"] == .25
    assert game["fixed10"] == game["free10"] == 32
    assert game["size"] == 32*3
    assert game["error"] == 0.


def test_equal_magnitudes_are_unstable():
    assert measure.retained(np.ones((8, 32, 3)), np.zeros(8), 2, True) == 0


def test_training_dictionary_must_be_contiguous():
    with pytest.raises(ValueError, match="Training ranks"):
        run.Schema(np.array([[1], [3]]), dict(groups_x=[0], cats=[0]))
