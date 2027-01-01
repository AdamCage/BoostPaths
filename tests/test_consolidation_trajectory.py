"""Entire trajectory lifecycle on synthetic features. No external answers required."""
import json

import numpy as np
import pytest

pytest.importorskip("numba")

from boostpaths import trajectory as hist
from research.consolidation import trajectory as tr


def fixture(seed=593):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(144, 9))
    x[:, -1] = 3.0
    y = (x[:, 0] + x[:, 1]*x[:, 2] > .8).astype(np.int64)
    g = np.arange(len(y))
    return x, y, g


def test_original_profile_and_exact_transfer():
    settings = json.loads((tr.ROOT / "experiments/010.json").read_bytes())
    fixed = json.loads((tr.ROOT / "experiments/013.json").read_bytes())["fixed_profile"]
    config = dict(settings["profiles"][fixed])
    level = config.pop("level")
    config.update({k: settings[k] for k in ("depth", "n_bins", "min_rows")})
    assert config == tr.PROFILE
    x, y, _ = fixture()
    for mode, value in tr.LAM.items():
        assert value == settings["strengths"][mode][level]
        start, adapted = tr.fit_model(mode, x, y)
        assert start == 0.
        original = hist.fit(x, y, mode=mode, lam=value, **config)
        np.testing.assert_array_equal(original.margin(x), adapted.margin(x))
    standard = hist.fit(x, y, **config)
    shifted = tr.initial_model(x, y, 0.)
    np.testing.assert_array_equal(standard.features, shifted.features)
    np.testing.assert_array_equal(standard.borders, shifted.borders)
    np.testing.assert_array_equal(standard.values, shifted.values)
    start, prior = tr.fit_model("prior", x, y)
    assert start == pytest.approx(np.log(y.mean()/(1-y.mean())))
    assert not np.array_equal(prior.margin(x) + start, standard.margin(x))


def test_prior_intercept_constant_features_and_noise():
    x, y, _ = fixture()
    x[:] = 1.
    start, model = tr.fit_model("prior", x, y)
    np.testing.assert_allclose(start + model.margin(x), np.log(y.mean()/(1-y.mean())))
    meta = dict(task="fixture", fold=0)
    labels = y.copy()
    noisy = tr.flip(meta, y)
    assert np.sum(noisy != y) == len(y)//5
    np.testing.assert_array_equal(noisy, tr.flip(meta, y))
    np.testing.assert_array_equal(y, labels)


def stages(tmp_path, monkeypatch):
    x, y, g = fixture()
    x[1, 0] = x[-2, 1] = np.nan
    roles = dict(train=dict(x=x[:80], y=y[:80], g=g[:80]),
                 valid=dict(x=x[80:120], y=y[80:120], g=g[80:120]),
                 query=dict(x=x[120:], g=g[120:]))
    meta = dict(task="fixture", family="synthetic", fold=2, panel="D", temporal=False,
                n=[80, 40, 24], cats=[], files={k: k for k in roles})
    for name in ("PLAN", "LOCK", "LEDGER", "MANIFEST", "HOME"):
        monkeypatch.setattr(tr, name, tmp_path / name)
    monkeypatch.setattr(tr, "jobs", lambda: [meta])
    monkeypatch.setattr(tr, "plan", lambda: dict(jobs=[meta], arms=tr.ARMS, outputs=tr.SUFFIXES))
    requested = []

    def read(record, role):
        assert record == meta
        assert role in roles
        if role == "query":
            assert tr.LOCK.is_file()
        requested.append(role)
        return roles[role]

    monkeypatch.setattr(tr.data, "read", read)
    return meta, requested, roles


def test_resume_lock_predict_and_verify(tmp_path, monkeypatch):
    meta, requested, roles = stages(tmp_path, monkeypatch)
    frozen = tr.publish(tr.PLAN, tr.encode(tr.plan()))
    assert tr.check_plan() == frozen
    with pytest.raises(FileNotFoundError):
        tr.predict_all(frozen)
    first = tr.train_arm(meta, roles["train"], roles["valid"], "length", frozen, 0)
    with pytest.raises(FileNotFoundError):
        tr.lock(frozen)
    tr.train_fold(meta, frozen)
    assert tr.record(meta, "length", frozen) == first
    assert requested == ["train", "valid"]
    tr.publish(tr.LOCK, tr.encode(tr.lock(frozen)))
    with pytest.raises(PermissionError):
        tr.predict_arm(meta, first, dict(y=np.ones(24)), "raw")
    with pytest.raises(ValueError, match="frozen"):
        tr.publish(tr.LOCK, b"overwrite")
    blob = tr.predict_all(frozen)
    assert len(blob.splitlines()) == 2*len(tr.ARMS)
    assert tr.predict_all(frozen) == blob
    tr.publish(tr.LEDGER, blob)
    tr.publish(tr.MANIFEST, tr.encode({p.name: tr.data.sha(p)
                                      for p in (tr.PLAN, tr.LOCK, tr.LEDGER)}))
    tr.verify()
    tr.verify(replay=True)
    entries = [json.loads(line) for line in blob.splitlines()]
    for arm in tr.ARMS:
        raw, cal = [np.load(tr.HOME / r["filename"]) for r in entries
                    if r["method"] in (arm+"_raw", arm+"_cal")]
        row = tr.record(meta, arm, frozen)
        assert row["status"] == "ok"
        np.testing.assert_array_equal(row["slope"]*raw + row["intercept"], cal)
    # A missing arm must fail even if the outer checksum was updated.
    tr.LEDGER.write_bytes(tr.encode(entries[0]) + b"".join(map(tr.encode, entries[:-1])))
    tr.MANIFEST.write_bytes(tr.encode({p.name: tr.data.sha(p)
                                       for p in (tr.PLAN, tr.LOCK, tr.LEDGER)}))
    with pytest.raises(ValueError, match="Missing or repeated"):
        tr.verify()
    (tr.HOME / entries[0]["filename"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cache"):
        tr.predict_all(frozen)
    (tr.HOME / "fit" / (first["key"] + ".npz")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cache"):
        tr.train_fold(meta, frozen)


def test_overlap_rejected_before_training(tmp_path, monkeypatch):
    meta, _, roles = stages(tmp_path, monkeypatch)
    roles["valid"]["g"][0] = roles["train"]["g"][0]
    with pytest.raises(ValueError, match="overlap"):
        tr.train_fold(meta, "synthetic")
    assert not tr.HOME.exists()
