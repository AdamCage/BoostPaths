"""Rebuild 044 choices with augmented least squares and paired resampling."""
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path("results/044")
WORLDS = ("consumer", "business", "proxy")
PROFILES = ("free", "conservative")
METHODS = ("tune", "base", "C")
FUTURES = ("h0", "near", "far", "noise", "dependence", "concept", "joint")
FIELDS = ("conservative", "trees", "leaves", "first_single", "energy", "A",
          "train", "train_auc", "validation", "validation_auc")


def _read(name):
    with (gzip.open if name.endswith(".gz") else open)(
            ROOT / name, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def reps():
    if not (ROOT / "manifest.json").exists() and not Path("research/044.md").exists():
        pytest.skip("044 not yet released")
    pilot = json.loads(Path("results/043/pilot.json").read_bytes())
    assert pilot["continue44"] == (pilot["reserve"] >= .00025)
    if not pilot["continue44"]:
        assert json.loads((ROOT / "summary.json").read_bytes())["histories"] == 0
        pytest.skip("044 stopped at the pilot")
    return pilot["reps"]


def _array(rows, keys):
    return np.array([[float(r[k]) for k in keys] for r in rows])


def _prediction(train, query, fields):
    X, new = [_array(data, fields) for data in (train, query)]
    y = np.abs(_array(train, ("test", "far")) @ [1., -1.])
    sd = X.std(axis=0)
    keep = sd >= 1e-12

    def transform(A):
        return np.column_stack((np.ones(len(A)), ((A - X.mean(axis=0))[:, keep] / sd[keep])))

    penalties = np.eye(1 + keep.sum())[1:]
    design = np.vstack((transform(X), penalties))
    coef = np.linalg.lstsq(design, np.r_[y, np.zeros(len(penalties))], rcond=None)[0]
    return np.maximum(0., transform(new) @ coef)


def test_frozen_selection_and_manifests(reps):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    frozen = json.loads((ROOT / "freeze.json").read_bytes())
    assert manifest["stage"] == frozen["stage"] == 44
    assert manifest["inputs"] == frozen["inputs"]
    assert set(frozen["files"]) == {"training.csv.gz", "models.json", "predictions.csv.gz",
                                     "choices.csv"}
    for path, digest in manifest["inputs"].items():
        assert sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
    for name, digest in manifest["files"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    assert frozen["files"].items() <= manifest["files"].items()
    train = _read("training.csv.gz")
    query = _read("predictions.csv.gz")
    choices = _read("choices.csv")
    assert not ({"test", "far", "target"} & query[0].keys())
    for rows, size in ((train, 24), (query, reps)):
        assert [(r["world"], int(r["rep"]), r["profile"], int(r["start"])) for r in rows] == list(
            product(WORLDS, range(size), PROFILES, range(8)))
        assert all(int(r["conservative"]) == (r["profile"] == "conservative") for r in rows)
        assert all(float(r["train_range"]) > 1e-12 for r in rows)
    assert [(r["world"], int(r["rep"]), r["profile"]) for r in choices] == list(
        product(WORLDS, range(reps), PROFILES))
    for method in METHODS:
        if method == "tune":
            scores = _array(query, ["tune"]).ravel()
        else:
            scores = _prediction(train, query, (*FIELDS, "C") if method == "C" else FIELDS)
            np.testing.assert_allclose(scores, _array(query, ["pred_" + method]).ravel(),
                                       atol=1e-11, rtol=0.)
        np.testing.assert_array_equal(scores.reshape(-1, 8).argmin(axis=1),
                                      [int(row[method]) for row in choices])


def test_fixed_starts_all_scenarios_and_complete_history_intervals(reps):
    rows = _read("periods.csv.gz")
    keys = ("world", "rep", "profile")
    records = {tuple(r[k] for k in (*keys, "start", "period")): r for r in rows}
    choices = _read("choices.csv")
    periods = ("train", "validation", "test", *FUTURES)
    expected = {(*(r[k] for k in keys), r[m], p)
                for r in choices for m in METHODS for p in periods}
    assert len(records) == len(rows) and records.keys() == expected
    means = {(r["horizon"], r["profile"], r["method"]): r for r in _read("means.csv")}
    effects = {(r["horizon"], r["profile"], r["control"], r["field"]): r
               for r in _read("contrasts.csv")}
    summary = json.loads((ROOT / "summary.json").read_bytes())
    assert summary["histories"] == 3 * reps
    for profile in ("all", *PROFILES):
        subset = [r for r in choices if profile == "all" or r["profile"] == profile]
        assert summary["changes"][profile] == dict(groups=len(subset), **{
            m: sum(r[m] != r["C"] for r in subset) for m in METHODS[:2]})

    def field(name, period):
        return np.array([[float(records[*(r[k] for k in keys), r[m], period][name])
                          for m in METHODS] for r in choices])

    train, val, test = [field("loss", k) for k in periods[:3]]
    for h in FUTURES:
        holdout = field("loss", h)
        metrics = dict(test=test, holdout=holdout, absolute=abs(holdout - test),
                       spread=np.std([train, val, test, holdout], axis=0),
                       auc_holdout=field("auc", h), collapsed=field("constant", "train"))
        for name, a in metrics.items():
            groups = a.reshape(-1, 2, 3)
            for label, x in zip(("all", *PROFILES),
                                (groups.mean(axis=1), groups[:, 0], groups[:, 1]), strict=True):
                np.testing.assert_allclose(x.mean(axis=0),
                    [float(means[h, label, m][name]) for m in METHODS], atol=1e-14, rtol=0.)
            if h != "far":
                continue
            sign = -1 if name == "auc_holdout" else 1
            key = "auc_deficit" if sign == -1 else name
            for i, control in enumerate(METHODS[:2]):
                contrast = sign * (groups[:, :, 2] - groups[:, :, i]).mean(axis=1)
                rng = np.random.default_rng(44001)
                draw = np.mean([rng.choice(world, (20000, reps)).mean(axis=1)
                                for world in np.split(contrast, 3)], axis=0)
                q = np.quantile(draw, [.025, .975, .0125, .9875, .995])
                fields = ("mean", "low", "high", "low4", "upper4", "upper10")
                row = effects[h, "all", control, key]
                assert all(summary["primary"][control][key][k] == float(row[k]) for k in fields)
                np.testing.assert_allclose([contrast.mean(), *q], [float(row[k]) for k in fields],
                                           atol=1e-14, rtol=0.)
    both = list(summary["primary"].values())
    assert summary["useful"] == all(d["holdout"]["upper4"] < -.00025 and
                                    d["test"]["upper4"] < .002 for d in both)
    assert summary["useful_far_excluded"] == any(d["holdout"]["low4"] >= -.00025 for d in both)
    assert summary["stable"] == all(
        d["spread"]["upper10"] < 0 and d["absolute"]["upper10"] < 0
        and d["test"]["upper10"] < .002 and d["holdout"]["upper10"] < .002
        and d["auc_deficit"]["upper10"] < .005 and d["collapsed"]["mean"] <= 0
        for d in both)


def test_selection_does_not_draw_panel_3_futures(monkeypatch):
    pytest.importorskip("lightgbm")
    from boostpaths import early_selection as s

    def forbidden(*args, **kwargs):
        pytest.fail("Panel 3 future requested during selection")

    monkeypatch.setattr(s.ec, "past", lambda *args: {})
    monkeypatch.setattr(s.ec, "fit", lambda *args: {k: list(range(8)) for k in PROFILES})
    monkeypatch.setattr(s.ec, "futures", forbidden)
    monkeypatch.setattr(s, "features", lambda item, blocks: {"start": item})
    assert len(s.describe((3, "proxy", 0))) == 16
