"""Synthetic, independent of the existence and contents of the held-out panel."""
import gzip
import json
from copy import deepcopy
from hashlib import sha256

from research.external101 import run as r
from research.holdout100 import bench
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t


class Linear:
    def __init__(self, coefs):
        self.coefs = np.asarray(coefs)

    def decision_function(self, x):
        return 2. + x @ self.coefs

    def explain(self, x, reference, groups=None):
        values = (x-reference)*self.coefs
        if groups is not None:
            values = np.column_stack([values[:, groups == j].sum(axis=1)
                                     for j in np.unique(groups)])
        return float(self.decision_function(reference)), values


def toy():
    rng = np.random.default_rng(132)
    return (rng.normal(size=(120, 6)), rng.permutation([1, 0]*60),
            rng.normal(size=(34, 6)), np.tile([0, 1], 17))


def test_paired_with_079_design_and_scores():
    x, y, test, _ = toy()
    sample = test[:32]
    d = r.design("toy", x, test, np.arange(6))
    old = r.a.make_design("toy", x, sample)
    for key in vars(d):
        np.testing.assert_array_equal(getattr(d, key), getattr(old, key))
    model = Linear([1., 2., -2., 4., 1., 2.])
    e = r.collect("toy", r.SEEDS[0], "tail", model, x, y, test, d.groups)
    assert e["raw_hash"] == r.source.digest(model.decision_function(test))
    f, b, halves = r.a.contributions(model.decision_function, sample, x, d)
    phi = (sample-x[d.background].mean(axis=0))*model.coefs
    np.testing.assert_allclose(halves.mean(axis=1), phi, atol=1e-12)
    assert e["scores_hash"] == r.source.digest(f, b, halves)
    assert e["size_sum"] == pytest.approx(r.a.compactness(phi)[0]*32*6)
    assert e["permutation_gap"] < 1e-10
    assert e["column_gap"] == 0.
    changes = r.a.deletion(model.decision_function, f, sample, x, old, phi)
    assert e["mask_points"]/(32*128) == r.a.mask_scores(changes)[0]
    assert e["mask_points"] == e["exact_points"]
    assert all(v["error"] < 1e-12 for v in e["oracle"].values())
    with pytest.raises(ValueError):
        r.design("toy", x, test, np.array([1, 1, 1, 2, 3, 5]))


@pytest.mark.parametrize("g,n", [(1, 34), (2, 34), (3, 34), (4, 31), (4, 32), (6, 34)])
def test_constant_explanation_and_eligibility(g, n):
    x, y, test, _ = toy()
    e = r.collect("toy", r.SEEDS[0], "tail", Linear(np.zeros(6)), x, y,
                  test[:n], np.arange(6) % g)
    assert e["eligible"] == (g >= 4 and n >= 32)
    assert e["size_sum"] == e["exact_size"] == min(n, 32)*g
    assert e["active"] == e["exact_active"] == 0
    row = dict(task="toy", model="tail", features=6, n_test=n, explain=e)
    pair = r.pair(row, row)
    assert np.isnan(pair["active_fraction90"])
    assert pair["fraction90"] == pair["exact_fraction90"] == 1.
    if not e["eligible"]:
        assert "top3" not in pair and "mask_win" not in pair and "top" not in e
        return
    assert pair["top3"] == pair["exact_top3"] == pair["full_pairs"] == 0
    assert pair["mask_win"] == pair["exact_mask_win"] == .5
    assert np.isnan(pair["permutation_l1"]) and np.isnan(pair["full_top3"])


def test_partial_overlap_and_ties():
    left = r.triples(np.array([[0., .5, -.5, 0.], [1., 0., 2., -3.], [0.]*4]))
    right = r.triples(np.array([[0., -.5, -.5, r.a.EPS], [1., 4., 0., -3.], [0.]*4]))
    np.testing.assert_array_equal(left, [[2, -3, 0], [-4, 3, 1], [0]*3])
    assert r.agreement(left, right) == (4, 3, 1, 2)
    assert r.compactness(np.array([[.9, .1, 0.], [0., 0., 0.]])) == (4, 1)


def test_direction_and_distinct_bonferroni_families():
    rows = []
    for i in range(20):
        for name in r.MODELS:
            delta = (.01 if i % 2 else -.01) if name == "tail" else 0
            rows.append(dict(task=str(i), model=name, eligible=True, fraction90=.5+delta,
                             top3=.75, mask_win=.5 if name == "tail" else .55))
    rows.append(dict(task="small", model="tail", eligible=False, fraction90=1.))
    effects = r.bounds(pd.DataFrame(rows))
    assert effects.family.value_counts().to_dict() == {"libraries": 9, "internal": 3}
    for row in effects.itertuples():
        m = 9 if row.family == "libraries" else 3
        assert row.tasks == 20 and row.critical == pytest.approx(t.isf(.05/m, 19))
        assert not row.family_pass
        if row.metric == "fraction90":
            assert row.upper == pytest.approx(t.isf(.05/m, 19)*.01/np.sqrt(19))
            assert row.pass_3pp and row.better == row.worse == 10
        elif row.metric == "mask_win":
            assert row.upper == pytest.approx(.05) and not row.pass_3pp
        else:
            assert row.upper == 0 and not row.pass_0pp


def test_synthetic_archive_and_replay(monkeypatch, tmp_path):
    """Run the real loader interface, fitted-archive hook, and refit comparison."""
    x, y, test, yt = toy()
    groups = np.array([1, 0, 3, 2, 1, 0])
    stamp = "a"*64

    def prepare(task, seed, categorical):
        assert seed == 100011 and not categorical
        tr, val = r.split(x, y, seed)
        meta = dict(task=task, seed=seed, n_train=len(x), n_test=len(test), features=6,
                    groups=4, categorical=0, data_hash=r.source.digest(x, y, test, yt),
                    rows_hash=r.source.digest(y, yt), groups_hash=r.source.digest(groups),
                    split_hash=r.source.digest(tr, val), native_hash=r.source.digest(x))
        return meta, (x, y, test, yt, tr, val, groups, None), None

    monkeypatch.setattr(bench, "prepare", prepare)
    monkeypatch.setattr(r, "PRIOR", tmp_path)
    monkeypatch.setattr(r, "ROOT", tmp_path/"101")
    monkeypatch.setattr(r, "CACHE", tmp_path/"cache")
    monkeypatch.setattr(r, "ARCHIVE", r.ROOT/"runs.jsonl.gz")
    config = dict(tasks=["a", "b"], categorical_tasks=[])
    monkeypatch.setattr(bench, "locked", lambda training: (config, stamp))
    r.freeze()
    registry, version, prior = r.locked(True)
    assert set(registry) == {"a", "b"} and prior == stamp
    with pytest.raises(FileExistsError):
        r.freeze()

    def fit(name, x, y, tr, val, seed, **kwargs):
        model = Linear([1., 2., -2., 4., 1., seed % 10])
        info = dict(rounds=[1]*6, weights=[1/6]*6, evaluated=[1]*6, curves_hash="b"*64)
        if name == "tail":
            info.update(gap=1e-8, iterations=10, tail_hash="c"*64)
        return model, info

    monkeypatch.setattr(bench, "fit", fit)
    rows = []
    for task in registry:
        meta, inputs, _ = prepare(task, r.SEEDS[0], False)
        for name in r.MODELS:
            row = bench.measure(name, inputs, meta, prior)
            bench.validate(row, prior)
            rows.append(row)
    path = tmp_path/"runs.jsonl.gz"
    path.write_bytes(gzip.compress(b"".join(map(r.encode, rows))))
    checks = {"protocol.json": prior, path.name: sha256(path.read_bytes()).hexdigest()}
    (tmp_path/"checksums.json").write_bytes(r.encode(checks))
    first = r.first_rows(prior)
    r.CACHE.mkdir()
    second = [row for task in registry for row in r.fit_task(
        task, registry[task], r.SEEDS[1:], version, False)]
    replay = [row for task in registry for row in r.fit_task(
        task, registry[task], r.SEEDS, version, True)]
    assert sorted(first+second, key=lambda x: (x["task"], x["seed"])) == replay
    tables = r.tables(first+second, registry)
    restored = r.tables(json.loads(r.encode(replay)), registry)
    for key in r.TABLES:
        pd.testing.assert_frame_equal(tables[key].reset_index(drop=True),
                                      restored[key].reset_index(drop=True))
    for key in ("design_hash", "raw_hash"):
        changed = deepcopy(first)
        changed[0]["explain"][key] = "d"*64
        with pytest.raises(ValueError, match="Unpaired"):
            r.tables(changed+second, registry)
    with pytest.raises(ValueError, match="Missing"):
        r.tables(first+second[:-1], registry)
    with pytest.raises(ValueError, match="Unexpected"):
        r.tables(first+second+second[:1], registry)


@pytest.mark.parametrize("name", r.OWN)
def test_real_six_paths_against_coalitions(name):
    from boostpaths.tail import TailBoost
    from boostpaths.compact_six import CompactBoostSix

    x, y, test, _ = toy()
    groups = np.array([1, 0, 3, 2, 1, 0])
    cls = TailBoost if name == "tail" else CompactBoostSix
    _, val = r.split(x, y, 100011)
    model = cls(n_estimators=8, random_state=100011).fit(x, y, validation_indices=val)
    result = r.collect("toy", 100011, name, model, x, y, test, groups)
    assert result["group_error"] < 1e-10
    for kind, width in [("groups", 4), ("columns", 6)]:
        assert result["oracle"][kind]["changed"] == width
        assert result["oracle"][kind]["error"] < 1e-10
