"""Independent checks for the limited historical-label study (019)."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from boostpaths import historical_budget as study
from boostpaths import rollout as rt
from boostpaths.cli import sha

ROOT = Path("results/019")
CFG, BASIS = study.io.snapshot("019")
METHODS = ("scaled", "context", "ordered", "permuted", "challenger", "ratio", "score", "step", "amount")
KEYS = list(product(CFG["algorithms"], range(32), ("null", "new", "repeat", "fade"),
                    ("original", "double")))
BUDGETS = (75, 150, 300, 600)


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def test_metadata_and_masked_outcomes():
    lock = ROOT / "protocol.lock.json"
    frozen = study.io.read(lock)
    assert all(frozen[k] == v for k, v in BASIS.items())
    manifest = study.io.read(ROOT / "manifest.json")
    assert manifest["protocol_sha256"] == frozen["protocol_sha256"]
    assert sha(lock) == manifest["protocol_lock_sha256"]
    for file, value in manifest["files"].items():
        assert sha(ROOT / file) == value
    assert CFG["seed"] != study.io.snapshot("018")[0]["seed"]
    for rep in range(32):
        data = rt.archive(CFG, rep, 1)
        assert not np.intersect1d(data.source.x[:, -1], data.future.x[:, -1]).size
        assert not np.intersect1d(data.early.x[:, -1], data.future.x[:, -1]).size
        assert not np.intersect1d(data.recent.x[:, -1], data.future.x[:, -1]).size


def test_logistic_reference_and_prefix_isolation(monkeypatch):
    data = rt.archive(CFG, 2, 1)
    y = data.source_y[:75].copy()
    query = study.scaled_requests(data.future, 2)
    assert np.all(data.future.amount == query.amount)
    assert np.all(2*data.future.revenue == query.revenue)
    np.testing.assert_array_equal(query.x[:, 2:], data.future.x[:, 2:])
    np.testing.assert_allclose(query.x[:, 1], query.x[:, 0]+query.x[:, 2])
    np.testing.assert_allclose(query.x[:, 0], data.future.x[:, 0]/2)

    def forbidden(*args, **kwargs):
        pytest.fail("The challenger must not use the simulator")

    monkeypatch.setattr(rt, "probability", forbidden)
    monkeypatch.setattr(rt, "outcomes", forbidden)
    a = study.challenger(CFG, data.source, y, query)
    x = np.column_stack([data.source.x[:75], data.source.amount[:75]/12.5])
    z = np.column_stack([query.x, query.amount/25.])
    mu, sigma = x.mean(axis=0), x.std(axis=0)
    model = LogisticRegression(**CFG["logistic"]).fit((x-mu)/sigma, y)
    expected = model.predict_proba((z-mu)/sigma)[:, 1]
    np.testing.assert_allclose(a, expected, rtol=0, atol=1e-8)
    data.source.x[75:] = -100.
    data.source.amount[75:] = 1.e8
    b = study.challenger(CFG, data.source, y, query)
    np.testing.assert_array_equal(a, b)
    for label in (0, 1):
        p = study.challenger(CFG, data.source, np.full(75, label), query)
        np.testing.assert_allclose(p, (75*label+1)/77)
    for bad in ([], [.12], [0, 1, 2], np.zeros(601)):
        with pytest.raises(ValueError):
            study.challenger(CFG, data.source, np.array(bad), query)


@pytest.fixture(scope="module")
def published():
    result = {}
    for name, fields in [("panels", ("p", "q", "amount", "ratio", "step")),
                         ("orders", ("truth", *METHODS)), ("predictions", ("challenger", "signed"))]:
        with np.load(ROOT/f"{name}.npz", allow_pickle=False) as archive:
            assert tuple(archive["columns"]) == fields
            result[name] = archive["data"]
            assert np.isfinite(result[name]).all()
    return result


def test_paired_companies_and_stored_predictions(published):
    panels = published["panels"]
    predictions = published["predictions"]
    assert panels.shape == (768, 400, 5)
    assert predictions.shape == (3072, 400, 2)
    shift = read("shift")
    assert len(shift) == len(KEYS)
    query, maxima = {}, {}
    for rep in range(32):
        q = rt.requests(CFG, rep, 4)
        query[rep, "original"], query[rep, "double"] = q, study.scaled_requests(q, 2.)
        maxima[rep] = rt.requests(CFG, rep, 2).x[:, 0].max()
    references = {}
    for i, (row, key) in enumerate(zip(shift, KEYS, strict=True)):
        alg, rep, world, scale = key
        assert (row["algorithm"], int(row["replicate"]), row["world"], row["scale"]) == key
        r = query[rep, scale]
        p, q, amount, ratio, step = panels[i].T
        assert np.all((0 <= q) & (q <= 1))
        np.testing.assert_allclose(p, rt.probability(r, CFG["worlds"][world]))
        np.testing.assert_allclose(amount, r.amount)
        np.testing.assert_allclose(ratio, r.amount/r.revenue)
        np.testing.assert_allclose(step, (r.amount-25)/r.revenue)
        assert int(row["above"]) == (ratio > maxima[rep]).sum()
        assert float(row["mae"]) == pytest.approx(abs(q-p).mean())
        assert float(row["mean_ratio"]) == pytest.approx(ratio.mean())
        ref_key = (rep, CFG["worlds"][world][0], scale)
        prediction = predictions[i*4:i*4+4, :, 0]
        np.testing.assert_array_equal(prediction, references.setdefault(ref_key, prediction))
        if alg == "catboost" and rep < 2:
            data = rt.archive(CFG, rep, ref_key[1])
            for b, saved in zip(BUDGETS, prediction, strict=True):
                np.testing.assert_allclose(saved, study.challenger(CFG, data.source, data.source_y[:b], r),
                                           rtol=0, atol=1e-8)


def test_all_orders_hit_counts_and_batches(published):
    rows, small = read("metrics"), read("batches")
    orders = published["orders"]
    assert orders.shape == (3072, 10, 400)
    assert (np.sort(orders, axis=2) == np.arange(400)).all()
    assert len(rows) == len(small) == len(orders)
    for i, order in enumerate(orders):
        key = (*KEYS[i//4], BUDGETS[i%4])
        p, q, a, r, step = published["panels"][i//4].T
        rival, signed = published["predictions"][i].T
        for j, score in [(0, abs(p-q)), (3, abs(signed)), (5, abs(rival-q)),
                         (6, r), (7, q), (8, step), (9, a)]:
            expected = np.lexsort((np.arange(400), -score))
            np.testing.assert_array_equal(order[j], expected)
        for t, k in [(rows[i], 40), (small[i], 44)]:
            assert (t["algorithm"], int(t["replicate"]), t["world"], t["scale"], int(t["budget"])) == key
            assert int(t["k"]) == k
        pos = np.argsort(order, axis=1)
        correct = ((pos[1:] < 40) & (pos[0] < 40)).sum(axis=1)
        nine = pos[:, :396].reshape(len(order), 44, 9)
        winners = nine == nine.min(axis=2, keepdims=True)
        picked = (winners[1:] & winners[0]).sum(axis=(1, 2))
        assert list(correct) == [int(rows[i][name]) for name in METHODS]
        assert list(picked) == [int(small[i][name]) for name in METHODS]


def test_intervals_and_sensitivity():
    manifest = study.io.read(ROOT / "manifest.json")
    stats = manifest["outcome"]
    draws = np.random.default_rng([CFG["seed"], 999]).choice(32, size=(10000, 32))
    for name in ("metrics", "batches"):
        rows = read(name)
        table = {}
        for r in rows:
            key = r["world"], r["scale"], int(r["budget"])
            mat = table.setdefault(key, np.zeros((32, len(METHODS))))
            mat[int(r["replicate"])] += np.array([int(r[m]) for m in METHODS]) / (3*int(r["k"]))

        def compare(record, d):
            assert record["mean"] == pytest.approx(d.mean(), abs=1.e-14)
            lo, hi = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
            np.testing.assert_allclose([record["low"], record["high"]], [lo, hi], atol=1.e-14)
        for (world, scale, budget), mat in table.items():
            group = stats[name][f"{world}_{scale}_{budget}"]
            for i, method in enumerate(METHODS):
                assert group["recall"][method] == pytest.approx(mat[:, i].mean(), abs=1e-14)
                if name == "metrics":
                    if budget == 600:
                        greater = mat - table[world, scale, 75]
                        compare(stats["paired"][f"{world}_more_{scale}"][method], greater[:, i])
                    if scale == "double":
                        larger = mat - table[world, "original", budget]
                        compare(stats["paired"][f"{world}_size_{budget}"][method], larger[:, i])
            for contrast, record in group["contrasts"].items():
                a, b = [METHODS.index(m) for m in contrast.split("_")]
                compare(record, mat[:, a]-mat[:, b])
    assert manifest["primary"] == stats["metrics"]["repeat_original_600"]["contrasts"]["ordered_challenger"]
