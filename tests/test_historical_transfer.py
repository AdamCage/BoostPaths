"""Protocol 018. Recompute the published rankings, hit counts, and paired summaries."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from boostpaths.cli import sha
from boostpaths.rollout import requests
from boostpaths.rollout_io import snapshot

ROOT = Path("results/018")
CFG, BASIS = snapshot("018")
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
METHODS = ("model", "raw", "scaled", "context", "leaves", "bag", "ordered", "permuted",
           "naive", "ratio", "score", "step", "amount")
ALGORITHMS = ("catboost", "xgboost", "lightgbm")
WORLDS = ("null", "new", "repeat", "fade")
KEYS = list(product(ALGORITHMS, range(48), WORLDS))


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def arrays():
    columns = ("q", "p", "amount", "ratio", "total_ratio", "typical", "context", "ordered")
    ranks = ("truth", *METHODS)
    files = {
        "sources": ((288, 600, 4), ("q", "y", "amount", "ratio")),
        "early_panels": ((576, 9, 8), columns), "early_orders": ((576, 14, 9), ranks),
        "panels": ((1152, 400, 8), columns), "orders": ((1152, 14, 400), ranks),
    }
    out = {}
    for key, (shape, fields) in files.items():
        with np.load(ROOT / f"{key}.npz", allow_pickle=False) as archive:
            assert tuple(archive["columns"]) == fields
            data = archive["data"]
        assert data.shape == shape and np.isfinite(data).all()
        if key.endswith("orders"):
            assert np.all(np.sort(data, axis=2) == np.arange(data.shape[-1]))
        out[key] = data
    return out


@pytest.fixture(scope="module")
def designs():
    result = []
    for rep in range(48):
        past, warm, source, early, future = [requests(CFG, rep, stage) for stage in range(5)]
        historical = np.vstack([past.x[609:], warm.x, source.x])
        low, high = np.percentile(historical[:, :2], [5, 95], axis=0)

        def mask(query):
            x = query.x[:, :2]
            return ~np.any((x < low) | (x > high), axis=1)

        result.append((source, early, future, mask(early), mask(future)))
    return result


def probability(query, s1, s2):
    # Rebuild the base law from the six financial variables. Piecewise ramps in millions.
    a, b, _, d, e, f = query.x[:, :6].T
    z = (-2.4 + (1.6 + 4*np.maximum(.1-d, 0))*a + .95*b
         - 3.5*(d-.1) - .65*(e-1.6) - .7*(f-.4))
    x = query.amount
    ramp = np.where(x <= 25, s1*(x-12.5)/12.5, s1 + s2*(x-25)/25)
    return expit(z + np.log(2)*ramp)


def test_historical_source_predictions_and_mature_labels(arrays, designs):
    rows = read("sources")
    keys = list(product(ALGORITHMS, range(48), (0, 1)))
    for key, row, matrix in zip(keys, rows, arrays["sources"], strict=True):
        alg, rep, first = key
        assert (row["algorithm"], int(row["replicate"]), int(row["first"])) == key
        source, _, future, _, mask = designs[rep]
        q, y, amount, ratio = matrix.T
        assert np.all((0 < q) & (q < 1))
        np.testing.assert_array_equal(amount, source.amount)
        np.testing.assert_array_equal(ratio, source.x[:, 0])
        draw = np.random.default_rng([CFG["seed"], rep, 2, 33]).random(600)
        np.testing.assert_array_equal(y, draw < probability(source, first, 0))
        assert int(row["positives"]) == y.sum()
        assert int(row["typical"]) == mask.sum()
        assert float(row["above_ratio"]) == (future.x[:, 0] > ratio.max()).mean()


def test_shared_pre_reveal_predictions_and_orders(arrays):
    # Paired worlds with the same first expansion differ only in unrevealed probabilities.
    # Within each (algorithm, replicate): null/new then repeat/fade.
    for prefix, stride in [("early_", 1), ("", 2)]:
        data, ranks = arrays[prefix+"panels"], arrays[prefix+"orders"]
        left, right = data[::2*stride], data[stride::2*stride]
        assert np.array_equal(left[:, :, 0], right[:, :, 0])
        assert np.array_equal(left[:, :, 2:], right[:, :, 2:])
        assert np.any(left[:, :, 1] != right[:, :, 1])
        assert np.array_equal(ranks[::2*stride, 1:], ranks[stride::2*stride, 1:])


def validate_panel(matrix, orders, query, mask, world):
    q, p, a, ratio, total, typical, context, ordered = matrix.T
    assert np.all((0 < q) & (q < 1))
    assert np.array_equal(typical, mask)
    assert np.array_equal(a, query.amount) and np.array_equal(ratio, query.x[:, 0])
    assert np.array_equal(total, query.x[:, 1])
    np.testing.assert_allclose(p, probability(query, *CFG["worlds"][world]), atol=2e-15, rtol=0)
    # Recover all scores stored numerically, ordered by score with row index breaking ties.
    columns = ("truth", *METHODS)
    scores = dict(truth=abs(p-q), amount=a, ratio=ratio, score=q, step=(a-25)/query.revenue,
                  context=abs(context), ordered=abs(ordered))
    ix = np.arange(len(a))
    for name, values in scores.items():
        assert np.array_equal(orders[columns.index(name)], np.lexsort((ix, -values)))
    return p-q, context, ordered


def check_key(row, key, n):
    assert (row["algorithm"], int(row["replicate"]), row["world"]) == key
    if n is not None:
        assert int(row["n_high"]) == n


def check_counts(row, key, n, k, counts):
    check_key(row, key, n)
    assert int(row["k"]) == k
    assert [int(row[m]) for m in METHODS] == list(counts)


def top_counts(orders, mask):
    k = int(mask.sum() // 10)
    sets = [set(order[mask[order]][:k]) for order in orders]
    return k, [len(sets[0].intersection(s)) for s in sets[1:]]


def batch_counts(orders):
    # Recover the first ranked member of each of the 44 complete groups.
    picks = []
    for order in orders:
        stream = order[order < 396]
        _, positions = np.unique(stream // 9, return_index=True)
        picks.append(stream[positions])
    return [int(np.count_nonzero(p == picks[0])) for p in picks[1:]]


def test_all_rankings_early_selection_and_signed_errors(arrays, designs):
    first = read("first")
    tables = [read(k) for k in ("metrics", "typical", "batches", "signals")]
    assert len(first) == len(KEYS) and all(len(t) == 2*len(KEYS) for t in tables)
    for i, key in enumerate(KEYS):
        _, rep, world = key
        _, early, future, mask9, mask = designs[rep]
        nine = arrays["early_orders"][i]
        validate_panel(arrays["early_panels"][i], nine, early, mask9, world)
        check_counts(first[i], key, None, 1, (nine[1:, 0] == nine[0, 0]).astype(int))
        for n in (0, 9):
            j = 2*i + int(n == 9)
            metrics, typical, batches, signals = [t[j] for t in tables]
            orders = arrays["orders"][j]
            residual, context, ordered = validate_panel(
                arrays["panels"][j], orders, future, mask, world)
            check_counts(metrics, key, n, *top_counts(orders, np.ones(400, dtype=bool)))
            check_counts(typical, key, n, *top_counts(orders, mask))
            check_counts(batches, key, n, 44, batch_counts(orders))
            check_key(signals, key, n)
            assert float(signals["mae"]) == pytest.approx(abs(residual).mean())
            for name, score in (("zero", 0), ("context", context), ("ordered", ordered)):
                assert float(signals[name]) == pytest.approx(np.mean((residual-score)**2))


def test_rate_summaries_and_primary_paired_bootstrap():
    for table in ("metrics", "typical", "batches", "first"):
        rows = read(table)
        levels = (None,) if table == "first" else (0, 9)
        for world, n in product(WORLDS, levels):
            group = [r for r in rows if r["world"] == world and
                     (n is None or int(r["n_high"]) == n)]
            assert len(group) == 3*48
            tag = world if n is None else f"{world}_{n}"
            result = MANIFEST["outcome"][table][tag]
            rates = np.array([[int(r[m])/int(r["k"]) for m in METHODS] for r in group])
            rates = rates.reshape(3, 48, len(METHODS))
            for i, a in enumerate(ALGORITHMS):
                expected = [result["by_algorithm"][a][m] for m in METHODS]
                np.testing.assert_allclose(rates[i].mean(axis=0), expected, atol=1e-14, rtol=0)
            expected = [result["recall"][m] for m in METHODS]
            np.testing.assert_allclose(rates.mean(axis=(0, 1)), expected, atol=1e-14, rtol=0)
            for label, saved in result["contrasts"].items():
                a, b = label.split("_")
                delta = (rates[:, :, METHODS.index(a)] - rates[:, :, METHODS.index(b)]).mean(axis=0)
                assert delta.mean() == pytest.approx(saved["mean"], abs=1e-14)
                assert (delta > 1e-14).sum() == saved["positive"]
                assert (delta < -1e-14).sum() == saved["negative"]
    primary = MANIFEST["primary"]
    assert primary == MANIFEST["outcome"]["metrics"]["repeat_9"]["contrasts"]["ordered_context"]
    totals = np.zeros(48, dtype=int)
    for row in read("metrics"):
        if (row["world"], row["n_high"]) == ("repeat", "9"):
            totals[int(row["replicate"])] += int(row["ordered"])-int(row["context"])
    rng = np.random.default_rng([CFG["seed"], 999])
    simulated = rng.choice(totals, size=(10000, 48)).sum(axis=1)/(48*3*40)
    bounds = np.percentile(simulated, [2.5, 97.5])
    np.testing.assert_allclose(bounds, [primary["low"], primary["high"]], atol=1e-14, rtol=0)


def test_manifest_and_all_episteme_contrasts():
    lock = json.loads((ROOT / "protocol.lock.json").read_text(encoding="utf-8"))
    receipt = json.loads((ROOT / "episteme-receipt.json").read_text(encoding="utf-8"))
    details = receipt["details"]
    assert all(lock[k] == v for k, v in BASIS.items())
    assert details["protocol_sha256"] == MANIFEST["protocol_sha256"] == lock["protocol_sha256"]
    assert sha(ROOT / "protocol.lock.json") == MANIFEST["protocol_lock_sha256"]
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["scientific_validity"] == "not_assessed"
    for files in (MANIFEST["files"], details["files"]):
        assert all(sha(ROOT / k) == hash_ for k, hash_ in files.items())
    rows = read("metrics")
    assert len(rows) == details["metrics_rows"] == 1152
    assert details["pairs"] == 48 and details["primary"] == "repeat_ordered_context"
    assert set(details["differences"]) == set(WORLDS)
    for world, group in details["differences"].items():
        assert set(group) == {"ordered_context", "ordered_permuted", "scaled_raw", "ordered_scaled"}
        for label, recorded in group.items():
            a, b = label.split("_")
            d = sum(int(r[a])-int(r[b]) for r in rows if r["world"] == world and r["n_high"] == "9")
            assert d/(3*48*40) == recorded
            actual = MANIFEST["outcome"]["metrics"][world+"_9"]["contrasts"][label]["mean"]
            assert actual == pytest.approx(recorded, abs=1e-14)
