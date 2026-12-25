"""Protocol 015. Independently reconstruct the published comparisons and splits."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths.cli import sha
from boostpaths.exposure import design
from boostpaths.support_study import snapshot

ROOT = Path("results/015")
CFG, BASIS = snapshot()
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
METHODS = ("model", "amount", "history", "leaves", "bag", "ordered", "permuted", "path",
           "raw_amount", "rarity", "joint", "ratio", "score")
KEYS = list(product(("catboost", "xgboost", "lightgbm"), range(24),
                    (0, 9, 100), ("null", "up", "down")))


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check_key(row, key):
    assert (row["algorithm"], int(row["replicate"]), int(row["n_high"]), row["world"]) == key


@pytest.fixture(scope="module")
def panels():
    with np.load(ROOT / "panels.npz", allow_pickle=False) as archive:
        data, fields = archive["data"], archive["columns"]
    assert data.shape == (len(KEYS), 400, 13)
    assert np.isfinite(data).all()
    return [dict(zip(fields, values.T, strict=True)) for values in data]


def test_frozen_plan_manifest_and_episteme_receipt():
    lock = json.loads((ROOT / "protocol.lock.json").read_text(encoding="utf-8"))
    receipt = json.loads((ROOT / "episteme-receipt.json").read_text(encoding="utf-8"))
    details = receipt["details"]
    assert all(lock[k] == v for k, v in BASIS.items())
    assert details["protocol_sha256"] == MANIFEST["protocol_sha256"] == lock["protocol_sha256"]
    assert sha(ROOT / "protocol.lock.json") == MANIFEST["protocol_lock_sha256"]
    for hashes in (MANIFEST["files"], details["files"]):
        assert all(sha(ROOT / k) == v for k, v in hashes.items())
    assert receipt["verify"] == "matched" and receipt["export_verified"]
    assert receipt["scientific_validity"] == "not_assessed"
    rows = read("metrics")
    assert len(rows) == details["metrics_rows"] == 1296
    assert details["pairs"] == 24 and details["primary"] == "up_history_model"
    stats = MANIFEST["outcome"]["metrics"]
    assert MANIFEST["primary"] == stats["9_up_error"]["contrasts"]["history_model"]
    assert set(details["differences"]) == {"null", "up", "down"}
    for world, contrasts in details["differences"].items():
        group = [r for r in rows if r["target"] == "error" and r["world"] == world
                 and r["n_high"] == "9"]
        assert len(group) == 72
        assert set(contrasts) == {"history_model", "history_amount", "ordered_permuted"}
        for label, recorded in contrasts.items():
            first, second = label.split("_")
            delta = sum(int(r[first])-int(r[second]) for r in group) / (72*40)
            assert recorded == pytest.approx(delta, abs=1e-14)
            result = stats[f"9_{world}_error"]["contrasts"][label]
            assert result["mean"] == pytest.approx(delta, abs=1e-14)
    # Bootstrap the counts pooled within replicate, keeping the three algorithms paired.
    by_rep = np.zeros(24, dtype=int)
    for r in rows:
        if (r["n_high"], r["world"], r["target"]) == ("9", "up", "error"):
            by_rep[int(r["replicate"])] += int(r["history"])-int(r["model"])
    rng = np.random.default_rng([CFG["seed"], 3])
    draws = rng.choice(by_rep, size=(10000, 24), replace=True)
    bounds = np.percentile(draws.sum(axis=1)/(24*3*40), [2.5, 97.5])
    primary = MANIFEST["primary"]
    assert primary["positive"] == np.count_nonzero(by_rep > 0)
    assert primary["negative"] == np.count_nonzero(by_rep < 0)
    np.testing.assert_allclose(bounds, [primary["low"], primary["high"]], atol=1e-14, rtol=0)


def test_published_inputs_probabilities_and_segments(panels):
    plans = [design(CFG, False, i) for i in range(24)]
    segments = iter(read("segments"))
    for i, (key, p) in enumerate(zip(KEYS, panels, strict=True)):
        _, rep, high, world = key
        plan = plans[rep]
        query = plan.query
        for saved, original in [("amount", query.amount), ("ratio", query.X[:, 0]),
                                ("total_ratio", query.X[:, 1]), ("p25", plan.anchor.p)]:
            np.testing.assert_array_equal(p[saved], original)
        odds = query.p / (1-query.p)
        odds *= 2 ** (CFG["worlds"][world] * (query.amount-25)/25)
        np.testing.assert_allclose(p["p"], odds/(1+odds), atol=1e-14, rtol=0)
        if high == 0:
            np.testing.assert_array_equal(p["q"], panels[i-i%3]["q"])
            np.testing.assert_array_equal(p["q25"], panels[i-i%3]["q25"])
        limits = np.percentile(plan.past.X[:, :2], [5, 95], axis=0)
        x = query.X[:, :2]
        inside = ~np.any((x < limits[0]) | (x > limits[1]), axis=1)
        np.testing.assert_array_equal(inside, p["typical"])
        for name, mask in (("inside", inside), ("outside", ~inside)):
            row = next(segments)
            check_key(row, key)
            assert row["segment"] == name and int(row["size"]) == mask.sum()
            assert int(row["no_amount"]) == np.count_nonzero(p["amount_count"][mask] == 0)
            assert int(row["no_joint"]) == np.count_nonzero(p["joint_count"][mask] == 0)
            assert float(row["mean_joint"]) == pytest.approx(p["joint_count"][mask].mean())
            e = p["q"] - p["p"]
            assert float(row["mean_error"]) == pytest.approx(np.abs(e[mask]).mean())
            change = e - (p["q25"]-p["p25"])
            assert float(row["mean_response"]) == pytest.approx(np.abs(change[mask]).mean())
    assert next(segments, None) is None


def check_counts(row, key, target, k, counts):
    check_key(row, key)
    assert row["target"] == target and int(row["k"]) == k
    assert [int(row[m]) for m in METHODS] == list(counts)


def test_all_published_orderings_and_hit_counts(panels):
    with np.load(ROOT / "orders.npz", allow_pickle=False) as archive:
        orders = archive["data"]
        assert tuple(archive["columns"]) == ("truth", *METHODS)
    assert orders.shape == (1296, 14, 400)
    indices = np.arange(400)
    assert np.all(np.sort(orders, axis=2) == indices)
    scores, typical, batches = (iter(read(name)) for name in ("metrics", "typical", "batches"))
    for i, (key, p) in enumerate(zip(KEYS, panels, strict=True)):
        for t, target in enumerate(("error", "response")):
            ranks = orders[2*i+t]
            e = (p["q"]-p["p"] if t == 0 else
                 (p["q"]-p["q25"])-(p["p"]-p["p25"]))
            direct = {"truth": abs(e), "raw_amount": p["amount"], "rarity": p["radius"],
                      "joint": p["joint_radius"], "ratio": p["ratio"], "score": p["q"]}
            for name, values in direct.items():
                expected = np.lexsort((indices, -values))
                assert np.array_equal(expected, ranks[("truth", *METHODS).index(name)])
            top = set(ranks[0, :40])
            hits = [len(top.intersection(order[:40])) for order in ranks[1:]]
            check_counts(next(scores), key, target, 40, hits)
            if key[2] == 9:
                inside = p["typical"].astype(bool)
                k = int(inside.sum() / 10)
                sets = [set(order[inside[order]][:k]) for order in ranks]
                hits = [len(sets[0] & s) for s in sets[1:]]
                check_counts(next(typical), key, target, k, hits)
                # First ranked member of each full nine-row group, regardless of ties.
                picks = []
                for order in ranks:
                    eligible = order[order < 396]
                    _, first = np.unique(eligible // 9, return_index=True)
                    picks.append(eligible[first])
                hits = [np.count_nonzero(pick == picks[0]) for pick in picks[1:]]
                check_counts(next(batches), key, target, 44, hits)
    for iterator in (scores, typical, batches):
        assert next(iterator, None) is None
