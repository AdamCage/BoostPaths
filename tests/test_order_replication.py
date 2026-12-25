"""Audit 017 from recorded row orders, using independent counts and resampling."""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from boostpaths import exposure, order_replication as study
from boostpaths.cli import sha

ROOT = Path("results/017")
CFG, PARENT, BASIS = study.snapshot()


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_separate_sources_and_control_panels():
    streams = []
    for cfg in [PARENT, *(study.settings(CFG, PARENT, b) for b in range(16))]:
        for source in (False, True):
            for i in range(cfg["source_replicates" if source else "replicates"]):
                streams.extend(np.random.SeedSequence([cfg["seed"], int(source), i]).generate_state(6))
    assert len(set(streams)) == len(streams) == 1944


@pytest.mark.parametrize("algorithm", PARENT["algorithms"])
def test_features_match_015_except_for_new_permutations(algorithm):
    pytest.importorskip(algorithm)
    cfg = dict(study.settings(CFG, PARENT, 0), iterations=20, queries=32)
    plan = exposure.design(cfg, True, 0)
    blocks, targets, _, _ = exposure.panel(cfg, algorithm, plan, 9, 1)
    actual, error = study.features(cfg, algorithm, plan, 1)
    np.testing.assert_allclose(error, targets["error"], atol=1e-12)
    for k in ("model", "amount", "history", "bag", "leaves", "ordered"):
        np.testing.assert_allclose(actual[k], blocks["error"][k], atol=1e-12)
    versions = [actual[k] for k in ("ordered", "shuffle1", "shuffle2", "shuffle3")]
    assert len(set(x.tobytes() for x in versions)) == 4


def test_snapshot_and_files():
    lock = ROOT / "protocol.lock.json"
    frozen = json.loads(lock.read_text(encoding="utf-8"))
    report = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert all(frozen[k] == v for k, v in BASIS.items())
    assert frozen["protocol_sha256"] == report["protocol_sha256"]
    assert sha(lock) == report["protocol_lock_sha256"]
    assert set(report["files"]) == {"metrics.csv", "blocks.csv", "orders.npz"}
    assert all(sha(ROOT / k) == h for k, h in report["files"].items())


def test_independent_membership_and_top_k():
    with np.load(ROOT / "orders.npz", allow_pickle=False) as archive:
        orders, masks, columns = archive["orders"], archive["masks"], archive["columns"]
    assert orders.shape == (864, 9, 400) and masks.shape == (864, 400)
    assert np.all(np.sort(orders, axis=2) == np.arange(400))
    assert tuple(columns) == ("truth", "model", "amount", "history", "bag", "ordered",
                              "shuffle1", "shuffle2", "shuffle3")
    design = list(product(range(16), PARENT["algorithms"], range(6), ("null", "up", "down")))
    rows = read("metrics")
    assert len(rows) == 2*len(design)
    membership = {}
    for i, (block, engine, rep, world) in enumerate(design):
        if (block, rep) not in membership:
            plan = exposure.design(study.settings(CFG, PARENT, block), False, rep)
            a, b = np.percentile(plan.past.X[:, :2], [5, 95], axis=0)
            x = plan.query.X[:, :2]
            membership[block, rep] = ((x >= a) & (x <= b)).all(axis=1)
        np.testing.assert_array_equal(masks[i], membership[block, rep])
        for offset, segment in enumerate(("all", "typical")):
            row = rows[2*i+offset]
            assert (int(row["block"]), row["algorithm"], int(row["replicate"]),
                    row["world"], row["segment"]) == (block, engine, rep, world, segment)
            allowed = np.flatnonzero(masks[i]) if offset else np.arange(400)
            k = len(allowed) // 10
            assert int(row["size"]) == len(allowed) and int(row["k"]) == k
            positions = np.argsort(orders[i], axis=1)[:, allowed]
            mask = positions <= np.partition(positions, k-1, axis=1)[:, k-1:k]
            hits = (mask & mask[0]).sum(axis=1)
            for name, count in zip(columns[1:], hits[1:], strict=True):
                assert int(row[name]) == count


def test_all_replicated_estimates_from_counts():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    rows = read("metrics")
    blocks = read("blocks")
    assert len(blocks) == 36*16
    draws = np.random.default_rng([CFG["seed"], 1]).choice(16, size=(10000, 16))
    for key, stats in manifest["outcome"].items():
        seg, world, first, second = key.split("_")
        group = [r for r in rows if r["segment"] == seg and r["world"] == world]
        def rates(method):
            names = [method] if method != "permuted" else ["shuffle1", "shuffle2", "shuffle3"]
            return np.array([sum(int(r[m]) for m in names)/(len(names)*int(r["k"]))
                             for r in group]).reshape(16, 3, 6)
        a, b = rates(first), rates(second)
        d = (a-b).mean(axis=(1, 2))
        records = [r for r in blocks if r["comparison"] == key]
        assert [int(r["block"]) for r in records] == list(range(16))
        np.testing.assert_allclose([float(r["gain"]) for r in records], d, atol=1e-14)
        assert stats["first"] == pytest.approx(a.mean(), abs=1e-14)
        assert stats["second"] == pytest.approx(b.mean(), abs=1e-14)
        assert stats["gain"] == pytest.approx(d.mean(), abs=1e-14)
        assert stats["positive"] == (d > 1e-14).sum()
        for i, alg in enumerate(PARENT["algorithms"]):
            assert stats["by_algorithm"][alg] == pytest.approx((a-b)[:, i].mean(), abs=1e-14)
        limits = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose([stats["low"], stats["high"]], limits, atol=1e-14)
    assert manifest["primary"] == manifest["outcome"]["typical_up_ordered_permuted"]
