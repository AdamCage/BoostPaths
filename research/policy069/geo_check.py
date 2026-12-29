"""Audit geo* tables offline. Optional full rerun uses the original study environment."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

import geo_bridge
import geo_report

HERE = Path(__file__).resolve().parent
REGISTRY = {
    "codam",
    "cocare",
    "nyfare",
    "nycrane",
    "pacare",
    "cosnap",
    "nyjobs",
    "somtransit",
    "nyhousing",
    "nygarden",
    "nyshore",
    "edgarage",
    "edwork",
    "edfruit",
    "wincycle",
    "winwalk",
    "nswild",
}
GEO = {
    "codam",
    "nycrane",
    "nyhousing",
    "cosnap",
    "edgarage",
    "edfruit",
    "edwork",
    "winwalk",
    "wincycle",
}
PILOT = {
    "abalone",
    "bands",
    "churn",
    "concrete",
    "diabetes",
    "glass",
    "healthinsurance",
    "kidney",
    "mammography",
    "psid1976",
    "shoppers",
    "spectf",
    "thyroid",
    "wells",
}


def same(a, b):
    if b is None:
        assert a == ""
    elif isinstance(b, str):
        assert a == b, (a, b)
    else:
        assert math.isclose(float(a), b, rel_tol=1e-11, abs_tol=1e-12), (a, b)


def compare(file, records):
    actual = geo_bridge.records(file)
    for a, b in zip(actual, records, strict=True):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])


def audit(rows):
    assert len(rows) == 640
    expected = set(product(REGISTRY | PILOT, ["random"], range(8), [64, 128])) | set(
        product(GEO, ["spatial"], range(8), [64, 128])
    )
    saved = {}
    for r in rows:
        key = r["task"], r["scheme"], r["repeat"], r["n"]
        expected.remove(key)
        assert r["group"] == ("registry" if r["task"] in REGISTRY else "pilot")
        assert len(bytes.fromhex(r["indices_sha256"])) == 32
        assert all(math.isfinite(v) for k, v in r.items() if k not in geo_report.LABELS)
        assert all(
            r[k] >= 0
            for k in geo_report.SCORES
            + ["base_ns", "extra_ns", "cat_ns", "v", "bound", "dims"]
        )
        assert (
            r["support"] in (0, 1, 2, 3)
            and r["narrow"] in (0, 1)
            and r["fallback"] in (0, 1)
        )
        if r["narrow"]:
            assert 2 <= r["dims"] <= 6
        if r["fallback"]:
            assert r["eta"] == 0 and r["off"] == r["cat"]
        eligible = r["skill"] > 0 and r["support"] >= 2
        eta = (
            min(0.65, max(0.0, (r["score"] - 0.5 * math.sqrt(r["v"])) / (r["v"] + 2)))
            if eligible
            else 0.0
        )
        same(r["eta"], eta)
        same(r["bound"], (eta * r["score"] - 0.5 * eta**2 * r["v"]) / r["n"])
        assert int(eta > 0) == r["active"]
        if not eta:
            assert r["off"] == r["auto"] == r["flat"]
        assert saved.setdefault((r["task"], r["repeat"]), (r["seed"], r["ntest"])) == (
            r["seed"],
            r["ntest"],
        )
    assert not expected
    assert len({r["indices_sha256"] for r in rows}) == 640


def synthetic(g):
    np = g.np
    rng = np.random.default_rng(692301)
    x = rng.normal(size=(64, 5))
    x[:, 2:] = np.round(x[:, 2:])
    y = rng.integers(2, size=len(x))
    q = rng.normal(size=(23, 5))
    a = g.Local.fit(x, y)
    assert a.narrow and a.features.tolist() == [0, 1]
    pred = a.predict(q)
    np.testing.assert_allclose(
        pred, np.concatenate([a.predict(q[:4]), a.predict(q[4:])]), atol=1e-12
    )
    np.testing.assert_allclose(pred, -g.Local.fit(x, 1 - y).predict(q), atol=1e-12)
    np.testing.assert_allclose(
        pred, g.Local.fit(x[:, ::-1], y).predict(q[:, ::-1]), atol=1e-12
    )
    np.testing.assert_allclose(
        pred, g.Local.fit(np.exp(x), y).predict(np.exp(q)), atol=1e-12
    )
    np.testing.assert_allclose(
        g.Local.fit(np.zeros_like(x), y).predict(q), g.bp.baseline(y)
    )
    # Direct scalar rank and distance implementation with ties.
    tied = np.round(x[:, :2], 1)

    def project(z):
        return [
            fmean(float(t < u) + 0.5 * float(t == u) for t in tied[:, j])
            for j, u in enumerate(z)
        ]

    v = project(tied[0])
    ds = [math.dist(project(t), v) ** 2 for t in tied]
    root = max(1e-12, sorted(ds)[4])
    weights = [math.exp(-d / root) for d in ds]
    p = (
        sum(a * b for a, b in zip(weights, y, strict=True))
        + 2 * (y.sum() + 0.5) / (len(y) + 1)
    ) / (sum(weights) + 2)
    same(g.Local.fit(tied, y).predict(tied[:1])[0], math.log(p / (1 - p)))
    # Full estimator agrees with Off when disabled, even with no positive examples.
    parts = g.data66.old.split(x, y, np.arange(len(y)), 77)
    off, model, _, _ = g.train(x, y, parts, 77)
    raw = g.bp.BlendPairBoost(seed=77, policy="off").fit(x, y, folds=parts)
    np.testing.assert_array_equal(off.decision_function(q), raw.decision_function(q))
    assert np.isfinite(model.correct(q, off.decision_function(q))).all()
    off, model, _, _ = g.train(x, np.zeros_like(y), [], 77)
    assert model.eta == 0 and model.correct(q, pred) is pred


def rerun(rows):
    import geo69 as g

    with g.threadpool_limits(limits=1):
        synthetic(g)
    jobs = g.tasks()
    for _, task, x, y in jobs:
        sets = {}
        for scheme, r, tr, te, seed in g.splits(task, x):
            assert not g.np.intersect1d(tr, te).size
            sets.setdefault(scheme, []).extend(te)
            if task in GEO and scheme == "spatial":
                coord = x[:, g.GEO[task]]
                if task == "wincycle":
                    coord = (coord + x[:, [3, 4]]) * 0.5
                assert not set(map(tuple, coord[tr])).intersection(
                    map(tuple, coord[te])
                )
        for visits in sets.values():
            assert g.np.array_equal(
                g.np.bincount(visits, minlength=len(y)), g.np.full(len(y), 2)
            )
    with ProcessPoolExecutor(max_workers=4) as pool:
        replay = [record for block in pool.map(g.run, jobs) for record in block]
    for a, b in zip(rows, replay, strict=True):
        assert a.keys() == b.keys()
        for k in a:
            if not k.endswith("_ns"):
                same(a[k], b[k])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", action="store_true")
    parser.add_argument(
        "--work", action="store_true", help="verify generated CSVs under outputs"
    )
    args = parser.parse_args()
    base = geo_report.OUT if args.work else HERE
    rows = geo_report.rows(base / "geo_rows.csv")
    audit(rows)
    for name, records in geo_report.aggregate(rows).items():
        compare(base / (name + ".csv"), records)
    replay = geo_bridge.records(base / "geo_replay.csv")
    geo_bridge.verify(replay)
    assert {(r["task"], int(r["repeat"]), int(r["n"])) for r in replay} == set(
        product(REGISTRY, range(6), [64, 128])
    )
    lengths = {(r["task"], r["repeat"]): r["ntest"] for r in rows}
    for r in replay:
        assert int(r["nshort"]) == lengths[r["task"], int(r["repeat"])]
        assert int(r["active"]) == int(float(r["eta"]) > 0)
        if not int(r["active"]):
            assert r["off"] == r["auto"] == r["flat"]
    compare(base / "geo_bridge.csv", geo_bridge.aggregate(replay, rows))
    if args.models:
        rerun(rows)
    print(
        "OK: 640 primary splits, 204 replays, 408 archived prediction digests and losses, 7 geo CSVs."
    )


if __name__ == "__main__":
    main()
