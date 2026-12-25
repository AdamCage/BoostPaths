"""Verify the factorization with fake draws and small independent toy matrices."""
from itertools import product

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import factorial_core as f


def test_design_and_mature_streams(monkeypatch):
    worlds = ("consumer", "business", "proxy")
    assert f.CELLS == tuple(product((500, 5000), (150, 1500), (150, 1500), (150, 1500)))
    assert f.keys(48) == f.keys(49) == list(product(worlds, range(96)))
    assert f.keys(50) == list(product(worlds, range(64)))
    starts = set()
    for stage, base in ((48, 148000000), (49, 148000000), (50, 150000000)):
        for w, rep in f.keys(stage):
            s = f.seed(stage, (w, rep))
            assert s == base + 100000 * worlds.index(w) + 100 * rep
            starts.add(s)
    assert len(starts) == 480
    with pytest.raises(ValueError):
        f.keys(47)
    with pytest.raises(ValueError):
        f.seed(50, ("business", 64))

    calls = []

    def fake_draw(world, n, seed):
        calls.append((world, n, seed))
        return f.c.Cohort(np.arange(n)[:, None], np.arange(n) % 2, np.full(n, .5))

    monkeypatch.setattr(f.c, "draw", fake_draw)
    hist = f.past(49, ("proxy", 2))
    assert tuple(hist) == ("train", "within", "tune", "cal", "validation")
    assert calls == [("proxy", n, 148200200 + j)
                     for j, n in enumerate((5000, 800, 1500, 1500, 1500), 1)]
    small, large = (f.prefix(hist["validation"], n) for n in f.LEVELS)
    assert small.p is large.p is None
    np.testing.assert_array_equal(small.X, large.X[:150])
    np.testing.assert_array_equal(small.y, large.y[:150])
    for field in ("X", "y"):
        assert not np.shares_memory(getattr(small, field), getattr(hist["validation"], field))
    with pytest.raises(ValueError):
        f.prefix(hist["validation"], 1501)


@pytest.fixture
def toy(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The factorial panel must not be generated in these tests")

    monkeypatch.setattr(f.c, "draw", forbidden)
    monkeypatch.setattr(f.ec, "futures", forbidden)
    monkeypatch.setattr(f, "TRAIN", (120, 240))
    monkeypatch.setattr(f, "LEVELS", (64, 128))
    rng = np.random.default_rng(613)

    def block(n):
        x = rng.normal(size=(n, 4))
        p = .2 + .4 * (x[:, 0] > x[:, 1])
        return f.c.Cohort(x, (rng.random(n) < p).astype(np.int8), p)

    history = {r: block(n) for r, n in zip(f.ec.PAST, (240, 80, 128, 128, 1500), strict=True)}
    future = {r: block(72) for r in ("test", "h0", "far", "extra")}
    far = future["far"]
    future["joint"] = f.c.Cohort(far.X, 1 - far.y, 1 - far.p)
    return history, future


def test_equivalence_to_independent_fits(toy):
    rows = f.compare(48, ("business", 0), toy[0])
    assert [(r["train_n"], r["tune_n"], r["cal_n"]) for r in rows] == list(
        product(f.TRAIN, f.LEVELS, f.LEVELS))
    assert all(len(r[p]) == 64 for p in f.ec.PROFILES for r in rows)


def test_training_once_per_size_and_no_mutable_candidate_reuse(toy, monkeypatch):
    history, _ = toy
    # No Within, Validation or future inputs can be read in variants().
    subset = {r: history[r] for r in ("train", "tune", "cal")}
    calls = []
    fit = f.ec.fit

    def recorded(blocks, seed):
        assert tuple(blocks) == ("train", "tune", "cal")
        assert all(cohort.p is None for cohort in blocks.values())
        calls.append((seed, len(blocks["train"].y)))
        return fit(blocks, seed)

    monkeypatch.setattr(f.ec, "fit", recorded)
    variants = list(f.variants(49, ("consumer", 1), subset))
    assert calls == [(148000100, 120), (148000100, 240)]
    for n in f.TRAIN:
        for p in f.ec.PROFILES:
            for start in range(8):
                group = [fits[p][start] for size, _, _, fits in variants if size == n]
                assert len({id(a) for a in group}) == len({id(a.params) for a in group}) == 4
                assert len({id(a.model) for a in group}) == 1
    small = {r: f.prefix(b, 120 if r == "train" else 64) for r, b in subset.items()}
    single = list(f.variants(50, ("consumer", 1), small))
    assert len(single) == 1 and single[0][:3] == (120, 64, 64)
    assert calls[2:] == [(150000100, 120)]


def test_full_validation_and_componentwise_targets(toy):
    history, future = toy
    train_n, _, _, fits = next(f.variants(50, ("proxy", 1), history))
    metrics, targets = f.evaluate(fits, history, train_n, future)
    rows = {(r["profile"], r["period"]): r for r in metrics}
    assert list(rows) == list(product(f.ec.PROFILES, ("train", "within", "validation", *future)))
    expected, observed = {}, {}
    for p, item in f.ec.chosen(fits).items():
        for role, cohort in {**history, **future}.items():
            if role in ("tune", "cal"):
                continue
            n = train_n if role == "train" else len(cohort.y)
            X, y, truth = cohort.X[:n], cohort.y[:n], cohort.p[:n]
            z = item.z(X)
            expected[p, role] = (np.logaddexp(0., z) - truth * z).mean()
            observed[p, role] = (np.logaddexp(0., z) - y * z).mean()
            row = rows[p, role]
            assert row["risk"] == pytest.approx(expected[p, role], abs=1e-14)
            assert row["loss"] == pytest.approx(observed[p, role], abs=1e-14)
            steps, _ = f.c.trace(item.model, X, item.trees)
            shape = f.early_small._complexity(steps)
            assert all(row[field] == shape[field] for field in ("C", "Cpi", "A", "C_relative", "C_local"))
    assert [r["horizon"] for r in targets] == ["h0", "far", "extra", "joint"]
    for row in targets:
        for name, losses in (("expected", expected), ("observed", observed)):
            free, careful = [losses[p, row["horizon"]] - losses[p, "test"] for p in f.ec.PROFILES]
            assert row[name + "_free"] == pytest.approx(free, abs=1e-14)
            assert row[name + "_conservative"] == pytest.approx(careful, abs=1e-14)
            assert row[name] == pytest.approx(free - careful, abs=1e-14)
