"""Offline tests for official splits and the paired CPU policy. No real fits."""
from hashlib import sha256
from io import BytesIO
from itertools import combinations, islice
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from research.cpu202 import search
from research.official233 import panel, run


def _archive(files):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, body in files.items():
            archive.writestr(name, body)
    return buffer.getvalue()


class _MemoryRoot(dict):
    """Resolve only the named in-memory bytes. Never fall through to a cache."""
    def __truediv__(self, path):
        return SimpleNamespace(read_bytes=lambda: self[path])


def _install(monkeypatch, task, raw, sizes):
    name = panel.SOURCES[task][0]
    monkeypatch.setattr(panel, "ROOT", _MemoryRoot({name: raw}))
    monkeypatch.setitem(panel.SOURCES, task, (name, sha256(raw).hexdigest()))
    monkeypatch.setitem(panel._SIZE, task, sizes)


def _cells(*, reverse=False, duplicate=None):
    # Interleave the published partitions. The row ID, class and case flag
    # are all distinct from the two numeric predictors.
    lines = ["rownames,case,class,u,v"]
    for i in range(20):
        a = 0 if duplicate == "train" and i == 1 else i
        lines.append(f"{900+i},Train,{'WS' if i % 2 else 'PS'},{a},{a+1}")
        if i < 6:
            b = 100+i
            if duplicate == "test" and i == 1:
                b = 100
            if duplicate == "overlap" and i == 1:
                b = -0.
            label = "WS" if bool(i % 2) != reverse else "PS"
            lines.append(f"{800+i},Test,{label},{b},{b+1}")
    return "\n".join(lines).encode()


def test_official_cells_partition_hashes_and_label_isolation(monkeypatch):
    _install(monkeypatch, "cellquality", _cells(), (20, 6, 2, 0, 0))
    examples = []
    for seed in panel.SEEDS:
        data, info = panel.load("cellquality", seed)
        json.dumps(info, allow_nan=False)
        x, y, test, yt, tr, va, groups = data
        assert all(a.flags.c_contiguous for a in data)
        assert x.dtype == test.dtype == np.float64
        assert all(a.dtype == np.int64 for a in (y, yt, tr, va, groups))
        order = np.random.default_rng(panel.TEST_SEED).permutation(6)
        np.testing.assert_array_equal(x, np.arange(20)[:, None] + [0, 1])
        np.testing.assert_array_equal(y, np.arange(20) % 2)
        np.testing.assert_array_equal(test, order[:, None] + [100, 101])
        np.testing.assert_array_equal(yt, order % 2)
        np.testing.assert_array_equal(groups, [0, 1])
        assert len(tr) == 16 and len(va) == 4
        np.testing.assert_array_equal(np.sort(np.r_[tr, va]), np.arange(20))
        assert (np.diff(tr) > 0).all() and (np.diff(va) > 0).all()
        assert (y[tr].sum(), y[va].sum()) == (8, 2)
        assert info["split_hash"] == panel.digest(tr, va)
        assert info["data_hash"] == panel.digest(x, y, test, yt)
        assert info["test_order_hash"] == panel.digest(order)
        assert info["train_positive"] == 10 and info["test_positive"] == 3
        assert info["profiles_train"] == 20 and info["profiles_test"] == 6 and info["overlap"] == 0
        examples.append((data, info))
    (first, meta), (_, second) = examples
    assert second["split_hash"] != meta["split_hash"]
    assert second["test_order_hash"] == meta["test_order_hash"]
    assert second["data_hash"] == meta["data_hash"]

    _install(monkeypatch, "cellquality", _cells(reverse=True), (20, 6, 2, 0, 0))
    changed, later = panel.load("cellquality", panel.SEEDS[0])
    assert later["data_hash"] != meta["data_hash"]
    for i, a in enumerate(first):
        np.testing.assert_array_equal(changed[i], 1-a if i == 3 else a)


@pytest.mark.parametrize("duplicate", ["train", "test", "overlap"])
def test_reject_duplicate_profiles_including_signed_zero(monkeypatch, duplicate):
    _install(monkeypatch, "cellquality", _cells(duplicate=duplicate), (20, 6, 2, 0, 0))
    with pytest.raises(ValueError, match="Duplicate or overlapping"):
        panel.load("cellquality", panel.SEEDS[0])


@pytest.mark.parametrize("before,after,message", [
    (b"Test", b"Future", "published split"),
    (b"WS", b"Other", "target code"),
    (b"100,101", b"inf,101", "Nonfinite"),
    (b"Test,WS", b"Test,PS", "partition or classes"),
])
def test_bad_official_codes_or_features(monkeypatch, before, after, message):
    _install(monkeypatch, "cellquality", _cells().replace(before, after), (20, 6, 2, 0, 0))
    with pytest.raises(ValueError, match=message):
        panel.load("cellquality", panel.SEEDS[0])


def test_integrity_and_registered_design(monkeypatch):
    task, seed = "cellquality", panel.SEEDS[0]
    _install(monkeypatch, task, _cells(), (20, 6, 2, 0, 0))
    with pytest.raises(ValueError, match="Unknown"):
        panel.load("other", seed)
    with pytest.raises(ValueError, match="Unknown"):
        panel.load(task, -1)
    monkeypatch.setattr(panel, "train_test_split",
                        lambda *a, **k: (np.arange(16), np.arange(15, 19)))
    with pytest.raises(ValueError, match="partition"):
        panel.load(task, seed)
    monkeypatch.setitem(panel._SIZE, task, (20, 6, 2, 1, 0))
    with pytest.raises(ValueError, match="missing counts"):
        panel.load(task, seed)
    panel.ROOT[panel.SOURCES[task][0]] += b"\n"
    with pytest.raises(ValueError, match="SHA-256"):
        panel.load(task, seed)


def test_draft_metadata_exclusion_and_filter_on_both_sides(monkeypatch):
    picks = np.zeros((26, 12), dtype=np.int64)
    picks[:, :10] = -1
    for i, chosen in enumerate(islice(combinations(range(10), 5), len(picks))):
        picks[i, list(chosen)] = 1

    def body(start, end):
        lines = []
        for i in range(start, end):
            line = [1 if i % 2 else -1, 500+i, 60+i, 70+i, *picks[i]]
            lines.append(",".join(map(str, line)))
        # A legal code on a partial draft does not qualify as a 5 versus 5 game.
        lines.insert(1, ",".join(map(str, [1, 2, 3, 4] + [1]*5 + [-1]*4 + [0]*3)))
        return "\n".join(lines)

    files = {"dota2Train.csv": body(0, 20), "dota2Test.csv": body(20, 26)}
    _install(monkeypatch, "dota", _archive(files), (20, 6, 12, 0, 0))
    data, _ = panel.load("dota", panel.SEEDS[0])
    order = np.random.default_rng(panel.TEST_SEED).permutation(6)
    np.testing.assert_array_equal(data[0], picks[:20])
    np.testing.assert_array_equal(data[1], np.arange(20) % 2)
    np.testing.assert_array_equal(data[2], picks[20:][order])
    np.testing.assert_array_equal(data[3], order % 2)
    files["dota2Test.csv"] = files["dota2Test.csv"].replace(",0,0", ",0,2", 1)
    _install(monkeypatch, "dota", _archive(files), (20, 6, 12, 0, 0))
    with pytest.raises(ValueError, match="draft code"):
        panel.load("dota", panel.SEEDS[0])


def _scania(monkeypatch, *, va_min=-888, test_min=-999, header="class,a,b"):
    def csv(first, data, columns):
        lines = ["Header line", "Extra metadata", columns]
        lines.extend(f"{'pos' if i % 2 else 'neg'},{i},{v}"
                     for i, v in enumerate(data, first))
        return "\n".join(lines)

    train = list(range(10, 30))
    train[5], train[16], train[17] = "na", va_min, "na"
    files = {"aps_failure_training_set.csv": csv(0, train, "class,a,b"),
             "aps_failure_test_set.csv": csv(20, [test_min, "na", 1, 2, 3, 4], header)}
    _install(monkeypatch, "scania", _archive(files), (20, 6, 2, 2, 1))
    monkeypatch.setattr(panel, "train_test_split",
                        lambda *a, **k: (np.arange(16), np.arange(16, 20)))
    return panel.load("scania", panel.SEEDS[0])


def test_aps_missing_code_uses_inner_train_minimum_only(monkeypatch):
    original, info = _scania(monkeypatch)
    changed, _ = _scania(monkeypatch, va_min=-9999, test_min=-99999)
    assert info["missing_train"] == 2 and info["missing_test"] == 1
    for x, y, test, yt, tr, va, groups in (original, changed):
        assert np.isfinite(x).all() and np.isfinite(test).all()
        assert x[5, 1] == x[17, 1] == test[test[:, 0] == 21, 1].item() == 9.
        np.testing.assert_array_equal(yt, test[:, 0] % 2)
        np.testing.assert_array_equal(y, np.arange(len(y)) % 2)
        np.testing.assert_array_equal(groups, [0, 1])
    np.testing.assert_array_equal(original[0][tr], changed[0][tr])


@pytest.mark.parametrize("kwargs,message", [
    (dict(va_min=9), "coincides"), (dict(test_min=9), "coincides"),
    (dict(header="class,b,a"), "Different APS columns"),
])
def test_aps_reject_collision_or_changed_column_order(monkeypatch, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _scania(monkeypatch, **kwargs)


def _scripted(monkeypatch, name, target, replay=None, speed=1):
    """Use fake nanoseconds. Trial six displaces an expensive earlier refit."""
    x = np.arange(400.).reshape(100, 4)
    y = np.arange(100) % 2
    tr, va = np.arange(80), np.arange(80, 100)
    # Test objects have neither array access nor labels available to search.
    data = x, y, object(), object(), tr, va, np.arange(4)
    loss = [.9, .8, .6, .5, .4, .3, .1, .8, .15]
    tried, refit = [], []
    now = 0

    def train(method, params, z, labels, rounds, valid, native_cols):
        nonlocal now
        assert method == name and not native_cols
        assert params[{"catboost": "thread_count", "lightgbm": "num_threads",
                       "xgboost": "nthread"}[name]] == 1
        if name == "catboost":
            assert params["leaf_estimation_iterations"] == 10
        if valid is not None:
            i = len(tried)
            tried.append(i)
            now += 3 * speed
            np.testing.assert_array_equal(z, x[tr])
            np.testing.assert_array_equal(labels, y[tr])
            np.testing.assert_array_equal(valid[0], x[va])
            np.testing.assert_array_equal(valid[1], y[va])
            assert rounds == 3
            curve = [2., 2., 2.]
            curve[i % 3] = loss[i]
            return None, curve
        i = tried[-1]
        refit.append(i)
        now += (11 if i == 0 else 5) * speed
        assert rounds == i % 3 + 1
        np.testing.assert_array_equal(z, x)
        np.testing.assert_array_equal(labels, y)

        def raw(a, **kwargs):
            assert kwargs == {"catboost": dict(prediction_type="RawFormulaVal", thread_count=1),
                              "lightgbm": dict(raw_score=True, num_threads=1),
                              "xgboost": dict(predict_type="margin")}[name]
            return np.full(len(a), i - 4., dtype=np.float32)

        return SimpleNamespace(predict=raw, inplace_predict=raw), None

    with monkeypatch.context() as m:
        m.setattr(search, "train", train)
        m.setattr(search, "time", SimpleNamespace(process_time_ns=lambda: now))
        fixed, tuned, log, clock = search.search(name, panel.SEEDS[0], data, 3, target, replay)
    assert log["blocks"] == []
    for ensemble, details in (fixed, tuned):
        chosen = details["indices"]
        assert len(chosen) == 6
        assert details["rounds"] == [i % 3 + 1 for i in chosen]
        assert details["path_losses"] == [loss[i] for i in chosen]
        weights = np.array(details["weights"])
        assert (weights >= 0).all() and weights.sum() == pytest.approx(1.)
        assert weights @ details["path_losses"] == pytest.approx(min(details["path_losses"]) + .075)
        np.testing.assert_allclose(ensemble.decision_function(x[:3]), weights @ (np.array(chosen)-4))
    return fixed[1], tuned[1], log, clock, refit


@pytest.mark.parametrize("library", ["catboost", "lightgbm", "xgboost"])
def test_search_accounts_only_surviving_refits_and_replays_original_length(monkeypatch, library):
    fixed, tuned, log, clock, refits = _scripted(monkeypatch, library, 55)
    assert fixed["indices"] == list(range(6))
    assert tuned["indices"] == [2, 3, 4, 5, 6, 8]
    assert refits == [0, 1, 2, 3, 4, 5, 6, 8]  # The later tie at slot 7 stays out.
    assert len(log["trials"]) == 9
    assert clock["fixed_ns"] == 54 and clock["full_ns"] == 73
    assert clock["cost_ns"] == 57  # 9 searches + 6 retained refits.
    assert clock["clock"][7]["refit_ns"] == 0
    assert search.budget(clock["clock"][:7], list(range(1, 7))) == 51
    assert search.budget(clock["clock"][:8], list(range(1, 7))) == 54
    # Increasing CPU costs would now stop at six, but replay follows the journal.
    other = _scripted(monkeypatch, library, 55, replay=9, speed=2)
    assert other[:3] == (fixed, tuned, log) and other[-1] == refits
    assert other[3]["cost_ns"] == 114


@pytest.mark.parametrize("target", [1, 54])
def test_search_minimum_six_and_exact_cpu_boundary(monkeypatch, target):
    fixed, tuned, log, clock, _ = _scripted(monkeypatch, "catboost", target)
    assert len(log["trials"]) == 6 and fixed == tuned
    assert clock["cost_ns"] == clock["full_ns"] == 54


@pytest.mark.parametrize("tamper,error", [
    ("late", "Late stop"), ("early", "Early stop"), ("cost", "Early stop"),
    ("indices", "validation winners"), ("threads", "Invalid trial"),
])
def test_official_journal_rejects_modified_search(monkeypatch, tamper, error):
    fixed, tuned, log, clock, _ = _scripted(monkeypatch, "catboost", 55)
    row = dict(task="toy", seed=panel.SEEDS[0], meta={"n_inner": 80},
               records={"fixed_catboost": fixed, "tuned_catboost": tuned},
               search={"catboost": log}, cpu=dict(target_ns=55, ledger={"catboost": clock}))
    summary = run.audit(row, "catboost")
    assert summary["met"] and summary["novel"] == 2 and summary["trials"] == 9
    if tamper == "late":
        row["cpu"]["target_ns"] = 54
    elif tamper == "early":
        row["cpu"]["target_ns"] = 58
    elif tamper == "cost":
        clock["cost_ns"] = clock["full_ns"]
    elif tamper == "indices":
        tuned["indices"] = list(range(6))
    else:
        log["trials"][2]["params"]["thread_count"] = 4
    with pytest.raises(ValueError, match=error):
        run.audit(row, "catboost")
