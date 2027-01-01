"""Synthetic controls for the post hoc, label-free support diagnostic."""
from hashlib import sha256

import numpy as np
import pytest

from boostpaths.loom_paths.encoding import SupportEncoder
from research.carte258 import shift as s


def test_profiles_are_not_rows_and_novel_combinations_are_not_unknown_keys():
    # Three repetitions of one profile do not supply independent support.
    x = np.array([[1, 1, 3]]*3 + [[2, 1, 4], [2, 1, 6], [3, 2, 5]])
    test = np.array([[1, 1], [1, 2], [3, 1], [0, 2], [2, 0], [0, 0]])
    r = s._rates(*np.unique(x, axis=0, return_counts=True), test, 0, 1)
    assert r == dict(train_profile_unsupported=1/2, train_supported=2/6, test_supported=1/6,
                     support_change=-1/6, test_unknown_left=2/6, test_unknown_right=2/6,
                     test_unknown_either=3/6, test_both_known_rows=3, test_new_combo_rows=2,
                     test_new_combo=2/6, test_new_given_known=2/3)
    r = s._rates(*np.unique(x, axis=0, return_counts=True), test[-3:], 0, 1)
    assert r["test_new_given_known"] is None and r["test_new_combo"] == 0.
    assert s._mean([r])["test_new_given_known"] is None


def _sample():
    rng = np.random.default_rng(42)
    x = rng.integers(1, [12, 4, 9, 3, 3, 8], size=(180, 6)).astype(float)
    x = np.vstack((x, x[:20], x[:40]))
    test = rng.integers(0, [12, 4, 9, 3, 3, 8], size=(63, 6)).astype(float)
    return x, test


def test_screen_order_and_support_match_257_with_binary_and_multilevel_fields():
    x, test = _sample()
    cats = [4, 3, 0, 1, 2]
    profiles, counts = np.unique(x, axis=0, return_counts=True)
    for cap in (2, 18):
        enc = SupportEncoder(max_pairs=cap)
        tr = enc.fit_transform(x, np.arange(len(x)) % 2, list(range(x.shape[1])), cats)
        te = enc.transform(test)
        pairs = s._screen(profiles, len(x), cats, cap)
        assert pairs == [list(pair) for pair in enc.pairs_]
        # Six or fewer possible cells for (1, 3), (1, 4), (3, 4), below sqrt(n).
        assert len(pairs) == min(cap, 7) and [3, 4] not in pairs
        for i, (a, b) in enumerate(pairs):
            rates = s._rates(profiles, counts, test, a, b)
            assert rates["train_supported"] == np.mean(tr[:, enc.offset_+2*i] > 0)
            assert rates["test_supported"] == np.mean(te[:, enc.offset_+2*i] > 0)


def test_inputs_are_pinned_without_unpacking_labels_and_all_six_screens_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(s.l, "CACHE", tmp_path)
    base = tmp_path / "arrays"
    base.mkdir()
    x, test = _sample()
    info = dict(cats=[0, 1], n=[len(x), 0, len(test)], width=6, sha256=[None]*3,
                fields=list("abcdef"))
    for i, matrix in [(0, x), (2, test)]:
        path = base / f"task-1-{i}.npz"
        np.savez(path, x=matrix)
        info["sha256"][i] = sha256(path.read_bytes()).hexdigest()
    grid = [dict(max_pairs=18)]*6
    structures = [dict(pairs=[[0, 1]]) for _ in range(6)]
    row, = s._fold("task", 1, info, grid, structures)
    assert (row["left"], row["right"]) == ("a", "b")
    assert row["train_x_sha256"] == s.digest(x) and row["test_x_sha256"] == s.digest(test)
    with pytest.raises(ValueError, match="screen"):
        list(s._fold("task", 1, info, grid, structures[:-1] + [dict(pairs=[])]))
    np.savez(path, x=test[::-1])
    with pytest.raises(ValueError, match="Changed role"):
        list(s._fold("task", 1, info, grid, structures))


def test_no_lock_no_access(tmp_path, monkeypatch):
    monkeypatch.setattr(s.l, "LOCK", tmp_path / "missing")
    with pytest.raises(ValueError, match="Missing validation lock"):
        list(s.rows())


def test_macro_does_not_overweight_tasks_or_folds_with_more_pairs(monkeypatch):
    monkeypatch.setattr(s.l, "TASKS", ("a", "b"))
    rows = [dict(task=t, fold=j, **dict.fromkeys(s.RATES, float(t == "a" and j == 0)))
            for t in s.l.TASKS for j in range(3) for _ in range(6 if t == "a" and j == 0 else 1)]
    assert s.summary(rows)["macro"]["test_supported"] == pytest.approx(1/6)
