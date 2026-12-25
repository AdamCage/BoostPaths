"""Small algebraic fixtures for multiplicity, not the Monte Carlo experiment."""
import numpy as np
import pytest

pytest.importorskip("numba")
from boostpaths import multiplicity as m


def test_tie_fixture_counts_and_two_orthogonal_partitions():
    for rep in [0, 1]:
        x, y, target = m._root("tie", rep)
        assert target == rep
        assert np.array_equal(np.unique(x), [0, 15])
        s = 2*(x == 0).astype(np.int64)-1
        np.testing.assert_array_equal(s.T @ s, 128*np.eye(2))
        np.testing.assert_array_equal(s.sum(axis=0), [0, 0])
        np.testing.assert_array_equal(y @ (x == 0), [28, 28])
        for redraw, copies, bins, family, changed in m._designs("tie", rep, x, target):
            assert not redraw and not changed
            p = m._partitions(bins, y, family)
            assert p.qmax == 32./19.
            assert p.admitted.sum() == p.feasible == copies+1
            assert p.unique == 2 and family.sum() == copies
            np.testing.assert_array_equal(p.representative[2*m.K::m.K], target*m.K)


def _small():
    x = np.arange(48)
    first = x//12
    # Second column reverses both sides of each cut. Third column has one
    # shared threshold and a unique one. Keep original priorities when the
    # remaining threshold moves to a different bin.
    bins = np.asfortranarray(np.column_stack([first, 3-first,
                                               np.where(x < 12, 0, np.where(x < 30, 2, 6))]),
                             dtype=np.uint8)
    y = (x > 23).astype(np.int8)
    return bins, y, np.array([False, True, False])


def test_partial_overlap_and_side_exchange():
    bins, y, family = _small()
    p = m._partitions(bins, y, family)
    assert p.feasible == 8 and p.unique == 4
    np.testing.assert_array_equal(p.representative[m.K:m.K+3], [2, 1, 0])
    assert p.representative[2*m.K] == 0 and p.representative[2*m.K+2] == 2*m.K+2
    assert np.array_equal(np.flatnonzero(p.family_group), [0, 1, 2])
    draws = np.arange(3*m.K, dtype=float).reshape((1, 3, m.K))
    reduced, noise, mapping = m._collapse(bins, draws, p)
    assert np.unique(reduced[:, 1]).size == 1
    # Original level 1 was absent. Dropping cut 0 must coalesce old bins
    # 0 and 2, not reintroduce the removed split at that empty level.
    np.testing.assert_array_equal(np.unique(reduced[:, 2], return_counts=True)[1], [30, 18])
    assert mapping[2*m.K] == 2*m.K+2
    assert noise[0, 2, 0] == draws[0, 2, 2]
    collapsed = m._partitions(reduced, y, family)
    assert collapsed.feasible == collapsed.unique == p.unique
    for j in range(3):
        for b in np.unique(reduced[:, j])[:-1]:
            old_j, old_b = divmod(int(mapping[j*m.K+int(b)]), m.K)
            assert j == old_j
            np.testing.assert_array_equal(reduced[:, j] <= b, bins[:, old_j] <= old_b)
            assert noise[0, j, b] == draws[0, old_j, old_b]


def test_uniform_reduced_retains_paired_priority_and_group_identity():
    bins, y, family = _small()
    p = m._partitions(bins, y, family)
    # Highest ordinary group has two aliases. Pick second in the expanded
    # representation, then its first representative after deduplication.
    draws = np.zeros((1, 3, m.K))
    draws[0, 1, 1] = 100.
    reduced, noise, mapping = m._collapse(bins, draws, p)
    g = .5-y.astype(float)
    xi = np.zeros((1, len(y)))
    mode = m.MODES.index("uniform")
    ids, loss = m._selections(bins, g, xi, draws, mode, p.qmax, 2, p.feasible)
    kept, other = m._selections(reduced, g, xi, noise, mode, p.qmax, 1, p.unique)
    record = m._measures(p, ids, loss, mapping[kept], other)
    assert record["changed_group"] == 0 and record["changed_id"] == 1
    assert record["p_group"] == record["p_group_unique"] == record["p_id"] == 1
    assert record["p_id_unique"] == 0 and record["p_excess"] == 0


def test_balanced_root_required_and_no_empty_result():
    bins, y, family = _small()
    with pytest.raises(ValueError):
        m._partitions(bins, y*0, family)
    with pytest.raises(ValueError):
        m.summarize([])
