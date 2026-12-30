"""Small, hand-computable checks of the two frozen-tree interventions."""
from types import SimpleNamespace
import numpy as np

from research.diagnose220.run import diagnose


FIELDS = np.arange(6)
FOUR = [4, 1, 0, 3, 2]
OTHER = [1, 6, 0, 0, 0]
LINK = [1, 5, 0, 0, 0]
IDLE = [0]*5


def tree(nodes):
    return SimpleNamespace(fanout=np.array([2, 2, 2]), nodes=np.asarray(nodes),
                           values=np.array([1., 3., 5., 8., 4., 7., 13., 15.]))


def test_nested_first_hit_and_unchanged_sibling():
    table = tree([OTHER, FOUR, IDLE, FOUR, LINK, OTHER, OTHER])
    tr = np.array([0, 0, 1, 2, 3, 4, 6])
    details, hit, shift, mass = diagnose(table, FIELDS, tr, np.arange(8))
    assert details["outer"] == 1 and details["nodes"] == 2 and details["split"] == 1
    assert details["found_rows"] == 4 and details["below_rows"] == 4
    np.testing.assert_array_equal(np.flatnonzero(hit["linked"]), [2, 3])
    np.testing.assert_allclose(shift[0]+table.values, [5/3, 5/3, 6.5, 6.5, 4, 7, 13, 15])
    np.testing.assert_allclose(shift[1]+table.values, [3.6]*4 + [4, 7, 13, 15])
    np.testing.assert_allclose(shift @ mass, 0., atol=1e-14)


def test_empty_parent_and_empty_child():
    table = tree([OTHER, FOUR, FOUR, OTHER, LINK, LINK, LINK])
    details, _, shift, _ = diagnose(table, FIELDS, np.array([0, 1]), np.arange(8))
    assert details["empty_keep"] == 6 and details["empty_drop"] == 4
    np.testing.assert_allclose(shift+table.values, 2.)


def test_no_marked_vertices_or_weighted_effect():
    table = tree([OTHER, IDLE, LINK, OTHER, LINK, OTHER, LINK])
    stats, _, shift, _ = diagnose(table, FIELDS, np.arange(8), np.arange(8))
    assert not any(stats.values())
    np.testing.assert_array_equal(shift, 0.)
