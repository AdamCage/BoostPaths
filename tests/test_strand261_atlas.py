"""Independent raw-cell and full-coalition checks of the StrandBoost dictionary."""
from collections import defaultdict
from itertools import permutations, product
from math import factorial

import numpy as np
import pytest

from boostpaths.strand_paths.atlas import Readout, bank, train


POLICIES = ("strand", "single", "tree", "diagonal")
CATS = (0, 2, 3)


def _cube(balanced):
    """Eight disjoint cubes give each of three categorical fields 16 levels."""
    data = []
    for level in range(8):
        for i, j, k in product(range(2), repeat=3):
            reps = 9 if balanced else 1 + (level + i + 2*j + 4*k) % 8
            for r in range(reps):
                number = 0 if balanced else (r + 3*level) % 11
                data.append((2*level+i, number, 2*level+j, 2*level+k, i ^ j ^ k))
    data = np.asarray(data, dtype=float)
    return data[:, :4], data[:, 4].astype(int), np.arange(len(data), dtype=np.int64)


def _permutation_oracle(predict, x, ref):
    """Enumerate all raw-field orders, including fields irrelevant to a term."""
    p = x.shape[1]
    effects = np.zeros((*x.shape, 3))
    values = {}
    for mask in product((False, True), repeat=p):
        values[mask] = predict(np.where(mask, x, ref))
    for order in permutations(range(p)):
        mask = [False]*p
        previous = values[tuple(mask)]
        for j in order:
            mask[j] = True
            current = values[tuple(mask)]
            effects[:, j] += current-previous
            previous = current
    return effects/factorial(p)


def _cells(key, rows):
    # Work in raw categories and numeric intervals. Avoid the packed identifiers,
    # sorted-key lookup and support arrays of the code under test.
    return [tuple(row[f] if categorical else sum(row[f] > cut for cut in cuts)
                  for f, (categorical, cuts) in zip(key.fields, key.specs, strict=True))
            for row in rows]


def test_direct_and_recurrence_tables_against_raw_cells_and_all_coalitions():
    x, y, g = _cube(False)
    # Copies of rows in a group must not count as additional support.
    rows = np.repeat(np.arange(len(x)), 1 + g % 3)
    x, y, g = x[rows], y[rows], g[rows]
    keys, codes = bank(x, CATS, y, g)
    assert {k.count for k in keys if k.fields == CATS} == {False, True}
    assert any(len(k.fields) == 2 and 1 in k.fields for k in keys)
    rng = np.random.default_rng(261011)
    tables = {i: rng.normal(size=k.width) for i, k in enumerate(keys)}
    terms = []
    for i, key in enumerate(keys):
        cells = _cells(key, x)
        support = defaultdict(set)
        for cell, group in zip(cells, g, strict=True):
            support[cell].add(group)
        ids = {v: j for j, v in enumerate(sorted(support))}
        if key.count:
            expected = [len(support[v]).bit_length()-1 for v in cells]
            mapping = {v: tables[i][(len(support[v])+1).bit_length()-1] for v in ids}
            fallback = tables[i][0]
        else:
            expected = [ids[v] for v in cells]
            mapping = {v: tables[i][j] for v, j in ids.items()}
            fallback = 0.
        np.testing.assert_array_equal(codes[:, i], expected)
        block = 2 if key.count else int(len(key.fields) > 1)
        terms.append((key, block, mapping, fallback))

    def oracle(z):
        out = np.zeros((len(z), 3))
        for key, block, mapping, fallback in terms:
            out[:, block] += [mapping.get(v, fallback) for v in _cells(key, z)]
        return out

    readout = Readout(keys, tables)
    query = np.array([[0, -7, 0, 0], [1, 2, 5, 3], [-1, 6, 0, 22],
                      [15, 11, 15, 15], [21, 1, -2, 3], [2, 8, 3, 2]], float)
    np.testing.assert_allclose(readout.predict(query), oracle(query), atol=1.e-12)
    for ref in (x[0], query[2], query[-1]):
        actual = readout.explain(query, ref)
        np.testing.assert_allclose(actual, _permutation_oracle(oracle, query, ref), atol=1.e-12)
        np.testing.assert_allclose(actual.sum(1)+oracle(ref[None]), oracle(query), atol=1.e-12)


def test_only_a_hybrid_activates_the_three_field_term():
    x, y, g = _cube(True)
    keys, _ = bank(x, CATS, y, g)
    i = next(i for i, k in enumerate(keys) if k.fields == CATS and not k.count)
    values = np.zeros(keys[i].width)
    values[0] = 1.  # The single active raw tuple is (0, 0, 0).
    model = Readout(keys, {i: values})
    query = np.array([[0., 4., 2., 2.]])
    ref = np.array([2., 0., 0., 0.])
    np.testing.assert_array_equal(model.predict(np.vstack([query, ref])), 0.)
    expected = np.zeros((1, 4, 3))
    expected[0, :, 1] = [1/3, 0., -1/6, -1/6]
    np.testing.assert_allclose(model.explain(query, ref), expected, atol=1.e-14)


def test_support_excludes_the_whole_group_only_in_training():
    levels = np.array([2, 7, 9, 15, 18, 30])
    x = np.repeat(levels, [1, 2, 3, 4, 7, 8])[:, None]
    g = np.arange(len(x), dtype=np.int64)
    # Group zero occurs repeatedly in two cells. Group one already owns level 7.
    x = np.vstack([x, [[7], [7], [7], [2]]])
    g = np.r_[g, 0, 0, 1, 0]
    keys, codes = bank(x, {0}, g % 2, g)
    i = next(j for j, key in enumerate(keys) if key.count)
    key = keys[i]
    np.testing.assert_array_equal(key.support, [1, 3, 3, 4, 7, 8, 0])
    np.testing.assert_array_equal(codes[[0, 1, 3, 6, 10, 17], i], [0, 1, 1, 2, 2, 3])
    np.testing.assert_array_equal(codes[-4:, i], [1, 1, 1, 0])
    q = np.r_[levels, -2, 12, 31][:, None]
    np.testing.assert_array_equal(key.address(key.coordinates(q)), [1, 2, 2, 2, 3, 3, 0, 0, 0])


def test_train_selects_a_pure_three_way_effect_and_respects_entity_weights():
    x, y, g = _cube(True)
    models, rec = train(x, y, CATS, g, POLICIES)
    assert set(models) == set(POLICIES)
    assert set(rec["fits"]) == set(POLICIES)-{"tree"}
    assert rec["prior"] == .5
    # Deliberately change the row-weighted class proportion.
    rows = np.repeat(g, np.where(y, 3, 1))
    assert y[rows].mean() == .75
    copies, rec2 = train(x[rows], y[rows], CATS, g[rows], POLICIES)
    assert rec2["prior"] == rec["prior"] and rec2["columns"] == rec["columns"]
    query = np.vstack([x[::27], [-1, 0, 0, 0], [2, 0, 1, 0]])
    for name in POLICIES:
        model = models[name]
        np.testing.assert_allclose(copies[name].predict(query), model.predict(query), atol=1.e-8)
        np.testing.assert_allclose(model.explain(query, x[0]),
                                   _permutation_oracle(model.predict, query, x[0]), atol=1.e-12)
        if name in ("single", "tree"):
            np.testing.assert_array_equal(model.predict(x), 0.)
        else:
            assert any(k.fields == CATS for k, _ in model.terms)
            np.testing.assert_array_equal(model.predict(x).sum(1) > 0, y)
            np.testing.assert_array_equal(model.predict(query[-2:]), 0.)
            opt = rec["fits"][name]["logistic"]
            assert opt["value"] < opt["start"]


@pytest.mark.parametrize("ngroups", [3, 7])
def test_empty_dictionary_for_constant_and_group_private_cells(ngroups):
    g = np.repeat(np.arange(ngroups, dtype=np.int64), 2)
    x = np.column_stack((g, np.ones(len(g))))
    y = np.arange(len(g)) % 2
    models, record = train(x, y, (0,), g, POLICIES)
    assert record["columns"] == record["norms"] == record["rhs"] == []
    for model in models.values():
        np.testing.assert_array_equal(model.predict(x), np.zeros((len(x), 3)))
        np.testing.assert_array_equal(model.explain(x, x[0]), np.zeros((*x.shape, 3)))


def test_relabelings_are_deduplicated_and_screen_keeps_strong_late_column():
    rng = np.random.default_rng(261021)
    x = rng.integers(2, size=(144, 15)).astype(float)
    g = np.arange(len(x), dtype=np.int64)
    keys, _ = bank(x, set(range(15)), x[:, -1], g)
    selected = {f for k in keys if len(k.fields) == 2 for f in k.fields}
    assert len(selected) == 12 and 14 in selected
    # Duplicate fields can use up a slot before identical partitions collapse.
    x[:, 1] = 7 - x[:, 0]
    keys, codes = bank(x, set(range(15)), x[:, -1], g)
    singles = {k.fields for k in keys if len(k.fields) == 1}
    assert (0,) in singles and (1,) not in singles
    assert all(len(k.fields) <= 2 and not k.count for k in keys)
    assert len({(c[:, None] == c).tobytes() for c in codes.T}) == len(keys)
