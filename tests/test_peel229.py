"""Residual screen and public classifier, checked against explicit group removal."""
from dataclasses import asdict, replace
from itertools import product
from math import comb

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError

from boostpaths.fast_routes import CompiledAligned
from boostpaths.peel_paths import ResidualRouteBoost
from boostpaths.peel_paths.model import propose
from boostpaths.scale_paths.trajectory import prepare
from boostpaths.step_switch.model import CompetingRouteBoost
from boostpaths.switch_paths.screen import search


PARAMS = dict(random_state=229, n_estimators=9)
GROUPS = np.array([0, 1, 2, 3, 4, 5, 6, 3])
SCREENS = ("residual", "exclude", "original")
SELECTOR = [1, 2, 4, 6]


def cube(main=3, repeats=5):
    """Independent signs, two aliases of one dominant field and a conditional effect."""
    bits = np.array(list(product((-1., 1.), repeat=7)))
    x = np.tile(np.c_[bits, -bits[:, 3]], (repeats*3, 1))
    switch = x[:, SELECTOR].prod(axis=1)
    response = np.where(switch > 0, x[:, 0], x[:, 5])
    take = (np.arange(len(x))//len(bits)) % repeats < main
    response[take] = x[take, 3]
    return x, (response > 0).astype(int), np.arange(len(x)*2//3, len(x))


def proxy(n):
    """A distinct field partly predicts the dominant sign but not the residual."""
    rng = np.random.default_rng(229)
    x = rng.choice([-1., 1.], size=(n, 9))
    x[:, 7] = x[:, 3]
    x[:, 8] = x[:, 3]*np.where(rng.random(n) < .7, 1., -1.)
    switch = x[:, SELECTOR].prod(axis=1)
    response = np.where(rng.random(n) < .65, x[:, 3], np.where(switch > 0, x[:, 0], x[:, 5]))
    return x, (response > 0).astype(int), np.r_[GROUPS, 7]


def rank_signs(grid, sizes, target, groups, rows):
    """Scan all eligible binary cuts with direct centered-vector products."""
    y = target[rows]
    scores = []
    for j in range(len(grid)):
        best = 0.
        for k in range(1, int(sizes[j])):
            right = grid[j, rows] >= k
            if min(right.sum(), (~right).sum()) < max(2, len(rows)//16):
                continue
            sign = 2.*right-1.
            centered = sign - sign.mean()
            numerator = centered @ (y-y.mean())
            gain = numerator**2/(centered @ centered + 4)
            if gain > best:
                best = gain
                info = dict(column=j, cut=k, direction=1 if numerator > 0 else -1)
        if best:
            scores.append((best, info))
    scores.sort(key=lambda item: -item[0])
    top = scores[0]
    runner = next(v for v in scores if groups[v[1]["column"]] != groups[top[1]["column"]])
    return top, runner


def manual(encoded, y, groups, seed, screen):
    """Drop the dominant group's actual columns, then map the learned rule back."""
    grid, cuts, sizes, coords = encoded
    rows = np.random.default_rng([seed, 221]).permutation(len(y))[:24576]
    (ga, a), (gb, b) = rank_signs(grid, sizes, y, groups, rows)
    top = a["column"]
    keep = np.flatnonzero(groups != groups[top])
    info = dict(top=a, runner=b, first=ga, second=gb, removed=None, means=None)
    if (screen == "original" or ga <= 4*gb
            or len(set(groups[keep[sizes[keep] > 1]])) < 3):
        return search(encoded, y, groups, seed), info
    info["removed"] = top
    target = y
    if screen == "residual":
        response = 2.*y - 1.
        signs = np.where(grid[top] >= a["cut"], a["direction"], -a["direction"])
        target = np.empty_like(response)
        info["means"] = []
        for sign in (-1, 1):
            avg = response[rows][signs[rows] == sign].mean()
            info["means"].append(avg)
            target[signs == sign] = (1. + response[signs == sign] - avg)/2.
    subset = grid[keep], [cuts[i] for i in keep], sizes[keep], coords[keep]
    candidate = search(subset, target, groups[keep], seed)
    if candidate is None:
        return None, info
    left = replace(candidate.left, column=int(keep[candidate.left.column]))
    right = replace(candidate.right, column=int(keep[candidate.right.column]))
    cols = tuple(int(keep[i]) for i in candidate.columns)
    return replace(candidate, left=left, right=right, columns=cols), info


def check_rule(encoded, y, groups, screen):
    expected, ref = manual(encoded, y, groups, 229, screen)
    before = [a.copy() for a in (*encoded[:1], *encoded[1], *encoded[2:], y, groups)]
    rule, info = propose(encoded, y, groups, 229, screen)
    assert rule == expected
    for k in ("top", "runner", "removed", "means"):
        assert info[k] == ref[k]
    for k in ("first", "second"):
        assert info[k] == pytest.approx(ref[k], rel=2e-12, abs=1e-14)
    for old, new in zip(before, (encoded[0], *encoded[1], *encoded[2:], y, groups), strict=True):
        np.testing.assert_array_equal(old, new)
    return rule, info


@pytest.mark.parametrize("screen", SCREENS)
def test_disjoint_experts_and_correlated_proxy(screen):
    x, y, groups = proxy(4096)
    rule, info = check_rule(prepare(x, 96), y, groups, screen)
    assert info["top"]["column"] == 3 and info["runner"]["column"] == 8
    assert info["first"] > 4*info["second"]
    experts = {rule.left.column, rule.right.column}
    if screen == "original":
        assert info["removed"] is None and experts == {3, 8}
    else:
        assert info["removed"] == 3 and {3, 7}.isdisjoint(experts.union(rule.columns))
        if screen == "exclude":
            assert 8 in experts
        else:
            assert experts == {0, 5} and set(rule.columns) == set(SELECTOR)


def test_sampling_cap_and_no_peeking_at_excluded_labels():
    x, y, groups = proxy(30000)
    encoded = prepare(x, 96)
    reference = check_rule(encoded, y, groups, "residual")
    assert reference[1]["removed"] == 3
    outside = np.random.default_rng([229, 221]).permutation(len(y))[24576:]
    y[outside] = 1-y[outside]
    assert propose(encoded, y, groups, 229, "residual") == reference


@pytest.mark.parametrize("main,repeats", [(1, 2), (2, 5), (3, 5)])
def test_strict_fourfold_threshold(main, repeats):
    x, y, va = cube(main, repeats)
    grid = prepare(x[:va[0]], 96)
    _, info = check_rule(grid, y[:va[0]], GROUPS, "residual")
    if 2*main == repeats:
        assert info["first"] == 4*info["second"]
    assert info["removed"] == (3 if 2*main > repeats else None)


@pytest.mark.parametrize("screen", ["residual", "exclude"])
def test_two_remaining_groups_keep_original_search(screen):
    x, y, va = cube()
    grid, y = prepare(x[:va[0]], 96), y[:va[0]]
    groups = np.array([0, 1, 1, 2, 1, 0, 1, 2])
    rule, info = check_rule(grid, y, groups, screen)
    assert info["first"] > 4*info["second"]
    assert info["removed"] is None and info["means"] is None
    assert rule is not None and rule == search(grid, y, groups, 229)
    assert 3 in (rule.left.column, rule.right.column)


def test_exactly_three_varying_groups_suffice_and_constants_do_not_count():
    x, y, va = cube()
    groups = np.array([0, 1, 1, 2, 0, 1, 3, 2])
    y = y[:va[0]]
    _, info = check_rule(prepare(x[:va[0]], 96), y, groups, "exclude")
    assert info["removed"] == 3
    x[:, 6] = 0.
    _, info = check_rule(prepare(x[:va[0]], 96), y, groups, "exclude")
    assert info["removed"] is None


def test_small_or_no_runner():
    x, y, _ = cube()
    for data, groups in [(x[:127], GROUPS), (x, np.zeros(8, int)), (np.ones_like(x), GROUPS)]:
        rule, info = propose(prepare(data, 96), y[:len(data)], groups, 229, "residual")
        assert rule is info["top"] is info["runner"] is info["removed"] is None
        assert info["first"] == info["second"] == 0.


def test_continuous_negative_sign_and_nonmedian_cut():
    rng = np.random.default_rng(1168)
    x = rng.normal(size=(1024, 6))
    weak = np.where(x[:, 0] > 0., x[:, 2], x[:, 3])
    y = np.where(rng.random(len(x)) < .7, x[:, 1] < -.57, weak > .2).astype(int)
    rule, info = check_rule(prepare(x, 96), y, np.arange(6), "residual")
    assert rule is not None and info["removed"] == 1
    assert info["top"]["direction"] == -1 and 10 < info["top"]["cut"] < 42


def fit(screen, flip=False):
    x, y, va = cube()
    if flip:
        y[va] = 1-y[va]
    labels = np.where(y, "yes", "no")
    model = clone(ResidualRouteBoost(**PARAMS, screen=screen))
    assert is_classifier(model) and model.get_params() == dict(PARAMS, screen=screen)
    assert model.fit(x, labels, validation_indices=va, groups=GROUPS) is model
    assert not hasattr(clone(model), "screening_")
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    return model


@pytest.fixture(scope="module")
def fitted():
    return {screen: fit(screen) for screen in SCREENS}


def test_original_matches_competing_estimator(fitted):
    x, y, va = cube()
    old = CompetingRouteBoost(**PARAMS, mode="all").fit(
        x, np.where(y, "yes", "no"), groups=GROUPS, validation_indices=va)
    m = fitted["original"]
    assert m.competition_ == old.competition_ and m.screening_["removed"] is None
    for field in ("weights_", "rounds_", "validation_loss_", "pruning_stats_",
                  "aligned_counts_", "field_retention_"):
        np.testing.assert_array_equal(getattr(m, field), getattr(old, field))
    for k in ("predict", "predict_proba", "decision_function"):
        np.testing.assert_array_equal(getattr(m, k)(x), getattr(old, k)(x))


@pytest.mark.parametrize("screen", ["residual", "exclude"])
def test_auxiliary_exclusion_only_and_switch_selected(fitted, screen):
    x, y, va = cube()
    m = fitted[screen]
    plain = fitted["original"]
    rule, info = manual(prepare(x[:va[0]], 96), y[:va[0]], GROUPS, 229, screen)
    assert info["removed"] == m.screening_["removed"] == 3
    assert m.competition_["rule"] == asdict(rule)
    assert m.competition_["refit"] == m.competition_["rule"]
    assert set(rule.columns) == set(SELECTOR)
    assert {rule.left.column, rule.right.column} == {0, 5}
    assert set(m.competition_["sequence"]) >= {"next", "switch"}
    assert "switch" in m.competition_["inner"]
    trees = m.estimators_[1][3]
    assert len(trees) == m.rounds_[1] == len(m.competition_["sequence"])
    assert any({3, 7}.intersection(tree.fields) for tree in trees)
    for name, tree in zip(m.competition_["sequence"], trees, strict=True):
        if name != "next":
            assert {3, 7}.isdisjoint(tree.fields)
    for i in (0, 2, 3, 4, 5):
        np.testing.assert_array_equal(m.validation_curves_[i], plain.validation_curves_[i])
        assert m.rounds_[i] == plain.rounds_[i]


def test_no_validation_label_leakage(fitted):
    original, changed = fitted["residual"], fit("residual", flip=True)
    assert original.screening_ == changed.screening_
    for field in ("rule", "inner"):
        assert original.competition_[field] == changed.competition_[field]
    before, after = original.validation_curves_[1], changed.validation_curves_[1]
    assert len(before) == len(after) == PARAMS["n_estimators"]
    assert not np.array_equal(before, after)
    assert original.rounds_[1] > changed.rounds_[1]


def test_snapshot_and_full_column_and_group_coalitions(fitted):
    model = fitted["residual"]
    fast = CompiledAligned().capture(model)
    x = cube()[0][[0, 1, 21, 54, 60, 83, 106, 127]]
    ref = x[0]
    logits = model.decision_function(x)
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], expit(logits), rtol=0., atol=1e-14)
    for k in ("decision_function", "predict", "predict_proba"):
        np.testing.assert_array_equal(getattr(model, k)(x), getattr(fast, k)(x))
    for groups in (None, GROUPS, np.array([3, 0, 1, 1, 0, 3, 2, 1])):
        base, phi = model.explain(x, reference=ref, groups=groups)
        b, snapshot = fast.explain(x, reference=ref, groups=groups)
        np.testing.assert_array_equal(snapshot, phi)
        assert base == b == logits[0]
        np.testing.assert_allclose(base+phi.sum(axis=1), logits, rtol=0., atol=2e-12)
        ids = np.arange(x.shape[1]) if groups is None else groups
        d = int(ids.max()+1)
        masks = np.arange(1 << d)[:, None, None] & (1 << ids)
        hybrids = np.where(masks, x, ref)
        values = model.decision_function(hybrids.reshape(-1, x.shape[1])).reshape(1 << d, len(x))
        for j in range(d):
            bit = 1 << j
            exact = sum((values[k | bit]-values[k])/(d*comb(d-1, k.bit_count()))
                        for k in range(1 << d) if not k & bit)
            np.testing.assert_allclose(phi[:, j], exact, rtol=0., atol=2e-12)


def test_validation_and_defaults():
    x, y, _ = cube()
    model = ResidualRouteBoost(n_estimators=1)
    assert model.screen == "residual"
    with pytest.raises(NotFittedError):
        model.decision_function(x)
    for value in (None, "all", 4, ["residual"]):
        with pytest.raises(ValueError):
            model.set_params(screen=value).fit(x, y)
        with pytest.raises(ValueError):
            propose(prepare(x, 96), y, GROUPS, 229, value)
    model.set_params(screen="residual")
    with pytest.raises(ValueError):
        model.fit(x, y, groups=GROUPS+1)
    with pytest.raises(ValueError):
        model.fit(x, y, validation_indices=[0, 0])
    with pytest.raises(ValueError):
        model.fit(x, y*0)
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        model.fit(x, y)
