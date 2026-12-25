"""Protocol 015. Input separation, nesting and numerical diagnostic features."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from boostpaths import engines, exposure as study


CFG = json.loads(Path("experiments/015.json").read_text(encoding="utf-8"))


def test_source_and_test_streams_are_disjoint():
    # The final noise coordinate identifies a generated company even after changing A.
    company, uniforms, seeds = [], [], []
    for source, size in [(True, CFG["source_replicates"]), (False, CFG["replicates"])]:
        for i in range(size):
            plan = study.design(CFG, source, i)
            company.extend(s.X[:, -1] for s in (plan.past, plan.extra, plan.query))
            seeds.extend([plan.seed, plan.shuffle])
            uniforms.extend(plan.uniforms)
            assert np.all(plan.past.amount <= 25)
            for s in (plan.extra, plan.query):
                assert np.all((25 < s.amount) & (s.amount <= 50))
            np.testing.assert_array_equal(plan.anchor.X[:, 2:], plan.query.X[:, 2:])
            np.testing.assert_allclose(plan.anchor.X[:, 0], 25 / plan.query.revenue)
            np.testing.assert_allclose(plan.anchor.X[:, 1], (plan.query.debt+25) / plan.query.revenue)
    for values in (np.concatenate(company), uniforms, seeds):
        assert len(np.unique(values)) == len(values)


def test_hidden_shift_changes_only_the_additional_outcomes():
    plan = study.design(CFG, False, 0)
    for sign in (-1, 0, 1):
        for sample in (plan.past, plan.anchor):
            np.testing.assert_array_equal(study.truth(sample, sign), sample.p)
        odds = plan.extra.p / (1 - plan.extra.p)
        odds *= 2 ** (sign * (plan.extra.amount-25) / 25)
        prob = odds / (1 + odds)
        np.testing.assert_allclose(study.truth(plan.extra, sign), prob)
        data = study.training(plan, 100, sign)
        for size in (0, 9, 100):
            x, y, a = study.training(plan, size, sign)
            assert len(x) == 3000 + size
            for full, prefix in zip(data, (x, y, a), strict=True):
                np.testing.assert_array_equal(full[:len(prefix)], prefix)
            np.testing.assert_array_equal(x[:3000], plan.past.X)
            np.testing.assert_array_equal(y[:3000], plan.past.y)
            np.testing.assert_array_equal(y[3000:], plan.uniforms[:size] < prob[:size])
    for size in (-1, 101):
        with pytest.raises(ValueError):
            study.training(plan, size, 1)


def test_neighborhood_by_exhaustive_distances():
    plan = study.design(CFG, True, 2)
    train, _, amounts = study.training(plan, 9, 0)
    x, a = plan.query.X[:11], plan.query.amount[:11]
    base, hist = study.neighborhood(train, amounts, x, a)
    np.testing.assert_array_equal(base[:, :10], x)
    for i, (row, value) in enumerate(zip(x, a, strict=True)):
        dr = abs(train[:, 0] - row[0])
        da = abs(amounts-value)
        dx = np.linalg.norm((train-row)/train.std(axis=0), axis=1)
        joint = np.hypot(dr/train[:, 0].std(), da/amounts.std())
        np.testing.assert_allclose(base[i, 10:], [
            dx.min(), np.sort(dx)[:5].mean(), np.sort(dr)[4], sum(dr <= .05)])
        np.testing.assert_allclose(hist[i], [
            np.sort(da)[4], sum(da <= 2.5), sum(amounts >= value), np.sort(joint)[4],
            sum((dr <= .05) & (da <= 2.5))])


@pytest.mark.parametrize("algorithm", CFG["algorithms"])
def test_path_features_reconstruct_native_pairs(algorithm):
    pytest.importorskip(algorithm)
    plan = study.design(CFG, True, 1)
    x, y, _ = study.training(plan, 9, 1)
    model = engines.fit(algorithm, x, y, plan.seed, iterations=12)
    high, low = plan.query.X[:18], plan.anchor.X[:18]
    q, q25, blocks = study.trace_blocks(algorithm, model, x, high, low, plan.shuffle)
    top = engines.prediction_path(algorithm, model, high)
    ref = engines.prediction_path(algorithm, model, low)
    np.testing.assert_allclose(q, expit(engines.margin(algorithm, model, high)))
    np.testing.assert_allclose(q25, expit(engines.margin(algorithm, model, low)))
    np.testing.assert_array_equal(blocks["response"]["leaves"][:, -1],
                                  (top.leaf != ref.leaf).mean(axis=1))
    v = top.increments
    for target, steps in [("error", v), ("response", v-ref.increments)]:
        block = blocks[target]
        np.testing.assert_allclose(block["bag"][:, 0], np.abs(steps).sum(axis=1))
        np.testing.assert_allclose(block["ordered"][:, 3], steps[:, -3:].sum(axis=1))
        perm = np.random.default_rng(plan.shuffle).permutation(12)
        np.testing.assert_allclose(block["permuted"][:, 3], steps[:, perm[-3:]].sum(axis=1))


def test_test_labels_probabilities_and_anchor_are_not_used_as_error_features():
    cfg = {**CFG, "iterations": 12, "queries": 24}
    plan = study.design(cfg, False, 1)

    def evaluate(p):
        return study.panel(cfg, "catboost", p, 9, 1)[:3]

    blocks, targets, direct = evaluate(plan)
    # Change query truth and anchor truth while keeping model inputs unchanged.
    future = replace(plan.query, y=1-plan.query.y, p=1-plan.query.p)
    anchor = replace(plan.anchor, p=1-plan.anchor.p)
    changed, outcomes, new_direct = evaluate(replace(plan, query=future, anchor=anchor))
    for label in ("error", "response"):
        assert not np.array_equal(outcomes[label], targets[label])
        for name, value in blocks[label].items():
            np.testing.assert_array_equal(changed[label][name], value)
    for name in direct:
        np.testing.assert_array_equal(new_direct[name], direct[name])
    # Deliberately break physical consistency to isolate the anchor and amount inputs.
    other, _, _ = evaluate(replace(plan, anchor=plan.query,
                                   query=replace(plan.query, amount=plan.query.amount[::-1])))
    for name in study.BLOCKS["path"]:
        np.testing.assert_array_equal(other["error"][name], blocks["error"][name])
    assert not np.array_equal(other["response"]["model"], blocks["response"]["model"])
    assert not np.array_equal(other["error"]["amount"], blocks["error"]["amount"])
