"""087. Paired diagnostics, grouped and column games, and decision boundaries."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from research.compact087 import run, report


def panel():
    rows = []
    for i, d in enumerate(np.linspace(-.04, .08, 20)):
        for model in (*run.METHODS, "compact"):
            harm = d if model == "compact" else 0
            rows.append(dict(task=f"task{i}", model=model, fraction90=.4+harm,
                             top3=.7-harm, mask_win=.6-harm, active90=32., top3_rows=32))
    return pd.DataFrame(rows)


def test_familywise_upper_bounds_and_directions():
    frame = panel()
    result = report.harm_bounds(frame)
    assert len(result) == 15
    diag = np.linspace(-.04, .08, 20)
    corrected = t.isf(.05/15, 19)
    bound = diag.mean() + corrected * np.std(diag, ddof=1) / np.sqrt(20)
    np.testing.assert_allclose(result.harm, diag.mean())
    np.testing.assert_allclose(result.upper, bound)
    assert (result.worst == "task19").all()
    assert not result.pass_3pp.any() and result.pass_5pp.all()
    assert not result.pass_0pp.any()
    for malformed in (frame.iloc[:-1], pd.concat([frame.iloc[:-1], frame.iloc[:1]])):
        with pytest.raises(ValueError):
            report.harm_bounds(malformed)


def test_partial_coverage_cannot_earn_noninferiority():
    frame = panel()
    frame[["fraction90", "top3", "mask_win"]] = .5
    frame.loc[0, "active90"] = 31.5
    frame.loc[1, "top3_rows"] = 31
    bounds = report.harm_bounds(frame)
    assert bounds.pass_3pp.sum() == 13
    assert not bounds.pass_0pp.any()  # equality is not a pass
    assert not report.harm_bounds(frame.iloc[:-6]).pass_5pp.any()


def test_diagnostics_from_logits_handle_one_class_and_extremes():
    y = np.zeros(32)
    np.testing.assert_allclose(report.scores(y, y), [np.log(2), .25])
    assert report.scores(y, np.full(32, 1_000.)) == [1_000., 1.]
    for f in (y[:-1], np.full(32, np.inf), np.full(32, np.nan)):
        with pytest.raises(ValueError):
            report.scores(y, f)


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(310, 11))
    x[:, 1:5] = np.eye(4)[rng.integers(4, size=len(x))]
    x[:, 5:10] = np.eye(5)[rng.integers(5, size=len(x))]
    test, train = x[:32], x[32:]
    y = (train[:, 0]*train[:, 10] + 0.3*train[:, 3] + 0.4*train[:, 6] > 0).astype(int)
    model = run.compact.CompactBoost(n_estimators=25, max_gap=1, penalty=0, random_state=1,
                                     width=4, dense=False, pool="both", scale=.5, cost=.25,
                                     extra=0., drift=0., refine=False).fit(train, y)
    design = run.a.make_design("mammography", train, test)  # synthetic columns in this layout
    row = run.explain(model, train, test, design)
    row.update(task="toy", seed=run.SEEDS[0], model="compact", version="toy", width=11, groups=4,
               weights=model.weights_.tolist(), rounds=model.rounds_.tolist(), n_train=len(train),
               n_test=len(test), sample_y=[0, 1]*16, test_logits=row["f"],
               test_scores=report.scores([0, 1]*16, row["f"]), fit_cpu=0., fit_wall=0.,
               data_hash="paired", full_hash="full", hashes={"groups": "g"}, inner_hash="a",
               counts={"linear": 1}, max_columns=4)
    return model, train, test, design, row


def test_grouped_game_and_native_game_match_exhaustive_predictions(synthetic):
    model, train, test, d, row = synthetic
    assert {"spectral", "neuron"} <= {s.challenger.kind for s in model.estimators_[1].steps_
                                      if s.challenger}
    for name in ("columns", "groups"):
        check = row["oracle"][name]
        np.testing.assert_allclose(check["exact"], check["estimate"], atol=1e-12)
    for ref in train[d.background]:
        for sample in test[:3]:
            run.oracle(model, sample, ref, d.groups)
    check = run.oracle(model, test[0], test[0], d.groups)
    assert check["changed"] == 0
    np.testing.assert_array_equal(check["exact"], 0)
    assert run.oracle(model, np.ones(11), np.zeros(11), None) == {"changed": 11}
    assert not np.allclose(row["grouped"], row["native"])
    result = report.inspect_pair(row, row)
    assert result["top3"] == result["group_top3"] == 1
    assert result["aggregation_l1"] > 0 and result["permutation_l1"] > 0
    common = np.mean(row["halves"], axis=1)
    selected = run.a.top3(common)[0]
    replace = np.isin(d.groups, selected)
    modified = np.where(replace, train[d.reserve[0]], test[0])
    actual = abs(model.decision_function(modified[None])[0] - row["f"][0])
    assert row["changes"][0][0][16] == pytest.approx(actual)


def test_replay_rejects_changed_design_seed_and_internal_values(synthetic):
    row = synthetic[-1]
    other = dict(row, seed=run.SEEDS[1], inner_hash="b")
    expected = {(r["task"], r["seed"]): r for r in (row, other)}
    original = report.index_records([row, other], expected, "toy")
    for attr in ("seed", "task", "version", "model", "hashes", "sample_y", "full_hash",
                 "max_columns", *report.PROFILES):
        wrong = dict(other, **{attr: "changed"})
        with pytest.raises(ValueError):
            report.index_records([row, wrong], expected, "toy")
    for invalid in ([row], [row, row, other], [row, dict(other, counts={"state": 1})]):
        with pytest.raises(ValueError):
            report.index_records(invalid, expected, "toy")
    run.repeat_check([dict(row, fit_cpu=3.0), other], original)
    for attr in ("f", "base", "native_base", "grouped_base", "test_logits"):
        wrong = deepcopy(other)
        wrong[attr][0] += 1
        with pytest.raises(ValueError):
            report.inspect_pair(row, wrong)
    wrong = deepcopy(other)
    wrong["oracle"]["groups"]["estimate"][1] += 1
    with pytest.raises(ValueError):
        report.inspect_pair(row, wrong)
    with pytest.raises(ValueError):
        run.repeat_check([row, wrong], original)


def test_full_synthetic_panel_reuses_079_without_rounding(synthetic, tmp_path):
    """Make all six methods identical to expose any drift between scoring paths."""
    row = synthetic[-1]
    tasks = ["left", "right"]
    new, controls, expected = [], [], {}
    for task in tasks:
        for seed in run.SEEDS:
            r = dict(row, task=task, seed=seed, inner_hash=str(seed))
            new.append(r)
            expected[task, seed] = r
            for name in run.METHODS:
                c = dict(r, model=name)
                if name not in ("pulse", "trees"):
                    c["changes"] = np.asarray(r["changes"])[..., :17].tolist()
                    del c["native"]
                controls.append(c)
    baseline, _, _ = run.original_tables(controls, tasks, "toy")
    tables = report.tables(new, baseline, controls, expected, "toy")
    np.testing.assert_array_equal(tables["effects"].harm, 0)
    assert len(tables["tasks"]) == 12
    for field in ("loss32", "brier32", "fraction90", "top3", "mask_win"):
        assert tables["summary"][field].nunique() == 1
    report.save_or_check(tables, tmp_path, write=True)
    report.save_or_check(tables, tmp_path, write=False)
    (tmp_path / "effects.csv").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Recalculation"):
        report.save_or_check(tables, tmp_path, write=False)
