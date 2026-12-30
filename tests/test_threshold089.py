"""Verify first-screen conditioning, threshold gain and paired-law diagnostics."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.threshold089 import run as experiment


def test_population_agreement_handles_absent_and_shifted_columns():
    agreement = experiment.agreement
    assert agreement({1: -.7, 3: .7}, {3: .7, 1: -.7}) == 1.
    # Missing a balanced independent sign makes the two products uncorrelated.
    assert agreement({1: -.7, 3: 0.}, {1: -.7, 5: 1.}) == .5
    truth = {3: .65, 1: -.65, 2: .65}
    proposed = {1: -.65, 2: .42, 0: .91}
    x = np.random.default_rng(42).normal(size=(200000, 4))

    def signs(thresholds):
        return experiment.product(x, list(thresholds), list(thresholds.values()))

    probability = agreement(truth, proposed)
    assert probability == pytest.approx((signs(truth) == signs(proposed)).mean(), abs=.004)
    assert probability == agreement(proposed, truth)


@pytest.mark.parametrize("order", [3, 4])
def test_two_pass_gain_matches_direct_coordinate_search(order):
    rng = np.random.default_rng(8991 + order)
    x = rng.normal(size=(1024, 8))
    bins, thresholds, limits, initial, _ = experiment.grid(x)
    rows = rng.permutation(len(x))[:631]
    cols = np.arange(order)
    r = experiment.product(x[rows], cols, .65 * (-1.)**cols) * .4 + rng.normal(0, .1, len(rows))
    h = rng.uniform(.05, .25, len(rows))
    start = initial[cols]
    selected, before, after = experiment.move_cuts(bins, limits, rows, cols, start, r, h, 6., 2)

    def direct(indices):
        cuts = [thresholds[c][i] for c, i in zip(cols, indices)]
        s = experiment.product(x[rows], cols, cuts)
        centered = s - (s @ h) / h.sum()
        return (centered @ r)**2 / (h @ centered**2 + 6.)

    best = direct(start)
    assert before == pytest.approx(best)
    expected = start.copy()
    for _ in range(2):
        for j in cols:
            for k in range(limits[j]):
                b = bins[j, rows]
                if (b == k).any() and min((b <= k).sum(), (b > k).sum()) >= .1 * len(rows):
                    proposal = expected.copy()
                    proposal[j] = k
                    value = direct(proposal)
                    if value > best + 1e-10:
                        expected, best = proposal, value
    np.testing.assert_array_equal(selected, expected)
    np.testing.assert_array_equal(start, initial[cols])
    assert after == pytest.approx(best)


def test_first_screen_matches_084_and_distinguishes_wrong_columns():
    case = (80, 3)
    previous = {(r["order"], r["shift"]): r for r in experiment.screen.work(case)}
    rows = experiment.first(case)
    assert len(rows) == 12
    for r in rows:
        old = previous[r["order"], r["shift"]]
        assert (r["seed"], r["included"]) == (old["seed"], old["included"])
        assert r["correct"] == (1 if r["mode"] == "truth" else old[r["mode"]])
        assert r["end"] >= r["start"]
        if not r["correct"] and not r["shift"]:
            assert r["exact_median"] == r["exact_refine"] == .5
        if r["mode"] == "truth" and r["shift"]:
            assert r["exact_refine"] > .95 > r["exact_median"]
        assert abs(r["refine"] - r["exact_refine"]) < .02


def test_full_fit_preserves_tree_path_and_audits_actual_thresholds():
    median, refined = experiment.full((0, "shifted3"))
    assert median["changed"] == 0
    assert median["data_hash"] == refined["data_hash"]
    assert median["tree_hash"] == refined["tree_hash"]
    assert median["tree_loss"] == refined["tree_loss"]
    assert 0 < refined["changed_true"] <= refined["changed"] <= refined["products"]
    assert refined["top_agreement"] > .95


def test_archived_ids_and_summary_recomputation():
    rows = pd.read_csv(experiment.ROOT / "laws.csv", keep_default_na=False, dtype={"truth": str})
    result = experiment.laws_report(rows)
    assert experiment.encode(result) == (experiment.ROOT / "effects.csv").read_bytes()
    assert (result.wins + result.ties + result.losses == 8).all()
    tampered = rows.copy()
    tampered.loc[0, "data_hash"] = "0"*64
    with pytest.raises(ValueError, match="paired"):
        experiment.laws_report(tampered)
    wrong = pd.read_csv(experiment.ROOT / "screen.csv")
    wrong.loc[0, "correct"] = 0
    with pytest.raises(AssertionError):
        experiment.screen_report(wrong)
