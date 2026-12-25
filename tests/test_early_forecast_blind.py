"""Independent checks of the 045 seal at 5aab64d. Never generate a future label."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import early_core as ec, early_diagnostics as diag
from boostpaths import early_forecast as seal, early_paths, temporal_core as c

LEDGER = Path("results/045/forecasts.csv")
PUBLISHED = "e1b8380b328c5cfbd482ac4db983d9b3c09780206bf161aba5500ff372af0013"
SEED = 101_000_000  # panel 1, consumer, replicate 0


def _digest(X):
    return sha256(X.astype("<f8").tobytes(order="C")).hexdigest()


@pytest.fixture(scope="module")
def blind():
    captured = {}
    draw, forecast = c.draw, diag.forecast

    def forbidden(*args, **kwargs):
        pytest.fail("Outcome generation or evaluation during the forecast")

    def historical(world, n, seed):
        assert SEED + 1 <= seed <= SEED + 5
        data = draw(world, n, seed)
        # Even the mature block's oracle probabilities should be unnecessary.
        return SimpleNamespace(X=data.X, y=data.y)

    def observe(fits, validation, arrays, seeds):
        assert len(fits) == 2 and all(len(group) == 8 for group in fits)
        assert seeds == (SEED + 40, SEED + 41)
        for X in arrays:
            assert type(X) is np.ndarray and X.shape[1] == 12
            X.flags.writeable = False
        captured.update(fits=fits, validation=validation, arrays=arrays, seeds=seeds)
        return forecast(fits, validation, arrays, seeds)

    with pytest.MonkeyPatch.context() as patch:
        for module, name in ((ec, "futures"), (ec, "probability"), (ec, "evaluate"), (c, "score")):
            patch.setattr(module, name, forbidden)
        patch.setattr(c, "draw", historical)
        patch.setattr(diag, "forecast", observe)
        rows = seal.job(("consumer", 0))
    return SimpleNamespace(rows=rows, **captured)


def test_published_features_only_replay(blind):
    # Anchor in the published file, independently of local freeze.json.
    assert sha256(LEDGER.read_bytes()).hexdigest() == PUBLISHED
    records = c.table(LEDGER)
    assert len(records) == 672
    expected = ec.new_x(SEED, blind=True)
    assert _digest(expected["test"]) != _digest(ec.new_x(SEED)["test"])
    np.testing.assert_array_equal(blind.validation.X, c.draw("consumer", 1200, SEED + 5).X)
    for row, frozen, X in zip(blind.rows, records[:7], blind.arrays[1:], strict=True):
        assert row["horizon"] == frozen["horizon"]
        assert _digest(expected["test"]) == _digest(blind.arrays[0]) == frozen["test_x"]
        assert _digest(expected[row["horizon"]]) == _digest(X) == frozen["target_x"]
        for k, value in row.items():
            if isinstance(value, float):
                assert value == pytest.approx(float(frozen[k]), rel=0., abs=1e-10)
            else:
                assert str(value) == frozen[k]
    for batch in range(0, len(records), 7):
        for j, k in ((0, 5), (2, 6)):
            a, b = records[batch + j], records[batch + k]
            assert dict(a, horizon=b["horizon"]) == b


def test_unlabeled_inputs_order_and_substitution(blind):
    test, h0, near, far = [a[:129] for a in blind.arrays[:4]]

    def predict(*targets):
        return diag.forecast(blind.fits, blind.validation, [test, *targets], blind.seeds)

    for invalid in (blind.validation, blind.validation.y, np.full_like(h0, np.nan)):
        with pytest.raises(TypeError):
            predict(invalid)
    a, b, d = predict(h0, near, far)
    changed = near.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], np.inf)
    permuted = predict(far, changed, h0, near)
    assert c.csv_bytes([d, a, b]) == c.csv_bytes([permuted[i] for i in (0, 2, 3)])
    assert permuted[1]["target_x"] == _digest(changed) != b["target_x"]


@pytest.mark.parametrize("field", ["test_x", "target_x", "free", "conservative"])
def test_scoring_join_rejects_replaced_matrix_or_model(monkeypatch, field):
    """Stop before any loss is read. No observed outcomes or target files are used."""
    from boostpaths import early_scoring as scoring

    sealed = c.table(LEDGER)[0]
    changed = dict(sealed, **{field: "0" * 64})
    # Only the key columns are provided, no numerical outcomes.
    metrics = [dict(world="consumer", rep="0", profile=p, period=k)
               for p in ec.PROFILES for k in ("train", "within", "validation", "test", *ec.FUTURES)]
    monkeypatch.setattr(scoring.arc, "history_keys", lambda: [("consumer", 0)])
    monkeypatch.setattr(scoring.frozen, "check", lambda folder: [sealed])
    monkeypatch.setattr(scoring.c, "table", lambda path: {"metrics.csv.gz": metrics,
                                                         "targets.csv": [changed]}[path.name])
    with pytest.raises(ValueError, match="differ from sealed prediction"):
        scoring.read(LEDGER.parent)


def _features(blind, X):
    winners = [min(group, key=lambda a: a.val) for group in blind.fits]
    logits = np.column_stack([a.z(X, "slope") for a in winners])
    sd = [np.std([a.z(X, "raw") for a in group], axis=0) for group in blind.fits]
    paths = [early_paths.describe(a.model, X, a.trees, SEED + 40 + j)
             for j, a in enumerate(winners)]
    base = np.column_stack((X, logits, *sd, paths[0][0], paths[1][0]))
    assert base.shape[1] == 48
    extra = [np.column_stack((o, shuffled)) for _, o, shuffled in paths]
    return logits, [base, *(np.column_stack((base, left, right))
                            for left, right in zip(extra[0].T, extra[1].T, strict=True))]


def test_refit_base_order_and_eight_controls_by_augmented_least_squares(blind):
    logits, train = _features(blind, blind.validation.X)
    _, test = _features(blind, blind.arrays[0])
    _, far = _features(blind, blind.arrays[3])
    losses = np.logaddexp(0., (1. - 2. * blind.validation.y[:, None]) * logits)
    target = losses[:, 0] - losses[:, 1]
    names = ("base", "order", *(f"shuffle{j}" for j in range(8)))
    assert blind.rows[2]["horizon"] == "far"
    for name, X, E, H in zip(names, train, test, far, strict=True):
        mu, sd = X.mean(axis=0), X.std(axis=0)
        keep = sd > 1e-12

        def design(A):
            return np.column_stack((np.ones(len(A)), (A[:, keep] - mu[keep]) / sd[keep]))

        penalty = np.sqrt(.05 * len(X)) * np.eye(1 + keep.sum())[1:]
        lhs = np.vstack((design(X), penalty))
        rhs = np.r_[target, np.zeros(len(penalty))]
        coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        prediction = (design(H) @ coef).mean() - (design(E) @ coef).mean()
        assert prediction == pytest.approx(blind.rows[2][name], rel=0., abs=1e-11)


def test_transport_uses_held_out_odds_then_clips_and_normalizes(monkeypatch):
    source = np.arange(7.)[:, None]
    new = np.arange(10., 19.)[:, None]
    odds = np.array([.01, .1, .2, 1., 2., 10., 100.])
    losses = np.arange(7.) ** 2
    folds = []

    def classifier(X, y, predict, *, balanced):
        k = len(folds)
        folds.append(k)
        assert balanced
        np.testing.assert_array_equal(X[y == 0], source[1-k::2])
        np.testing.assert_array_equal(X[y == 1], new[1-k::2])
        np.testing.assert_array_equal(predict, source[k::2])
        return np.log(odds[k::2])

    monkeypatch.setattr(diag, "logistic", classifier)
    estimate, ess, fraction = diag.transport(source, new, losses)
    weights = np.clip(odds, .05, 20.)
    assert folds == [0, 1]
    assert estimate == pytest.approx(np.average(losses, weights=weights))
    assert ess == pytest.approx(weights.sum()**2 / np.square(weights).sum())
    assert fraction == pytest.approx(2/7)
