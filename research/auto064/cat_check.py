"""Audit strong scheduling and fold accounting without training any trees."""

import sys
from pathlib import Path
from unittest.mock import patch

import cat64
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "maxbias"))
import competitors


def run():
    assert competitors.CAT_GRID == cat64.STRONG
    archive = pd.read_csv(HERE.parent / "gate062" / "dev_cat.csv")
    old = archive.query("model=='CatCVx3' and fallback==0")
    assert len(old) == 167
    np.testing.assert_array_equal(
        old.choice, old[["oof0", "oof1", "oof2", "oof3"]].values.argmin(axis=1)
    )

    x = np.arange(24).reshape(-1, 1)
    y = x[:, 0] % 2
    seed = 1234
    folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y))
    requests = []

    def record(a, b, s, c):
        rows = a[:, 0].astype(int)
        np.testing.assert_array_equal(b, y[rows])
        key = (tuple(rows), s, cat64.STRONG.index(c))
        requests.append(key)
        return key

    def fake_margin(model, query, end=0):
        ids, s, i = model
        rows = query.get_features()[:, 0].astype(int)
        if len(ids) < len(y):
            assert not set(rows).intersection(ids)
        return (2 * (rows % 2) - 1) * (1.0 - abs(i - 2)) + ((s - seed) % 8192) ** 2 / 5

    with (
        patch.object(cat64, "_train", record),
        patch.object(cat64, "_margin", fake_margin),
    ):
        model = cat64.fit(x, y, folds, seed, "strong")
        assert model.choice_ == 2 and model.fit_count_ == 21
        expected = [
            (tuple(a), seed + 8192 * k, i)
            for i in range(4)
            for k, (a, _) in enumerate(folds)
        ]
        expected.extend(
            (tuple(a), seed + 8192 * k + m, 2)
            for m in (1, 2)
            for k, (a, _) in enumerate(folds)
        )
        expected.extend((tuple(range(24)), seed + 24576 + m, 2) for m in range(3))
        assert requests == expected
        raw = 2 * y - 1 + 1 / 3
        a, b = competitors.calibration_params(raw, y)
        np.testing.assert_allclose(model.raw_margin(x), raw)
        np.testing.assert_allclose(
            model.decision_function(x), a * raw + b, atol=1.0e-10
        )

    def small_record(a, b, s, config):
        rows = a[:, 0].astype(int)
        np.testing.assert_array_equal(b, y[rows])
        requests.append((tuple(rows), s, config["iterations"]))
        return (tuple(rows), s, 2)

    with (
        patch.object(cat64, "_train", small_record),
        patch.object(cat64, "_margin", fake_margin),
    ):
        for profile, limit, selected in (
            ("fast", 96, 96),
            ("full", 256, 64),
            ("short", 48, 48),
        ):
            requests.clear()
            # The default and explicit profiles all use three folds, followed by one refit.
            m = (
                cat64.fit(x, y, folds, seed)
                if profile == "fast"
                else cat64.fit(x, y, folds, seed, profile)
            )
            assert m.profile == profile and m.fit_count_ == 4 and m.choice_ == 0
            assert requests == [
                (tuple(a), seed + k * 8192, limit) for k, (a, _) in enumerate(folds)
            ] + [(tuple(range(24)), seed + 24576, selected)]
    for profile in ("short", "fast", "full", "strong"):
        flat = cat64.fit(np.ones_like(x), y, folds, seed, profile)
        assert flat.fit_count_ == 0
        np.testing.assert_allclose(flat.predict_proba(x)[:, 1], 0.5)
        with patch.object(cat64, "_train", side_effect=AssertionError):
            for minority in (0, 1, 2):
                rare = np.zeros(len(y))
                rare[:minority] = 1
                for target in (rare, 1 - rare):
                    base = cat64.fit(x, target, [], seed, profile)
                    assert base.fallback_ and base.fit_count_ == 0
                    np.testing.assert_allclose(
                        base.predict_proba(x)[:, 1], (target.sum() + 0.5) / 25
                    )
            try:
                cat64.fit(x, y, folds[:2], seed, profile)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid folds accepted")
    print("Archive grid, mocked scheduling, calibration, fallback and bad folds passed")


if __name__ == "__main__":
    run()
