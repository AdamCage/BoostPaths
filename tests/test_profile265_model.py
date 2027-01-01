"""Integration checks from raw columns up to compiled reference contributions."""
import itertools
from math import comb
import pickle
import unittest

import numpy as np
from sklearn.base import clone

from boostpaths.profile_paths import ProfileBoost, ProfilePath


def example():
    rng = np.random.default_rng(265012)
    x = rng.normal(size=(540, 4))
    x[:, :2] = rng.integers(0, 5, size=(len(x), 2))
    y = (x[:, 0] == x[:, 1])*2.4+x[:, 2]+rng.normal(size=len(x)) > .45
    x[-1, 0] = 77
    return x, np.where(y, "yes", "no")


def shap(model, x, r):
    p = len(r)
    mask = np.array(list(itertools.product([False, True], repeat=p)))
    grid = np.where(mask[:, None, :], x[None], r)
    f = model.decision_function(grid.reshape(-1, p)).reshape(len(mask), -1)
    out = np.zeros_like(x)
    for j in range(p):
        for i in np.flatnonzero(~mask[:, j]):
            out[:, j] += (f[i+2**(p-j-1)]-f[i])/(p*comb(p-1, mask[i].sum()))
    return f[0, 0], out


class TestProfileBoost(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = example()
        cls.kw = dict(cats=[0, 1], eval_set=(cls.x[400:520], cls.y[400:520]),
                      entities=np.arange(400)//2, validation_entities=np.arange(120)//3)
        cls.models = ProfileBoost(n_estimators=16, patience=6).fit_family(cls.x[:400], cls.y[:400], **cls.kw)

    def test_exact_finite_games(self):
        for m in self.models.values():
            x, refs = self.x[-5:], self.x[:3]
            base, phi = m.explain(x, reference=refs)
            b, v = zip(*(shap(m, x, r) for r in refs), strict=True)
            np.testing.assert_allclose(base, np.mean(b), atol=1.e-10)
            np.testing.assert_allclose(phi, np.mean(v, axis=0), atol=1.e-10)
            np.testing.assert_allclose(base+phi.sum(1), m.decision_function(x), atol=1.e-10)

    def test_compilation_and_roles(self):
        for k, m in self.models.items():
            self.assertLess(m.merge_error_, 1.e-10)
            self.assertEqual(len(m.estimators_), 6)
            self.assertEqual(len(m.crossfit_["records"]), 5)
            self.assertLess(np.ptp(m.validation_fold_.reshape(-1, 3), axis=1).max(), 1)
            np.testing.assert_allclose(m.slopes_, np.mean(
                [h["fits"][k]["blocks"] for h in m.calibration_], axis=0))
            for h in m.calibration_:
                u = h["fits"][k]
                self.assertAlmostEqual(h["beta"], np.mean([s["slope"] for s in h["paths"]]))
                np.testing.assert_allclose(np.array(u["blocks"])-u["correction"],
                    np.full(3, h["beta"]*sum(u["weights"]) if k == "bundle" else 0.), atol=1.e-12)
                self.assertLess(u["compile_error"], 1.e-10)
        self.assertFalse(self.models["tree"].tables_.terms)
        self.assertGreater(len(self.models["bundle"].tables_.terms), 0)

    def test_label_roles(self):
        m = self.models["bundle"]
        valid, labels = self.kw["eval_set"]
        y = labels.copy()
        idx = m.validation_fold_ == 0
        y[idx] = np.where(y[idx] == "yes", "no", "yes")
        changed = clone(m).fit(self.x[:400], self.y[:400], **dict(self.kw, eval_set=(valid, y)))
        self.assertEqual(m.crossfit_, changed.crossfit_)
        self.assertEqual(m.dictionary_, changed.dictionary_)
        self.assertEqual(m.calibration_[1]["paths"], changed.calibration_[1]["paths"])
        self.assertNotEqual(m.calibration_[0]["paths"], changed.calibration_[0]["paths"])

    def test_predicted_classes_and_batches(self):
        for m in self.models.values():
            x = self.x[-8:]
            saved = pickle.loads(pickle.dumps(m))
            np.testing.assert_allclose(saved.predict_proba(x).sum(axis=1), 1.)
            np.testing.assert_array_equal(m.decision_function(x),
                                          [saved.decision_function(r[None])[0] for r in x])
            np.testing.assert_array_equal(saved.predict(x), np.where(m.decision_function(x)>0., "yes", "no"))

    def test_zero_signal(self):
        x, y = self.x[:200], self.y[:200]
        fits = [ProfilePath(n_estimators=8, max_depth=3, strategy=k).fit(
                    x, y, offsets=(np.zeros(len(y)), None)) for k in ("profile", "after", "residual")]
        for m in fits:
            self.assertEqual(m.slope_, 0.)
            np.testing.assert_array_equal(m.rules_, fits[0].rules_)
            np.testing.assert_array_equal(m.values_, fits[0].values_)

    def test_signed_rescaling(self):
        x, y, signal = self.x[:200], self.y[:200], self.x[:200, 3]
        fits = [ProfilePath(n_estimators=15, max_depth=3, ridge=4.*r*r).fit(
            x, y, offsets=(r*signal, None)) for r in (1., -2.)]
        np.testing.assert_array_equal(fits[0].rules_, fits[1].rules_)
        np.testing.assert_allclose(fits[0].values_, fits[1].values_, atol=1.e-10)
        np.testing.assert_allclose(fits[0].steps_, -2.*fits[1].steps_, atol=1.e-10)

    def test_malformed_inputs(self):
        x, y = self.x[:100], self.y[:100]
        for offsets in (None, (np.zeros(len(y)+1), None), (np.full(100, np.nan), None)):
            with self.assertRaises(ValueError):
                ProfilePath().fit(x, y, offsets=offsets)
        for kw in (dict(strategy="unknown"), dict(ridge=0.), dict(ridge=True), dict(ridge=np.nan)):
            with self.assertRaises(ValueError):
                ProfilePath(**kw).fit(x, y, offsets=(np.zeros(len(y)), None))
        for kw in (dict(policy="unknown"), dict(random_state=-1)):
            with self.assertRaises(ValueError):
                ProfileBoost(**kw).fit(x, y, eval_set=(x, y))
        with self.assertRaises(ValueError):
            ProfileBoost().fit(x, y, eval_set=(x, y), validation_entities=np.ones(len(x), int))

    def test_constant_columns(self):
        x, y = np.ones((100, 2)), self.y[:100]
        m = ProfilePath(n_estimators=9).fit(x, y, offsets=(self.x[:100, 2], None))
        self.assertEqual(np.count_nonzero(m.rules_ >= 0), 0)
        self.assertAlmostEqual(np.ptp(m.decision_function(x)), 0.)
        self.assertGreater(abs(m.slope_), 1.e-6)


if __name__ == "__main__":
    unittest.main()
