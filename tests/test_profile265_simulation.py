import unittest

import numpy as np
from scipy.special import expit
from research.profile265 import simulation as sim


class TestKnownDirection(unittest.TestCase):

    def test_population_geometry(self):
        for rho in sim.RHO:
            x, b, weaker, truth = sim.design("hidden", rho)
            r = (truth-.65*x[:, 0])/1.1
            q = np.stack((x[:, 0], b, r))
            np.testing.assert_allclose(q @ q.T/8, np.eye(3), atol=1.e-12)
            np.testing.assert_allclose(r*np.sqrt(1.-rho**2)+b*rho, x[:, 1], atol=1.e-12)
            np.testing.assert_allclose(b.reshape(4, 2).mean(axis=1), weaker[::2])

    def test_corner_risk(self):
        x, b, _, truth = sim.design("mixed", .6)
        p = expit(truth)
        f = np.stack((truth, .65*x[:, 0]+1.1*b, b, -truth))
        risk = -(np.log(expit(f)) @ p+np.log(expit(-f)) @ (1-p))/8
        self.assertEqual(int(risk.argmin()), 0)
        np.testing.assert_allclose(sim.risk(f, p), risk)

    def test_first_profile_step_by_joint_solve(self):
        x, b, weak, truth = sim.design("hidden", .9)
        rng = np.random.default_rng(265092)
        y = 1.*(rng.random(len(x)*64) < np.repeat(expit(truth), 64))
        winning, fitted = sim.path(x, b, weak, y, "profile")
        prior = np.log(y.mean()/(1.-y.mean()))
        h, g = y.mean()*(1.-y.mean()), y-y.mean()
        candidates = []
        for j in (0, 1):
            X = np.repeat(np.column_stack((x[:, j]*.5, b)), 64, axis=0)
            z = X.T @ g
            D = h*X.T @ X+np.diag([1., 4.])
            u = np.linalg.solve(D, z)
            candidates.append((z @ u, j, u))
        _, choice, (jump, slope) = max(candidates)
        self.assertEqual(winning, choice)
        for i, test in enumerate((b, weak)):
            expected = prior+.25*(.5*x[:, choice]*jump+test*slope)
            np.testing.assert_allclose(fitted[i, 0], expected, atol=1.e-11)

    def test_degenerate_response(self):
        x, b, weak, _ = sim.design("null", 0.)
        j, f = sim.path(x, b, weak, np.ones(512), "profile")
        self.assertEqual(j, -1)
        np.testing.assert_array_equal(f, np.zeros((2, 3, 8)))

    def test_repeat_and_pairing(self):
        sim.plan()
        a = list(sim.panel(2, 2, 5))
        self.assertEqual(a, list(sim.panel(2, 2, 5)))
        self.assertEqual(len(a), 6)
        for row in a:
            for k in ("residual", "after"):
                self.assertAlmostEqual(float(row["vs_"+k]), float(row["profile"])-float(row[k]))
                self.assertLessEqual(row["wins_"+k]+row["losses_"+k], 5)
            for k in sim.MODES:
                self.assertGreaterEqual(float(row["excess_"+k]), 0.)
                self.assertEqual(row["second_"+k], a[0]["second_"+k])


if __name__ == "__main__":
    unittest.main()
