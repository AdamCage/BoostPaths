"""Reproduce the units, threshold and large-K checks in local_audit.md."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "local_phase"
sys.path.insert(0, str(HERE.parents[1] / "src"))
from boostpaths.phase_model import fit_path


def check_tables():
    df = pd.read_csv(OLD / "main_objects.csv.gz")
    tm = pd.read_csv(OLD / "main_timing.csv.gz")
    examples = pd.read_csv(OLD / "example.csv")
    rows = df.query("world == 'contrast' and k == 1").sort_values("row").iloc[:8]
    factor = tm.query("world == 'contrast' and k == 1 and r == 0").iloc[0].weight
    expected = examples.estimated_gain_33_37.to_numpy()
    np.testing.assert_allclose(rows.estimate_next.to_numpy()*factor, expected, atol=1e-10, rtol=0.)
    print("first estimate, factor and normalized estimate", rows.estimate_next.iloc[0],
          factor, expected[0])

    def selected(file):
        data = pd.read_csv(OLD / file)
        return data.query("a == 'hard' and b == 'cv' and measure == 'risk'").sort_values(
            ["k", "world"]).reset_index(drop=True)

    effects, gates = map(selected, ("main_effects.csv", "gates.csv"))
    assert len(effects) == len(gates) == 16
    np.testing.assert_allclose(effects.delta, gates.delta)
    assert effects.threshold.eq(.01).all() and gates.limit.eq(0.).all()
    passed = pd.read_csv(OLD / "decisions.csv").query("passed == True")
    print("within tolerance, superior, composite after adjustment",
          effects.passed.sum(), gates.passed.sum(), len(passed))
    print(passed.to_string(index=False))


def check_growth():
    k = 64
    y = np.r_[np.zeros(36, int), np.ones(30, int), np.arange(2, k)]
    x = np.r_[np.zeros(66), np.ones(k - 2)][:, None]
    assert len(y) == 128 and len(np.unique(y)) == k
    z = fit_path(x, y, x[:0], k, "plain", 237)
    loss = (logsumexp(z, axis=2) - z[:, np.arange(len(y)), y]).mean(axis=1)
    dif = np.diff(loss)
    j = int(np.argmax(dif))
    assert dif[j] > .04
    print("number of rises, step before max rise, losses before and after",
          (dif > 1e-10).sum(), j, loss[j], loss[j + 1])


if __name__ == "__main__":
    check_tables()
    check_growth()
