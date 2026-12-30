"""Cross-check the analytical design against the production candidate sampler."""
from unittest.mock import patch
from itertools import combinations

import numpy as np
import pytest
from scipy.stats import ncx2

from boostpaths import joint
from research.certify120 import run


@pytest.mark.parametrize("seed",run.source.SEEDS)
def test_dictionary_exactly_matches_first_training_step(seed):
    x,y,*_ = run.source.design(12,seed,0.)
    rows,ids,bank,axes,bits = run.first_design(x,seed,384)
    check = []
    def capture(z,actual_rows,actual_ids,*arrays):
        np.testing.assert_array_equal(x,z)
        np.testing.assert_array_equal(rows,actual_rows)
        np.testing.assert_array_equal(ids,actual_ids)
        for a,b in zip(bank,arrays,strict=True):
            np.testing.assert_array_equal(a,b)
        result = original(z,actual_rows,actual_ids,*arrays)
        np.testing.assert_array_equal(result,bits)
        check.append(1)
        return result
    model = run.source.estimator("joint",seed).set_params(n_estimators=1)
    original = joint._code
    with patch.object(joint,"_code",capture):
        model.fit(x,y)
    assert check==[1] and np.sum(ids<axes)==12


def test_false_projection_peak_four_cells():
    rng = np.random.default_rng(42)
    bits = rng.integers(0,2,size=(24,127)).astype("f")
    signal = rng.choice([-1.,1.],size=127).astype("f")
    tags = np.full(24,-1)
    tags[:2] = [15,240]
    good,count,peak = run.stats(bits,signal,tags,4)
    assert good==1
    values = []
    for i,j in combinations(range(len(bits)),2):
        groups = (bits[i]*2+bits[j]).astype(int)
        if i==0 and j==1 or min(np.bincount(groups,minlength=4))<4:
            continue
        projection = np.zeros(len(signal))
        for k in range(4):
            projection[groups==k] = signal[groups==k].astype(float).mean()
        values.append(projection@projection)
    assert count==len(values) and peak==pytest.approx(max(values),abs=1e-10)


def test_gaussian_reference_tail():
    for mass in (0.,.1,2.,10.):
        for cutoff in (0.,1.,3.,5.,8.):
            p = ncx2.sf(4*cutoff**2,4,4*mass)
            assert p<=run.upper_tail(cutoff,mass)+1e-13<=1.+1e-12
