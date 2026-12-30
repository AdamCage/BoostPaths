from math import comb,log
import numpy as np
import pytest
from scipy.stats import beta,hypergeom

from research.grow206 import run as source
from research.guard209 import run as guard


@pytest.mark.parametrize("case",guard.CASES)
def test_scores_and_gate_against_standalone_population_formula(case):
    n = 512
    row = guard.trial((case,n,3))
    cells,y,truth,amplitude = source.sample(case,n,guard.OFFSET+3)
    seen = []
    m = int(y.sum())
    for name in ("raw","single"):
        cuts = row[name]["cuts"]
        s = source.sign(cells,cuts)
        r,k = int((s>0).sum()),int(y[s>0].sum())
        assert (r,k)==(row[name]["right"],row[name]["both"])
        chance = min(1.,2*min(hypergeom.cdf(k,n,m,r),hypergeom.sf(k-1,n,m,r)))
        cost = chance * 4*comb(8,len(cuts))*7**len(cuts)
        mean = s.mean()
        slope = (y@s/n-y.mean()*mean)/(.25*(1.-mean**2)+.01)
        bias = 4*(y.mean()-.5)
        _,risk,constant = source.population(truth,amplitude,cuts,bias-slope*mean,slope,bias)
        seen.append((cost,risk))
        if name=="single":
            def score(v):
                return source._gain(y,y.sum(),v)
            assert score(s)==pytest.approx(max(score(source.sign(cells,((j,l),)))
                                                for j in range(8) for l in range(1,8)))
    result = guard.evaluate(row)
    assert result["raw"]["risk"]==pytest.approx(seen[0][1])
    for name,(cost,risk) in zip(("veto","single","choice"),(*seen,min(seen,key=lambda x:x[0])),strict=True):
        assert result[name]["accepted"]==int(cost<=.05)
        assert result[name]["risk"]==pytest.approx(risk if cost<=.05 else constant)


@pytest.mark.parametrize("k",[0,1,3,7,128])
def test_one_sided_exact_upper(k):
    assert guard.upper(k,128)==pytest.approx(1. if k==128 else beta.ppf(.95,k+1,128-k))


def test_guard_checks_reject_malformed_cells_and_counts():
    row = guard.trial(("random",512,0))
    with pytest.raises(ValueError):
        guard.evaluate(dict(row,single=dict(cuts=((0,1),),right=513,both=0)))
    with pytest.raises(ValueError):
        guard.evaluate(dict(row,single=dict(cuts=((1,8),),right=0,both=0)))
    with pytest.raises(ValueError):
        guard.evaluate(dict(row,raw=dict(cuts=((0,1),(0,2)),right=0,both=0)))


def test_weighted_threshold_far_from_numerical_ties_on_recorded_draws():
    import json
    candidates = []
    for line in (guard.OUT/"runs.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        for item in (row["raw"],row["single"]):
            z = guard.logp(row["n"],row["positive"],item["right"],item["both"])
            candidates.append(guard.weighted(z,8,len(item["cuts"])))
    assert min(abs(v-log(.05)) for v in candidates)>1.e-8
