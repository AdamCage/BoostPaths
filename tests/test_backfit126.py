"""Independent first-screen scores and coordinate search checks."""
from itertools import combinations
import json

import numpy as np
import pytest

from research.backfit126 import run


def test_joint_scores_against_cell_counts():
    rng = np.random.default_rng(126)
    bits = rng.integers(0,2,size=(20,384)).astype("f")
    bits[0] = 0
    bits[1] = bits[2]
    g = (rng.integers(0,2,384)-.5).astype("f")
    h = np.full(384,.25,dtype="f")
    singles,pairs = run.objective(bits,g,h,4,.75)
    def direct(codes,n):
        counts = np.bincount(codes,minlength=n)
        if counts.min()<4:
            return -np.inf
        sums = np.bincount(codes,weights=g,minlength=n)
        return (sums**2/(.25*counts+.75)).sum()
    for i,row in enumerate(bits):
        assert singles[i]==pytest.approx(direct(row.astype(int),2))
    for i,j in combinations(range(len(bits)),2):
        assert pairs[i,j]==pairs[j,i]
        assert pairs[i,j]==pytest.approx(direct((2*bits[i]+bits[j]).astype(int),4))
    assert np.all(np.isneginf(np.diag(pairs)))


def test_fixed_partner_and_strict_coordinate_ascent():
    pairs = np.full((7,7),-np.inf)
    for i,j,s in [(0,1,1),(2,1,2),(2,3,3),(4,3,4),(5,6,5)]:
        pairs[i,j] = pairs[j,i] = s
    singles = np.array([10.,8.,6.,4.,3.,1.,0.])
    results,ties = run.search(singles,pairs,np.ones(7,bool))
    assert ties==1
    assert results["greedy"]==((0,1),0,0)
    assert results["root"]==((2,1),1,1)
    assert results["coordinate"]==((4,3),3,4)
    assert results["joint"]==((6,5),0,0)
    pairs[3,2] = pairs[2,3] = 4.
    restricted,ties = run.search(singles,pairs,np.arange(7)<5)
    assert ties==2
    assert restricted["coordinate"]==((2,3),2,3)
    assert restricted["joint"][0]==(3,2)
    restricted,_ = run.search(singles,pairs,np.arange(7)>=2)
    assert restricted["greedy"][0]==(2,3)
    missing,_ = run.search(singles,pairs,np.array([True,False,False,False,False,True,True]))
    assert missing["greedy"][0] is None
    assert missing["joint"][0]==(6,5)


@pytest.mark.parametrize("width,u",[(12,0.),(100,.08)])
def test_capture_matches_archived_first_nomination(width,u):
    seed = 115011
    record = run.fit((width,seed,u))
    old = next(r for r in map(json.loads,(run.source.OUT/"runs.jsonl").read_bytes().splitlines())
               if (r["width"],r["seed"],r["u"],r["model"])==(width,seed,u,"joint"))
    for key in ("data_hash","offered","nominated"):
        assert record[key]==old[key]
    assert len(record["records"])==8
    for family in ("all","multi"):
        winners = {r["method"]:r for r in record["records"] if r["family"]==family}
        score = [winners[m]["score"] for m in run.METHODS]
        assert sorted(score)==score
        assert winners["joint"]["relative"]==1.
        assert winners["greedy"]["gain"]==0.
        if family=="multi":
            assert winners["joint"]["cover"]==record["nominated"]
    if width==12:
        assert record["proposals"]==[]
    else:
        cols = run.source.design(width,seed,u)[-1]
        assert list(map(set,record["proposals"]))==[set(cols[:4]),set(cols[4:])]
        assert record["guided_exact"]
