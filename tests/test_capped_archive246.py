"""Independent checks for the timing envelopes and the released scoring records."""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations_with_replacement
from math import inf
from unittest.mock import patch

import pytest
from scipy.stats import binomtest

from research.capped246 import ledger as l, records, tables as t, portable


def test_signed_counts_and_step_down():
    for n in range(1,12):
        for pos in range(n+1):
            assert t.sign_test(pos,n-pos)==binomtest(pos,n,p=.5).pvalue
    assert t.sign_test(0,0)==1.
    assert t.holm(dict(x=.9,y=.011,z=.01))==dict(y=.03,z=.03,x=.9)
    assert t.holm(dict(x=.99,y=.99,z=.99))==dict(y=1.,z=1.,x=1.)


def test_timing_bounds_with_atomic_and_rounded_events():
    for times in combinations_with_replacement([0,5,9,10,11,12],4):
        path = [dict(both=v,used=i+1) for i,v in enumerate(times)]
        for budget in (9,10,11):
            ends = sorted({Fraction(9,10),Fraction(11,10)}|{
                Fraction(budget,tick) for tick in times
                if tick and 9*tick<=10*budget<=11*tick})
            probes = ends+[(a+b)/2 for a,b in zip(ends,ends[1:])]
            attained = {sum(tick*r<=budget for tick in times) for r in probes}
            assert attained-{0}=={event["used"] for event in t.possible(path,budget)}


def test_integral_with_isolated_endpoint():
    a,b = [[dict(both=v,loss=s) for v,s in pairs] for pairs in (
        [(0,2),(4,7),(4,1),(8,5)],[(1,1),(3,3),(8,1)])]
    get = lambda j,r:r["loss"]
    got = t.curve_bounds(a,b,1,8,get)
    assert got==dict(average=(2-1-8)/7,winning_share=5/7,minimum=-2,maximum=4,points=4)
    assert t.curve_bounds(a,b,8,8,get)==dict(average=4,winning_share=0,minimum=4,maximum=4,points=1)


def test_register_coverage_and_immutable_clock(tmp_path):
    doc,rows,work,meta = records.lock()
    assert len(rows)==660 and len(work)==len(doc["jobs"])
    assert sum(map(len,work.values()))==66
    doc["jobs"].pop()
    fake = tmp_path/"changed.json"
    fake.write_bytes(l.encode(doc))
    with patch.object(l,"LOCK",fake), pytest.raises(ValueError,match="scoring register"):
        records.verify_lock()
    if not l.FITS.is_file():
        pytest.skip("External measurements have not been released")
    actual = l.FITS.read_bytes()
    fake.write_bytes(actual[:actual.rfind(b"\n",0,-1)+1])
    with patch.object(l,"FITS",fake),pytest.raises(ValueError,match="Missing incumbent"):
        records.verify()


@pytest.mark.parametrize("route,value",[
    (("valid",),"0"*64),(("scores","before","loss"),inf),
    (("tree","first"),-1),(("display","relay","fixed","stable"),[32,12,8,10,2,1,0]),
    (("display","relay","signed"),97),(("joint","free",0,"solved"),-1),
    (("depth","local","theta"),[1,2]),(("identity",),1.e-6)])
def test_bad_entry_rejected(route,value):
    book,rows,fits,meta = t.inputs()
    k = t.index("mot","relay",book)
    sample = deepcopy(fits[k])
    node = sample
    for q in route[:-1]:
        node = node[q]
    node[route[-1]] = value
    with pytest.raises(ValueError):
        records.validate(k,sample,rows[k],records.queue(book)[k],meta)


def test_portable_and_tables():
    assert t.verify()==11
    d = portable.load()
    assert len(d["forest"])==portable.verify()
    before = portable.structure_hash(d)
    d["forest"][0][0][0] += 1.e-10
    assert before!=portable.structure_hash(d)
    d["forest"][0].pop()
    with pytest.raises(ValueError):
        portable.structure_hash(d)
