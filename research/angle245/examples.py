"""Reproduce the two conditional examples with Python -BS. No training data."""
from fractions import Fraction as Q
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from math import comb, log
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.angle245.decisions import OUT, require
from research.horizon244.tables import encode

spec = spec_from_file_location("conditional",ROOT/"src/boostpaths/angle_paths/conditional.py")
root = module_from_spec(spec)
spec.loader.exec_module(root)

A = (0,)*7+(1,)*7
B = (3,3,2,1,2,0,1, 1,0,2,0,2,0,2)
C = (3,3,2,1,0,2,2, 1,1,2,3,2,0,2)
Y = (0,1,1,1,1,1,1, 0,1,0,1,0,1,0)


def labels():
    for i in combinations(range(7),6):
        for j in combinations(range(7,14),3):
            yield tuple(int(a in i+j) for a in range(14))


def exact(columns):
    sample = root.root_test(A,columns,Y,min_leaf=2)
    eligible = []
    for y in labels():
        try:
            r = root.root_test(A,columns,y,min_leaf=2)
        except ValueError as exc:
            if "lost to" not in str(exc):
                raise
            continue
        eligible.append(r)
    count = len(eligible)
    require(sample.min_survive<=count<=sample.max_survive,"Selection bounds")
    for test in eligible:
        actual = Q(sum(x.level>=test.level for x in eligible),count)
        require(test.lower<=actual<=test.upper,"Conditional bounds")
        if len(columns)==1:
            require(test.lower==actual==test.upper,"Exact conditional tail")
    hits = sum(x.level>=sample.level for x in eligible)
    return dict(columns=len(columns),statistic=float(sample.level),total=sample.assignments,
                live_min=sample.min_survive,live_max=sample.max_survive,
                selected=count,hits=hits,p=Q(hits,count),lower=sample.lower,upper=sample.upper,
                rejects=sum(r.upper<=Q(1,20) for r in eligible))


def markers():
    rows = []
    for n in (16,32,64,128,256,512,1024,2048):
        k = round(Q(3*n,10))
        tau = 2*log(5*n)
        for mode in ("flat","angle","residual"):
            level,p = root.paired_markers(n,k,n-k,True,l2=3,min_leaf=min(n-1,16),mode=mode)
            require(p==1-Q(comb(n-k,k),comb(n,k)),"Contingency count")
            rows.append(dict(n=n,k0=k,k1=n-k,mode=mode,score=float(level),threshold=tau,
                             enter=int(float(level)>tau),complement=float(1-p)))
    return rows


def verify(build=False):
    example = [exact([B]),exact([B,C])]
    require(example[0]["p"]==Q(7,199) and example[1]["upper"]==Q(3,62),"Examples")
    for name,rows in (("conditional",example),("markers",markers())):
        path = OUT/(name+".csv")
        blob = encode(rows)
        if build:
            with path.open("xb") as f:
                f.write(blob)
        require(path.read_bytes()==blob,"Conditional example changed")
    return example


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--build"]),"Arguments")
    print(verify(sys.argv[1:]==["--build"]))
