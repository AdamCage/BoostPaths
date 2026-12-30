"""Conservative lower bounds for the two proposals in the balanced design of 115."""
import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from itertools import accumulate
import json
from math import comb, isqrt
from pathlib import Path

OUT = Path("results/125")
N, S = 4096, 2867
D, E = F(13,100), F(1,10)
SCALE = 1 << 100
GRID = 10**15


def ratio(n,s):
    """Worst probability ratio of a balanced subcolumn to iid signs."""
    if n%2 or not 1<=s<=n:
        raise ValueError("Expected an even full size and a nonempty subcolumn")
    return F((1<<s)*comb(n-s,(n-s)//2),comb(n,n//2))


def rise(x):
    """Round upwards on a rational grid. For nonnegative x only."""
    return F(-(-x.numerator*GRID//x.denominator),GRID)


def exp_minus(x):
    """1 over the positive degree-90 Taylor lower bound on exp(x)."""
    if x<0:
        raise ValueError("Expected a nonnegative argument")
    z = F(1)
    for i in range(90,0,-1):
        z = 1+x*z/i
    return rise(1/z)


@lru_cache(maxsize=32)
def imbalance(s,d):
    """Exact two-sided probability P(|mean|>d) for iid signs."""
    m = (1-d)*s/2
    stop = -(-m.numerator//m.denominator)
    w,total = 1,0
    for j in range(stop):
        total += w
        w = w*(s-j)//(j+1)
    return F(2*total,1<<s)


def masses(n,p):
    """Integer upper bounds on binomial atom probabilities times SCALE."""
    a,b = p.numerator,p.denominator-p.numerator
    if not a or b<=0:
        raise ValueError("Expected p in (0,1)")
    den = (a+b)**n
    value = b**n
    result = []
    for k in range(n+1):
        result.append(-(-(value*SCALE)//den))
        value = value*(n-k)*a//((k+1)*b)
    return result


def first_tail(k,l,p,t):
    """Upper bound on a one-sided score tail, conditional on the two cell counts."""
    if k<=0 or l<=0 or t<0:
        raise ValueError("Expected two nonempty groups and a nonnegative threshold")
    a,b = masses(k,p),list(accumulate(masses(l,p)))
    threshold = k*l + isqrt(t.numerator**2*(k+l)*k*l)//(2*t.denominator)
    total = 0
    for u,w in enumerate(a):
        top = (threshold-l*u)//k
        if top<0:
            break
        total += w*b[min(l,top)]
    return min(F(1),F(total,SCALE*SCALE))


@lru_cache(maxsize=3)
def witness(s,u,t):
    if not u:
        return F(1)
    # Symmetry of the first-stage match probabilities allows half the range.
    return max(first_tail(k,s-k,F(1,2)+u,t) for k in range(1,s//2+1)
               if abs(2*k-s)<=E*s)


def bound(width,u):
    if width<13 or not 0<=u<=F(2,5):
        raise ValueError("Use only in the guided-search regime")
    q = min(100,width)
    t = F(13,2) if u<=F(2,25) else F(12)
    z = F(12)
    c = ratio(N,S)
    # Condition on drawing all eight relevant columns among at most 100.
    inclusion = F(comb(q,8),comb(width,8))
    def nuisance(limit):
        return c*(imbalance(S,D)+2*exp_minus(limit**2*(1-D**2)/2))
    wrong1 = (comb(q,4)-70)*nuisance(t) + 69*c**8*2*exp_minus(t*t/2)
    wrong2 = (comb(q-4,4)-1)*nuisance(z)
    outside = 2*c*imbalance(S,E)
    true1 = c*witness(S,u,t)
    length = F(isqrt((S*(1-E**2)*10**12).__floor__()),10**6)
    gap = max(F(0),2*(F(2,5)-u)*length-z)
    true2 = exp_minus(gap**2/2)
    parts = dict(outside=outside,weak_miss=true1,strong_miss=true2,
                 false_first=wrong1,false_second=wrong2)
    costs = {k:min(F(1),rise(v)) for k,v in parts.items()}
    given = max(F(0),1-sum(costs.values()))
    result = given*inclusion
    lower = F((result*GRID).__floor__(),GRID)
    return dict(width=width,u=float(u),threshold=float(t),scanned=q,
                candidates=comb(q,4)+comb(q-4,4),coverage=float(inclusion),
                **{k:float(v) for k,v in costs.items()},
                given=f"{float(given):.15f}",lower=f"{float(lower):.15f}")


def signature():
    files = ("research/coverage125/run.py","research/coverage125/plan.md",
             "src/boostpaths/joint.py","research/joint115/run.py","results/115/means.csv")
    return {f:sha256(Path(f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        mode.add_argument("--"+flag,action="store_true")
    args = parser.parse_args()
    protocol = OUT/"protocol.json"
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        with protocol.open("xb") as file:
            file.write((json.dumps(signature(),sort_keys=True,indent=2)+"\n").encode())
        return
    if signature()!=json.loads(protocol.read_bytes()):
        raise ValueError("Changed inputs")
    rows = [bound(p,u) for p in (32,100,200,500) for u in (F(0),F(2,25),F(1,5))]
    stream = StringIO()
    out = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    data = stream.getvalue().encode()
    path = OUT/"bounds.csv"
    if args.build:
        with path.open("xb") as file:
            file.write(data)
    if path.read_bytes()!=data:
        raise ValueError("Different bound")
    print(stream.getvalue())


if __name__=="__main__":
    main()
