"""Post hoc support audit. Never used to choose a model or to change predictions."""
import csv
from io import StringIO
import json
from math import comb, prod
from numbers import Integral
from pathlib import Path
import sys


OUT = Path(__file__).resolve().parents[2]/"results/235"
CATEGORIES = ("empty", "small", "fixed", "coarse", "weak", "admitted", "used")


def _mass_sum(sizes, offsets, lo, hi):
    weight = prod(comb(n,a+lo) for n,a in zip(sizes,offsets,strict=True))
    total = weight
    for t in range(lo,hi):
        num = prod(n-a-t for n,a in zip(sizes,offsets,strict=True))
        den = prod(a+t+1 for a in offsets)
        weight = weight*num//den
        total += weight
    return total,weight


def capacity(counts):
    """Reciprocal of the minimum attainable max(p_F, p_C) over all labels."""
    n = tuple(counts)
    if len(n) not in (4,8,16) or any(isinstance(v,bool) or not isinstance(v,Integral) or v<0 for v in n):
        raise ValueError("Require counts in four, eight or sixteen cells")
    n = tuple(map(int,n))
    if sum(n)>8192:
        raise ValueError("Exceeds the confirmation size")
    return _mass_sum(n,(0,)*len(n),0,min(n))[0]


def min_rows(k, denominator=200):
    """Fewest rows for which some k-bit table can pass both tails at 1/denominator."""
    if (isinstance(k,bool) or not isinstance(k,Integral) or k not in (2,3,4)
            or isinstance(denominator,bool) or not isinstance(denominator,Integral) or denominator<1):
        raise ValueError("Invalid degree or denominator")
    cells = 1<<int(k)
    def enough(n):
        q,r = divmod(n,cells)
        return capacity([q+1]*r+[q]*(cells-r))>=denominator
    lo,hi = -1,1
    while not enough(hi):
        if hi==8192:
            raise ValueError("No feasible table within the budget")
        lo,hi = hi,2*hi
    while hi-lo>1:
        m = (lo+hi)//2
        if enough(m):
            hi = m
        else:
            lo = m
    return hi


def margins(counts,successes,direction):
    """Can the oriented endpoint pass both tests with these sufficient statistics?"""
    # Transform all cells so the favorable movement increments every count.
    odd = [bool(i.bit_count() & 1)==(direction>0) for i in range(len(counts))]
    a = [z if b else n-z for b,n,z in zip(odd,counts,successes,strict=True)]
    lo,hi = -min(a),min(n-v for n,v in zip(counts,a,strict=True))
    total,end = _mass_sum(counts,a,lo,hi)
    # Hypergeometric upper tail at the same endpoint, with fixed class total.
    m,r = sum(successes),sum(n for n,b in zip(counts,odd,strict=True) if b)
    start = sum(v+hi for b,v in zip(odd,a,strict=True) if b)
    n = sum(counts)
    fisher = sum(comb(r,v)*comb(n-r,m-v) for v in range(start,min(r,m)+1))
    return (hi-lo+1, 200*end<=total and 200*fisher<=comb(n,m))


def classify(trace):
    screen,decision = trace["screen"],trace["conditional"]
    if not screen["fields"]:
        return "missing"
    if not screen["passed"]:
        return "association"
    n,z = decision["counts"],decision["successes"]
    size,possible = margins(n,z,screen["direction"])
    if size!=decision["size"] or (decision["passed"] and not possible):
        raise ValueError("Inconsistent admissibility")
    if min(n)==0:
        return "empty"
    if capacity(n)<200:
        return "small"
    if size==1:
        return "fixed"
    if not possible:
        return "coarse"
    if not decision["passed"]:
        return "weak"
    return "used" if trace["selected"] else "admitted"


def render():
    buf = StringIO()
    out = csv.writer(buf,lineterminator="\n")
    out.writerow(["task","seed","phase","order","minimum","tables","category","wins"])
    for line in (OUT/"runs.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        for phase in ("inner","full"):
            t = r["traces"]["conditional"][phase]
            decision = t["conditional"]
            out.writerow([r["task"],r["seed"],phase,len(t["screen"]["fields"]),
                          min(decision["counts"],default=0),decision["size"],classify(t),t["selected"]])
    return buf.getvalue().encode()


def verify(build=False):
    path = OUT/"support.csv"
    body = render()
    if build:
        with path.open("xb") as file:
            file.write(body)
    if path.read_bytes()!=body:
        raise ValueError("Support diagnostics changed")
    print("235 support audit", [min_rows(k) for k in (2,3,4)])


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--build"]):
        raise ValueError("Unexpected arguments")
    verify(bool(sys.argv[1:]))
