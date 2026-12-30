"""Independent rational checks of primal and dual certificates, without SciPy."""
from fractions import Fraction as F
import csv
from io import StringIO
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from random import Random
import sys


ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT/"results/244/scale.csv"
spec = spec_from_file_location("reference_dual",ROOT/"src/boostpaths/horizon_paths/dual.py")
dual = module_from_spec(spec)
sys.modules[spec.name] = dual
spec.loader.exec_module(dual)


def verify_witness(h,b,m,answer):
    # A feasible primal point gives an upper bound. Without calibration,
    # even optimal greedy transfers at this multiplier must cost that much.
    offset = F(sum(b[:m]),m)
    values = [v+answer.multiplier*(x-offset) for v,x in zip(h,b,strict=True)]
    residual = sum(h[:m])
    cost = F(0)
    for u,v in zip(sorted(values[:m],reverse=True),sorted(values[m:])):
        if residual<=0 or u<=v:
            break
        delta = min(F(1),residual/(u-v))
        residual -= (u-v)*delta
        cost += delta
    q = answer.weights
    if residual>0:
        if q is not None or answer.radius is not None:
            raise ValueError("Infeasible primal")
    elif (q is None or sum(q)!=1 or min(q)<0 or max(q)>F(1,m) or
          sum(q[m:])!=answer.radius or answer.radius!=cost/m or
          sum(w*v for w,v in zip(q,b,strict=True))!=offset or
          sum(w*v for w,v in zip(q,h,strict=True))>0):
        raise ValueError("Invalid primal or nonzero duality gap")


def generate(n,seed):
    # Artificial correlated margins. Center the baseline on the original
    # donors, giving them strictly positive mean margin by construction.
    rng = Random(n*100003+seed)
    m = n//2
    b = [rng.randrange(-100000,100001) for _ in range(n)]
    center = sum(b[:m])
    h = [4*(m*v-center)+m*(rng.randrange(-15000,15001)+(25000 if i<m else -25000))
         for i,v in enumerate(b)]
    return h,b,m


def render():
    stream = StringIO()
    write = csv.writer(stream,lineterminator="\n").writerow
    write(["n","seed","pivots","radius","multiplier","fractional"])
    for n in (8,32,128,512,2048):
        for seed in range(244001,244005):
            h,b,m = generate(n,seed)
            ans = dual.margin_radius(h,b,m,seed=seed)
            verify_witness(h,b,m,ans)
            q = ans.weights
            write([n,seed,ans.probes,str(ans.radius) if q else "inf",str(ans.multiplier),
                   sum(0<v<F(1,m) for v in q) if q else ""])
    return stream.getvalue().encode()


def verify(build=False):
    for m in (1,2):
        for seed,x in enumerate(product((-1,0,1),repeat=6)):
            h,b = x[:3],x[3:]
            verify_witness(h,b,m,dual.margin_radius(h,b,m,seed=seed))
    raw = render()
    if build:
        with FILE.open("xb") as f:
            f.write(raw)
    if FILE.read_bytes()!=raw:
        raise ValueError("Different exact certificates")
    return 1458,len(raw.splitlines())-1


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--build"]):
        raise SystemExit("Pass --build to create the table")
    print("Certificates checked",verify(sys.argv[1:]==["--build"]))
