"""An end-to-end rational audit for the portable Select ensemble.

Only the Python standard library is needed. Every serialized binary64
intercept and leaf value is a dyadic number. Sum the trees without rounding
and account for the Shapley coefficients with a common factorial denominator.
"""
import argparse
from fractions import Fraction
from gzip import decompress
from hashlib import sha256
import json
from math import factorial
from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.horizon244.portable import MODEL

# Import the arithmetic modules without the estimator's NumPy dependencies.
_pkg = ModuleType("_boostpaths244_arithmetic")
_pkg.__path__ = [str(ROOT/"src/boostpaths/horizon_paths")]
sys.modules.setdefault(_pkg.__name__,_pkg)
from _boostpaths244_arithmetic.ranking import Ranking, signed_radius, verify_ranking

OUT = MODEL.with_name("witness.json")
SAMPLE = 4
REFERENCES = (1,3,0,2)


def load():
    return json.loads(decompress(MODEL.read_bytes()))


def _leaf(tree,x):
    i = 0
    while isinstance(tree[i],list):
        j,a,l,b,mask = tree[i]
        side = 2*(x[j]>a)+(x[l]>b)
        i = 2*i+1+((mask>>side)&1)
    return Fraction(tree[i])


def explain(doc,x,reference):
    """Return exact fractions for the example score, reference score and fields."""
    d = len(doc["names"])
    if len(x)!=d or len(reference)!=d:
        raise ValueError("Wrong number of fields")
    if any(u not in levels or v not in levels
           for u,v,levels in zip(x,reference,doc["levels"],strict=True)):
        raise ValueError("Unknown field value")
    fact = [factorial(i) for i in range(d+1)]
    # Coefficients times d! are integers. Partition each tree's substitution
    # game into indicators with disjoint partial assignments. No averaging of
    # floating-point operations is used at any stage.
    value = base = Fraction(doc["intercept"])
    den = 1
    acc = [0]*d
    for tree in doc["trees"]:
        value += _leaf(tree,x)
        base += _leaf(tree,reference)
        todo = [(0,0,0)]
        while todo:
            i,yes,no = todo.pop()
            node = tree[i]
            if isinstance(node,list):
                j,a,l,b,mask = node
                if not (yes|no)&(1<<j) and (x[j]>a)!=(reference[j]>a):
                    todo.append((i,yes|1<<j,no))
                    todo.append((i,yes,no|1<<j))
                    continue
                u = (x if yes&(1<<j) else reference)[j]>a
                bits = (mask>>(2*u))&3
                if bits in (1,2) and not (yes|no)&(1<<l) and (x[l]>b)!=(reference[l]>b):
                    todo.append((i,yes|1<<l,no))
                    todo.append((i,yes,no|1<<l))
                    continue
                v = (x if yes&(1<<l) else reference)[l]>b
                todo.append((2*i+1+((bits>>v)&1),yes,no))
                continue
            if not (yes|no) or not node:
                continue
            num,q = node.as_integer_ratio()
            if q>den:
                acc = [v*(q//den) for v in acc]
                den = q
            r,s = yes.bit_count(),no.bit_count()
            unit = num*(den//q)*(fact[d]//fact[r+s])
            for bits,delta in ((yes,unit*fact[max(r-1,0)]*fact[s]),
                               (no,-unit*fact[r]*fact[max(s-1,0)])):
                while bits:
                    bit = bits & -bits
                    acc[bit.bit_length()-1] += delta
                    bits ^= bit
    phi = tuple(Fraction(v,den*fact[d]) for v in acc)
    if base+sum(phi)!=value:
        raise ArithmeticError("Efficiency failure")
    return value,base,phi


def matrix(doc,x,refs):
    rows = [explain(doc,x,z) for z in refs]
    if not rows or len(set(r[0] for r in rows))!=1:
        raise ValueError("Expected references for the same object")
    return rows[0][0],tuple(v[1] for v in rows),tuple(v[2] for v in rows)


def example():
    model = load()
    cases = [v["x"] for v in model["examples"]]
    return matrix(model,cases[SAMPLE],[cases[i] for i in REFERENCES])


def record(proof):
    return dict(model_sha256=sha256(MODEL.read_bytes()).hexdigest(),
                sample=SAMPLE,references=list(REFERENCES),m=2,k=3,slack=0,
                radius=str(proof.radius),weights=list(map(str,proof.weights)),
                critical=list(proof.critical),bounds=[[i,j,s,str(lam)] for i,j,s,lam in proof.bounds])


def verify(build=False):
    _,base,phi = example()
    if build:
        proof = signed_radius(phi,base,2)
        doc = record(proof)
        with OUT.open("x",encoding="ascii",newline="\n") as f:
            f.write(json.dumps(doc,sort_keys=True,indent=2)+"\n")
    doc = json.loads(OUT.read_bytes())
    proof = Ranking(Fraction(doc["radius"]),tuple(map(Fraction,doc["weights"])),
                    tuple(doc["critical"]),tuple((i,j,s,Fraction(lam)) for i,j,s,lam in doc["bounds"]))
    if record(proof)!=doc or not 0<proof.radius<1:
        raise ValueError("Unexpected example or certificate")
    verify_ranking(proof,phi,base,2)
    return proof.radius


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",action="store_true")
    print("Verified exact radius",verify(cli.parse_args().build))
