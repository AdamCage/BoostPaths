"""Audit one-step gains, eight-cell projections and input lineage with Python -BS."""
from itertools import product
from math import fsum, isfinite
import json
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.confirm143.check_scale import _protocol
from research.joint115.verify import archive, close, require, RESULTS
from research.reuse223.check import _inputs, _rule


SIGNS = list(product((-1,1),repeat=3))
NAMES = ("none","next","pair","switch","contrast","compete")
CASES = ("silent","visible","axis")
MANIFEST = RESULTS/"226/manifest.json"


def audit_values(p,size):
    grad,h,n = (p[k] for k in ("g","h","count"))
    require(len(grad)==len(h)==len(n)==8 and sum(n)==size and
            all(type(k) is int and k>=0 and abs(x)<=k and 1e-6*k-1.e-10<=y<=.25*k
                for k,x,y in zip(n,grad,h,strict=True)),"226 gradient support")
    require(set(p["values"])==set(NAMES[2:-1]),"226 tables")

    def verify(name,v):
        scale = .24*min(1.,4./max([4.]+[abs(x) for x in v]))
        for x,y in zip(p["values"][name],v,strict=True):
            close(x,y*scale)

    for name in ("pair","switch"):
        groups = [(a,b) if name=="pair" else (u,a if u>0 else b) for a,b,u in SIGNS]
        v = []
        for key in groups:
            match = [j for j,k in enumerate(groups) if k==key]
            v.append(fsum(grad[j] for j in match)/(4.+fsum(h[j] for j in match)))
        verify(name,v)

    # In a two-value cell the centered sign is twice the opposite mass fraction.
    w = []
    for j,(a,b,u) in enumerate(SIGNS):
        denom = h[j]+h[j^1]
        w.append(2*a*u*h[j^1]/denom if a!=b and denom else 0.)
    beta = fsum(x*y for x,y in zip(grad,w))/(4.+fsum(x*y*y for x,y in zip(h,w)))
    verify("contrast",[beta*a for a in w])
    contrast = p["values"]["contrast"]
    for j in range(0,8,2):
        close(contrast[j]*h[j]+contrast[j+1]*h[j+1],0.)
    require(all(contrast[j]==0. for j in (0,1,6,7)),"226 agreement")


def valid_hash(value):
    return len(value)==64 and all(x in "0123456789abcdef" for x in value)


def check226():
    cfg = _protocol(226)
    order,_,base = _inputs()
    seeds = list(range(226011,226043))
    require(cfg["models"]==list(NAMES) and cfg["slot"]==1 and cfg["cases"]==list(CASES)
            and cfg["seeds"]==seeds and cfg["order"]==order and cfg["times"]==["quarter","last"],
            "226 design")
    old = archive(223,216)
    expected = [(False,r["task"],r["seed"]) for r in old]+[(True,t,s) for s in seeds for t in CASES]
    rows = archive(226,len(expected))
    projections = 0
    for i,(job,r) in enumerate(zip(expected,rows,strict=True)):
        synth,t,s = job
        require(job==(r["synth"],r["task"],r["seed"]) and valid_hash(r["test"])
                and 0<r["chosen_loss"]<float("inf") and type(r["passed"]) is bool,job)
        n = r["n"]
        rule = r["proposal"]
        if synth:
            features = 24
            require(1<=n<=128 and r["size"]==5120 and r["test_size"]==4096 and
                    r["training_hash"]=="" and rule is not None,job)
        else:
            prev,info = base[t,s],old[i]["info"]
            features = prev["features"]
            require(n==prev["rounds"][1] and r["chosen_loss"]==prev["path_losses"][1]
                    and r["size"]==prev["retained"] and r["test_size"]==prev["n_test"]
                    and r["training_hash"]==prev["training_hash"] and r["passed"]==info["passed"]
                    and rule==info["proposal"] and ("refit" not in info or r["refit"]==info["refit"]),
                    ("226 lineage",job))
        if rule is not None:
            require(_rule(rule,features,job)==_rule(r["refit"],features,job),job)
        require(set(r["points"])==set(cfg["times"]),job)
        for stage,k in (("quarter",n//4),("last",n-1)):
            p = r["points"][stage]
            require(p["iteration"]==k and all(set(p[key])==set(NAMES) for key in ("pred","train","loss")),job)
            require(all(valid_hash(q) for q in p["pred"].values()) and
                    all(isfinite(x) and x>=0 for key in ("train","loss") for x in p[key].values()),job)
            winner = min(NAMES[1:-1],key=p["train"].get)
            require(p["winner"]==winner and all(p[key][winner]==p[key]["compete"]
                    for key in ("pred","train","loss")),(job,"winner"))
            if rule is None:
                require("values" not in p and all(len({p[key][a] for a in NAMES[1:]})==1
                        for key in ("pred","train","loss")),(job,"fallback"))
            else:
                audit_values(p,r["size"])
                projections += 1
        if n==1:
            require(r["points"]["quarter"]==r["points"]["last"],"226 duplicate prefix")
    print("226 verified 216 reference paths, 96 synthetic fits and",projections,"sets of Newton updates.")
    return rows


def hashes():
    files = [RESULTS/"225/manifest.json",ROOT/"research/226.md",ROOT/"tests/test_switch226.py",
             ROOT/"src/boostpaths/step_switch/candidates.py"]
    files.extend(p for p in (ROOT/"research/step226").iterdir() if p.suffix in (".md",".py"))
    files.extend(p for p in MANIFEST.parent.iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in files:
        blob = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl"):
            blob = blob.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(blob).hexdigest()
    return out


def verify(seal):
    from research.step226.tables import audit
    sums = hashes()
    audit(check226())
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"226 manifest")
    print(len(sums),"file hashes verified.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"226 arguments")
    verify(sys.argv[1:]==["--seal"])
