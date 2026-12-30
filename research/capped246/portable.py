"""Lossless export for the million-row training split. No rows from the source."""
from hashlib import sha256
from itertools import product
from math import comb,isfinite
import gzip
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.capped246 import ledger as l
from research.capped246.ledger import require

FILE = l.OUT/"relay.json.gz"
X = [4230,113000,1968,1,1,5]
REF = [1705,36500,1498,0,3,7]


def load():
    return json.loads(gzip.decompress(FILE.read_bytes()))


def portable(d,x):
    """Return original logit, reweighted logit and three parts, excluding prior."""
    require(len(x)==len(d["cuts"]) and all(isfinite(v) for v in x),"Input fields")
    raw = d["prior"]
    parts = [0.,0.,0.]
    for tree in d["forest"]:
        i = 0
        parts[0] += tree[0][0]
        seen = False
        while len(tree[i])>1:
            val,a,u,b,v,mask = tree[i]
            k = 2*int(x[a]>d["cuts"][a][u])+int(x[b]>d["cuts"][b][v])
            i = 2*i+1+((mask>>k)&1)
            parts[2 if seen else int(mask!=12)] += tree[i][0]-val
            seen = seen or mask!=12
        raw += tree[i][0]
    a,c,h,j = d["theta"]
    return raw,d["prior"]+a+(1+c)*sum(parts)+h*parts[1]+j*parts[2],parts


def explain(d,x,ref):
    """Two single-reference games by direct enumeration of all coalitions."""
    p = len(d["cuts"])
    require(len(x)==len(ref)==p==6,"MOT requires six fields")
    values = [portable(d,[x[i] if m>>i&1 else ref[i] for i in range(p)])[:2]
              for m in range(1<<p)]
    phi = [[0.]*p for _ in range(2)]
    for m in range(1<<p):
        for i in range(p):
            if not (m>>i&1):
                for j in (0,1):
                    phi[j][i] += (values[m|1<<i][j]-values[m][j])/(p*comb(p-1,m.bit_count()))
    return [(values[0][i],phi[i]) for i in (0,1)]


def structure_hash(d):
    """Reconstruct every stored bit, cut, jump sum and unused heap position."""
    h = sha256()
    def add(shape,kind,values):
        h.update(str((shape,"<"+kind)).encode())
        h.update(struct.pack("<"+str(len(values))+("d" if kind=="f8" else "i"),*values))
    n = len(d["forest"])
    limit = (len(d["forest"][0])-1)//2
    require(limit>0 and (limit&(limit+1))==0,"Invalid heap capacity")
    rules,values = [],[]
    for tree in d["forest"]:
        require(len(tree)==2*limit+1,"Tree width")
        for i,node in enumerate(tree):
            require(len(node) in (0,1,6) and bool(node)==(i==0 or len(tree[(i-1)//2])==6),
                    "Missing or unreachable node")
            if len(node)==6:
                _,a,u,b,v,g = node
                require(i<limit and g in (1,2,4,6,8,12) and 0<=a<6 and 0<=b<6 and
                        0<=u<len(d["cuts"][a]) and 0<=v<len(d["cuts"][b]),"Predicate")
            if i<limit:
                rules.extend(node[1:] if len(node)==6 else [-1]*5)
            values.append(node[0] if node else 0.)
    add((n,limit,5),"i4",rules)
    add((n,2*limit+1),"f8",values)
    for c in d["cuts"]:
        require(c==sorted(set(c)),"Unordered cuts")
        add((len(c),),"f8",c)
    return h.hexdigest()


def key():
    s = json.loads(l.LOCK.read_bytes())["book"]["mot"]["policies"]["relay"]
    return ("mot","flat",s["line"][s["choices"]["matched"]-1]["winner"])


def verify():
    d = load()
    k = key()
    t = l.read(l.TRIALS)[k]
    r = l.read(l.FITS)[k]
    require(d["theta"]==t["cal"]["relay"]["theta"] and abs(d["prior"]-t["prior"])<1.e-14
            and d["x"]==X and d["ref"]==REF and d["slot"]==k[2]+1 and
            len(d["forest"])==t["kept"] and structure_hash(d)==r["tree"]["digest"],"MOT export")
    raw,cal,_ = portable(d,X)
    for logit,(base,values) in zip((raw,cal),explain(d,X,REF)):
        require(abs(logit-base-sum(values))<1.e-10,"Export completeness")
    return len(d["forest"])


def rebuild():
    import numpy as np
    from research.capped246 import search, data, audit
    from boostpaths.capped_paths.model import compile_path
    search.init()
    k = key()
    old = l.read(l.TRIALS)[k]
    r,path,_ = search.fit(k,old["params"],data.part("mot",0),data.part("mot",1))
    search.same(r,old)
    theta = r["cal"]["relay"]["theta"]
    corrected = compile_path(path,theta)
    test,yt = data.part("mot",2)
    require(audit.metrics(yt,corrected.decision_function(test))==
            l.read(l.FITS)[k]["scores"]["relay"],"Test prediction digest")
    forest = []
    for rules,values in zip(path.rules_.tolist(),path.values_.tolist()):
        tree = []
        for i,val in enumerate(values):
            used = i==0 or len(tree[(i-1)//2])==6
            tree.append(([val]+(rules[i] if i<len(rules) and rules[i][0]>=0 else [])) if used else [])
        forest.append(tree)
    d = dict(prior=path.intercept_,theta=theta,cuts=[t.tolist() for t in path.thresholds_],
             x=X,ref=REF,forest=forest,slot=k[2]+1)
    probes = np.array(list(product(*zip(X,REF))),dtype=float)
    values = [portable(d,x)[:2] for x in probes]
    for j,(model,pair) in enumerate(zip((path,corrected),explain(d,X,REF))):
        np.testing.assert_allclose(np.asarray(values)[:,j],model.decision_function(probes),
                                   rtol=0.,atol=1.e-10)
        base,phi = model.explain([X],reference=REF)
        np.testing.assert_allclose([base,*phi[0]],[pair[0],*pair[1]],rtol=0.,atol=1.e-10)
    return d


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--build"],["--refit"]),"Arguments")
    if len(sys.argv)>1:
        if sys.argv[1]=="--build":
            payload = gzip.compress(l.encode(rebuild()),mtime=0)
            with FILE.open("xb") as f:
                # The export must reproduce validation and test hashes.
                f.write(payload)
        else:
            require(load()==rebuild(),"Reproduction")
    print("MOT verified",verify(),"trees")
