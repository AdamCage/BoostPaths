"""Portable inference example for SGEMM. The first fixed seed, primary mode."""
import argparse
from gzip import compress, decompress
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/243"
FILE = OUT / "sgemm.json.gz"
SEED = 243011

# Constructed parameter choices. No measurements or source row identifiers.
PROBES = [
    [64,64,16,8,8,8,8,2,1,1,0,0,1,1],
    [128,128,32,8,8,8,8,8,4,4,1,1,0,0],
    [16,16,16,8,8,8,8,2,1,1,1,1,0,0],
    [32,64,32,8,8,8,8,8,2,4,1,0,1,1],
    [128,32,16,8,8,8,8,2,4,2,0,1,0,0],
]


def portable(doc, x):
    if len(x)!=len(doc["names"]):
        raise ValueError("Wrong number of fields")
    total = doc["intercept"]
    for tree in doc["trees"]:
        i = 0
        while isinstance(tree[i],list):
            a,u,b,v,mask = tree[i]
            address = 2*int(x[a]>u)+int(x[b]>v)
            i = 2*i+1+((mask>>address)&1)
        total += tree[i]
    return total


def refit(record):
    import numpy as np
    from research.canopy243 import run as r
    pack,_ = r.data.load("sgemm",SEED)
    x,y,test,_,_,_,_ = pack
    d = record["details"]
    params = d["trials"][d["indices"][0]]["params"]
    m = r.CanopyBoost(**dict(params,n_estimators=d["rounds"][0])).fit(x,y)
    if (r.source.digest(m.rules_,m.values_,*m.thresholds_)!=d["structure_hash"] or
            r.metrics(m.decision_function(test),pack[3])["pred_hash"]!=record["pred_hash"]):
        raise ValueError("Wrong model")
    probes = np.array(PROBES)
    base,phi = m.explain(probes,reference=probes[0])
    raw = m.decision_function(probes)
    np.testing.assert_allclose(base+phi.sum(axis=1),raw,atol=1.e-12,rtol=0.)
    doc = dict(names=list(r.data.SGEMM),intercept=m.intercept_,trees=[],
               levels=[np.unique(col).astype(int).tolist() for col in x.T],
               examples=[dict(x=z,raw=float(f),phi=p.tolist())
                         for z,f,p in zip(PROBES,raw,phi,strict=True)])
    for rules,values in zip(m.rules_,m.values_,strict=True):
        nodes = [None]*len(values)
        active = [0]
        while active:
            i = active.pop()
            if i>=len(rules) or rules[i,0]<0:
                nodes[i] = float(values[i])
                continue
            a,u,b,v,mask = map(int,rules[i])
            nodes[i] = [a,int(m.thresholds_[a][u]),b,int(m.thresholds_[b][v]),mask]
            active.extend((2*i+1,2*i+2))
        while nodes[-1] is None:
            nodes.pop()
        doc["trees"].append(nodes)
    return compress(json.dumps(doc,separators=(",",":"),allow_nan=False).encode(),mtime=0)


def verify():
    doc = json.loads(decompress(FILE.read_bytes()))
    if [r["x"] for r in doc["examples"]]!=PROBES:
        raise ValueError("Changed probes")
    base = doc["examples"][0]["raw"]
    for row in doc["examples"]:
        if (row["raw"]!=portable(doc,row["x"]) or
                abs(row["raw"]-sum(row["phi"])-base)>1.e-12):
            raise ValueError("Inconsistent example")
    return len(doc["trees"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    if args.refit or args.build:
        rows = map(json.loads,(OUT/"runs.jsonl").read_bytes().splitlines())
        record, = (r for r in rows if (r["task"],r["seed"],r["model"])==("sgemm",SEED,"canopy"))
        blob = refit(record)
        if args.build:
            FILE.write_bytes(blob)
        elif json.loads(decompress(blob))!=json.loads(decompress(FILE.read_bytes())):
            raise ValueError("Changed export")
    print("Portable trees",verify())
