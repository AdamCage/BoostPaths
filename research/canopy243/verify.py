"""Verify CanopyBoost, its binary split guarantees and sensitivity checks offline."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.canopy243.check import check_runs

MANIFEST = RESULTS/"243/manifest.json"
STAMP = "53cda446fe2e23f136d0e30d81f3b8847f954b5524dbf30af507bca66d9c0fd7"


def hashes():
    paths = {RESULTS/"242/manifest.json",ROOT/"research/243.md"}
    paths.add(ROOT/"output/pdf/BinarySplits.pdf")
    paths.update((ROOT/"src/boostpaths/canopy_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*243*.py"))
    paths.update(p for p in (ROOT/"research/canopy243").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in MANIFEST.parent.iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in sorted(paths):
        b = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl",".html"):
            b = b.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return out


def paired(tasks):
    losses = {(r["task"],r["model"]):r["logloss"] for r in tasks}
    sizes = {"year":(51630,51609), "sgemm":(48320,48320), "cook":(44827,55)}
    rivals = ("axis","catboost","lightgbm","xgboost")
    excludes, changes = set(), set()
    with (MANIFEST.parent/"paired.csv").open(encoding="utf-8") as src:
        pairs = ((t,r) for t in sizes for r in rivals)
        for (t,r),row in zip(pairs,csv.DictReader(src),strict=True):
            require((t,"canopy",r)==(row["task"],row["model"],row["rival"]),"243 paired order")
            require((int(row["n"]),int(row["clusters"]))==sizes[t],"243 cluster counts")
            d = float(row["delta"])
            require(abs(d-(losses[t,"canopy"]-losses[t,r]))<1.e-12,"243 paired loss")
            lo,hi,a,b = (float(row[k]) for k in ("low","high","adjlow","adjhigh"))
            require(a<lo<d<hi<b and float(row["se"])>0. and
                    max(abs(lo+hi-2*d),abs(a+b-2*d))<1.e-12,"243 paired intervals")
            if b<0. or a>0.:
                excludes.add((t,r,b<0.))
            left,right = float(row["loo_low"]),float(row["loo_high"])
            require(left<=d<=right,"243 cluster deletions")
            if left<0.<right:
                changes.add((t,r))
    require(excludes=={("year","catboost",True),("sgemm","axis",True),
                       ("sgemm","catboost",True),("cook","axis",True)},"243 adjusted contrasts")
    require(changes=={("cook","lightgbm")},"243 sign reversal")


def verify(seal=False):
    from research.canopy243 import demo, envelope, export, predictor, probe, sensitivity

    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"243 launch")
    _, tasks, _ = check_runs()
    paired(tasks)
    sensitivity.verify()
    require(probe.verify()==(6855,8003),"243 node diagnostic")
    require(envelope.verify()==(216,4320,525540),"243 sharp bounds")
    require(export.verify()==384,"243 model export")
    require(predictor.render()==(MANIFEST.parent/"Canopy.html").read_bytes(),"243 predictor")
    require(demo.render()==(MANIFEST.parent/"Envelope.html").read_bytes(),"243 envelope")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"243 manifest")
    print("243 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"243 arguments")
    verify(sys.argv[1:]==["--seal"])
