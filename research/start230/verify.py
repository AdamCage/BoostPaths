"""Standard-library audit for the panel, optimization diagnostics and report."""
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, archive, require
from research.start230.check import check_runs

MANIFEST = RESULTS/"230/manifest.json"
STAMP = "18050c4527e41b2bae4cf6fefc2c2a1f40a146335b26896e9ea719a2c0b839e6"


def check_gap():
    rows = archive(230,216)
    data = list(map(json.loads,(MANIFEST.parent/"optimality.jsonl").read_bytes().splitlines()))
    values = {"ridge":[],"smooth":[]}
    require(len(data)==432,"230 optimization coverage")
    for (row,m),r in zip(product(rows,values),data,strict=True):
        ident = (row["task"],row["seed"],m)
        rec = row["records"][m]
        n = rec["retained"]-rec["n_valid"]
        require((r["task"],r["seed"],r["model"])==ident and r["n"]==n and
                r["training_hash"]==rec["training_hash"],(ident,"training rows"))
        require(all(isfinite(r[k]) for k in ("primal","dual","gap","kl","energy","shift",
                                            "balance","center","kkt")),ident)
        obj = row["traces"][m]["inner"]["loss"][-1]
        require(abs(r["primal"]-obj/n)<1.e-10 and
                abs(r["primal"]-r["dual"]-r["gap"])<1.e-10 and
                abs(r["kl"]+r["energy"]-r["gap"])<1.e-10 and
                r["kl"]>=-1.e-11 and r["energy"]>=0 and r["gap"]>=-1.e-11 and
                all(0<=r[k]<1.e-10 for k in ("balance","center","kkt")),(ident,"optimization"))
        values[m].append(r["gap"])
    for m,v in values.items():
        print(f"230 {m} checked {len(v)} primal-dual gaps. Median {median(v):.9f}, max {max(v):.9f}.")


def hashes():
    paths = {RESULTS/"229/manifest.json",ROOT/"research/230.md"}
    paths.update((ROOT/"src/boostpaths/main_effects").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*230*.py"))
    paths.update(p for p in (ROOT/"research/start230").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in MANIFEST.parent.iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in sorted(paths):
        b = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl",".html"):
            b = b.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return out


def verify(seal=False):
    from research.start230.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"230 launch")
    check_runs()
    check_gap()
    require(render()==(MANIFEST.parent/"Start.html").read_bytes().replace(b"\r\n",b"\n"),"230 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"230 manifest")
    print("230 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"230 arguments")
    verify(sys.argv[1:]==["--seal"])
