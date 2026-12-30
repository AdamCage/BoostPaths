"""Verify the cap comparison, fixed-baseline certificates and both offline pages."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.horizon244 import demo, example, scale, tables, portable, witness, predictor

MANIFEST = RESULTS/"244/manifest.json"
STAMPS = {
    "protocol.json": "93f2b964deabc1130f8232d4a7099141215776bb68c41ca869617a14f9e25e91",
    "decisions.json": "4454d5bd3168cf254fe602c7a65cd22a4b16e532153ac6404e87bc6f6f08cc08",
    "refit.json": "c85f0e57777567b04785d143be5de78d4e63aaae33798ca943df76ee8279ffdc",
}


def hashes():
    paths = {RESULTS/"243/manifest.json",ROOT/"research/244.md"}
    paths.add(ROOT/"output/pdf/FixedBaseline.pdf")
    paths.update((ROOT/"src/boostpaths/horizon_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*244*.py"))
    paths.update(p for p in (ROOT/"research/horizon244").iterdir()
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
            require((t,"canopy",r)==(row["task"],row["model"],row["rival"]),"244 paired order")
            require((int(row["n"]),int(row["clusters"]))==sizes[t],"244 cluster counts")
            d = float(row["delta"])
            require(abs(d-(losses[t,"canopy"]-losses[t,r]))<1.e-12,"244 paired loss")
            lo,hi,a,b = (float(row[k]) for k in ("low","high","adjlow","adjhigh"))
            require(a<lo<d<hi<b and float(row["se"])>0. and
                    max(abs(lo+hi-2*d),abs(a+b-2*d))<1.e-12,"244 paired intervals")
            left,right = float(row["loo_low"]),float(row["loo_high"])
            require(left<=d<=right,"244 cluster deletions")
            if b<0. or a>0.:
                excludes.add((t,r,b<0.))
            if left<0.<right:
                changes.add((t,r))
    require(excludes=={("year",r,False) for r in rivals[1:]} |
            {("sgemm","axis",True),("sgemm","catboost",True),("cook","axis",True)},
            "244 adjusted intervals")
    require(changes=={("cook","lightgbm")},"244 leave-one-out sign change")


def certificates():
    """Compare the archived counts to the separately recomputed rational audit."""
    def rows(name):
        for line in (MANIFEST.parent/name).read_bytes().splitlines():
            yield json.loads(line,object_pairs_hook=tables._sorted)
    solved,contrasts = 0,0
    inputs = (rows("runs.jsonl"),rows("exact.jsonl"),rows("certificates.jsonl"))
    for key,fit,game,proof in zip(tables.check.KEYS,*inputs,strict=True):
        tables._keys(proof,"task seed model game_hash moving fixed",key)
        require(key==(proof["task"],proof["seed"],proof["model"]) and
                proof["game_hash"]==game["game_hash"],"244 different contribution tensor")
        for test in ("moving","fixed"):
            r,g = proof[test],game[test]
            tables._keys(r,"sha solved contrasts zero infinite capped stable "
                         "finite_error status disagreements",key)
            total = 32*6*(fit["meta"]["groups"]-3)
            require(all(tables._nat(r[k]) for k in ("solved","zero","infinite","status",
                                                    "contrasts","disagreements")) and
                    tables._hex(r["sha"]) and r["solved"]<=r["contrasts"]==total and
                    r["zero"]+r["infinite"]<=32 and r["infinite"]==r["stable"][-1]
                    and r["zero"]<=32-r["stable"][0],"244 malformed certificate summary")
            require(r["status"]==r["disagreements"]==0 and r["stable"]==g["stable"] and
                    0.<=r["finite_error"]<=1.e-8 and abs(r["capped"]-g["capped"])<=32.e-8,
                    "244 rational cross-check differs")
            solved += r["solved"]
            contrasts += total
    return solved,contrasts


def registration():
    for name,digest in STAMPS.items():
        data = (MANIFEST.parent/name).read_bytes()
        require(sha256(data).hexdigest()==digest,"244 "+name)
        if name!="decisions.json":
            for f,expected in json.loads(data)["files"].items():
                p = ROOT/f
                raw = p.read_bytes()
                if p.suffix in (".md",".py",".jsonl",".html"):
                    raw = raw.replace(b"\r\n",b"\n")
                require(sha256(raw).hexdigest()==expected,"244 registered file "+f)


def verify(seal=False):
    sums = hashes()
    registration()
    require(tables.verify()==9,"244 summaries")
    paired(tables.tables()["summary"])
    print("244 rational audit, explicit and total contrasts",*certificates())
    require(scale.verify()==(1458,20),"244 rational certificates")
    require(example.render()==(MANIFEST.parent/"Radius.html").read_bytes(),"244 example")
    require(demo.render()==(MANIFEST.parent/"Horizon.html").read_bytes(),"244 results")
    require(portable.verify()==601,"244 portable model")
    require(0<witness.verify()<1,"244 exact example")
    require(predictor.render()==(MANIFEST.parent/"Select.html").read_bytes(),"244 predictor")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"244 manifest")
    print("244 verified",len(sums),"file hashes, 293 curves, 112 refits and reference audits.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"244 arguments")
    verify(sys.argv[1:]==["--seal"])
