"""Offline provenance and numerical audit of 096–114. Python standard library only."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import comb, expm1, isclose, log, log1p
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/"results"
MANIFEST = RESULTS/"114/manifest.json"
NUMBERS = range(96,115)
FOLDERS = ("tail096","tail097","tail098","tail099","holdout100","external101","large102",
           "matched103","group104","pool105","local106","block107","control108","explain109",
           "geometry110","nodes111","depth112","integrate113","audit114")
MODULES = ("tail","tail_tree","retention","group_tail","local_pair","radius_pair","geometry",
           "geometry_kernel","geometry_six")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x,y):
    require(isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10),(x,y))


def hashes():
    paths = {ROOT/f"src/boostpaths/{m}.py" for m in MODULES}
    paths.add(RESULTS/"095/manifest.json")
    for number,folder in zip(NUMBERS,FOLDERS,strict=True):
        tag = f"{number:03}"
        paths.add(ROOT/f"research/{tag}.md")
        paths.update(p for p in (ROOT/"research"/folder).iterdir() if p.suffix in (".md",".py"))
        paths.update((ROOT/"tests").glob(f"test_*{tag}*.py"))
        paths.update(p for p in (RESULTS/tag).iterdir() if p!=MANIFEST and
                     p.suffix in (".json",".jsonl",".gz",".csv",".html"))
    result = {}
    for p in sorted(paths):
        blob = p.read_bytes()
        if p.suffix in (".py",".md",".html",".jsonl"):
            blob = blob.replace(b"\r\n",b"\n")
        result[p.relative_to(ROOT).as_posix()] = sha256(blob).hexdigest()
    return result


def table(tag,name,count=None):
    with (RESULTS/f"{tag:03}"/(name+".csv")).open(encoding="utf-8-sig",newline="") as file:
        data = list(csv.DictReader(file))
    if count is not None:
        require(len(data)==count,(tag,name,len(data)))
    return data


def archive(tag,count):
    folder = RESULTS/f"{tag:03}"
    path = folder/"runs.jsonl"
    content = path.read_bytes() if path.exists() else gzip.decompress((folder/"runs.jsonl.gz").read_bytes())
    data = list(map(json.loads,content.splitlines()))
    require(len(data)==count,(tag,len(data)))
    return data


def check_tables():
    table(96,"tasks",1802)
    require(table(96,"means",34)[0]["config"]=="a0.5_t0.5","Prefix selection")
    require(table(97,"means",17)[0]["shrink"]=="0.05","Shrinkage selection")
    table(98,"tasks",44)
    require(table(98,"means",11)[0]["method"]=="light_focus","Tree selection")
    table(99,"tasks",12)
    require(table(99,"means",3)[0]["arm"]=="off","Large shrinkage")
    data = archive(100,459)
    require(len({(r["task"],r["seed"],r["model"]) for r in data})==459,"Duplicate 100")
    numeric = defaultdict(list)
    for r in data:
        numeric[r["task"],r["model"]].append(r["logloss"])
    for r in table(100,"tasks",153):
        losses = numeric[r["task"],r["model"]]
        require(len(losses)==3,"Unpaired 100")
        close(mean(losses),r["logloss"])
    require(sum(r["model"]=="catboost_native" for r in data)==69,"Native coverage")
    for n in (101,109,114):
        result = table(n,"effects",12)
        require(len([r for r in result if r["family"]=="libraries"])==9,"Noninferiority coverage")
        for r in result:
            require((r["pass_3pp"]=="True")== (float(r["upper"])<.03),"Noninferiority criterion")
    archive(101,130)
    big = archive(102,30)
    require(sum(r["n_train"]+r["n_test"] for r in big if r["model"]=="tail")==434489,"Large panel size")
    archive(103,78)
    archive(104,208)
    table(105,"tasks",62)
    records = archive(106,84)
    require(sum(r["active"] for r in records)==10,"Local activations")
    require(all(r["active"] or r["base_hash"]==r["raw_hash"] for r in records),"Abstention changed base")
    archive(107,36)
    archive(108,48)
    archive(109,52)


def check_geometry():
    runs = archive(110,748)
    groups = defaultdict(list)
    for r in runs:
        require(0<=r["error"]<1e-9,"Geometry sum")
        if r["model"]=="terminal":
            require(r["continued"]==0,"Terminal route")
        if r["model"]=="all" and r["task"] in ("nested_xor","branches"):
            require(r["gate"] and r["branch"],"First two levels")
        groups[r["model"],r["task"]].append(r["expected"])
    require(len(groups)==187 and all(len(v)==4 for v in groups.values()),"Unpaired 110")
    for r in table(110,"tasks",187):
        close(mean(groups[r["model"],r["task"]]),r["expected"])
    archive(111,130)
    table(111,"nodes",1170)
    explanations = table(111,"explanations",130)
    for r in explanations:
        require(max(float(r[k] or 0.) for k in ("error","fields_error","merged_error"))<1e-9,
                "Incorrect attribution")
    for r in archive(112,336):
        p = .5+r["u"]
        close(r["bound"],-p*log(p)-(1-p)*log(1-p))
        require(r["risk"]>=r["bayes"]-1e-12,"Below Bayes risk")
        if r["model"] not in ("all","wide"):
            require(r["risk"]>=r["bound"]-1e-12 and abs(r["walsh"])<1e-12,"Support violation")
    # Independent complement count. Each selected pair may contribute just one
    # candidate in a list missing every complementary pair.
    for r in table(112,"coverage",24):
        n = comb(int(r["active"]),4)
        m = min(n,512)
        empty = sum(comb(35,j)*(2**j)*comb(n-70,m-j) for j in range(36))
        total = comb(n,m)
        q = (total-empty)/total
        chance = 1. if q==1 else -expm1(int(r["trees"])*log1p(-q))
        close(q,r["one_tree"])
        close(chance,r["any_tree"])
    original = archive(113,156)
    base = {(r["task"],r["seed"]):r for r in original if r["model"]=="geo_all"}
    require(len(base)==78,"Integration coverage")
    losses = defaultdict(list)
    for row in original:
        losses[row["task"],row["model"]].append(row["logloss"])
        require(row["error"]<1e-8,"Six-path sum")
    require(len(losses)==52 and all(len(v)==3 for v in losses.values()),"Unpaired integration")
    by_task = {(r["task"],r["model"]):float(r["logloss"]) for r in table(113,"tasks",156)}
    for key,v in losses.items():
        close(mean(v),by_task[key])
    for r in table(113,"effects",6):
        diffs = [loss-by_task[task,r["reference"]] for (task,model),loss in by_task.items()
                 if model==r["model"]]
        close(mean(diffs),r["delta"])
        require(sum(d < -1e-12 for d in diffs)==int(r["wins"]),"Win count")
    refits = archive(114,52)
    require(len({(r["task"],r["seed"]) for r in refits})==52,"Duplicate refit")
    require({r["seed"] for r in refits}=={100011,100014},"Refit seeds")
    for row in refits:
        if row["seed"]==100011:
            ref = base[row["task"],row["seed"]]
            for k in ("raw_hash","rounds","weights","curves_hash"):
                require(row[k]==ref[k],"Changed 113/114 fit")
    exact = [r for r in table(114,"coalitions") if r["model"]=="geo_all" and r["checked"]=="True"]
    require(len(exact)==96 and all(float(r["error"])<1e-8 for r in exact),"Coalition check")
    for family,count in (("internal",3),("libraries",4)):
        require(sum(r["pass_3pp"]=="True" for r in table(114,"effects")
                    if r["family"]==family)==count,"Explanation comparison")
    print("Verified 748 synthetic fits, 130 single paths, 336 exact risks, 156 integrations and 52 refits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    args = parser.parse_args()
    check_tables()
    check_geometry()
    current = hashes()
    if args.seal:
        with MANIFEST.open("xb") as file:
            file.write((json.dumps(current,indent=2,sort_keys=True)+"\n").encode())
    saved = json.loads(MANIFEST.read_bytes())
    require(saved==current,"Archive changed: "+str(sorted(k for k in saved.keys()|current.keys()
                                                        if saved.get(k)!=current.get(k))))
    print(f"Verified {len(current)} file hashes across 096–114.")


if __name__=="__main__":
    main()
