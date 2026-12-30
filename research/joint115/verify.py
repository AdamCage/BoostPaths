"""Cross-check experiments 115–126 and their archive with the standard library."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import comb, cos, isclose, log, pi, sin, sqrt, tan
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/"results"
MANIFEST = RESULTS/"126/manifest.json"
FOLDERS = ("joint115","six116","paired117","holdout118","audit119","certify120",
           "race121","comparison122","average123","matched124","coverage125","backfit126")
MODULES = ("joint","joint_six","paired","racing","averaged")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x,y):
    require(isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10),(x,y))


def hashes():
    paths = {ROOT/f"src/boostpaths/{m}.py" for m in MODULES}
    paths.update((RESULTS/"114/manifest.json",ROOT/"tests/test_racing.py"))
    for number,folder in enumerate(FOLDERS,115):
        paths.add(ROOT/f"research/{number}.md")
        paths.update(p for p in (ROOT/"research"/folder).iterdir() if p.suffix in (".md",".py"))
        paths.update((ROOT/"tests").glob(f"test_*{number}*.py"))
        paths.update(p for p in (RESULTS/str(number)).rglob("*") if p!=MANIFEST and
                     p.suffix in (".json",".jsonl",".gz",".csv",".html"))
    result = {}
    for p in sorted(paths):
        blob = p.read_bytes()
        if p.suffix in (".py",".md",".html",".jsonl"):
            blob = blob.replace(b"\r\n",b"\n")
        result[p.relative_to(ROOT).as_posix()] = sha256(blob).hexdigest()
    return result


def table(tag,name,count=None):
    with (RESULTS/str(tag)/(name+".csv")).open(encoding="utf-8-sig",newline="") as file:
        data = list(csv.DictReader(file))
    if count is not None:
        require(len(data)==count,(tag,name,len(data)))
    return data


def archive(tag,count):
    folder = RESULTS/str(tag)
    path = folder/"runs.jsonl"
    content = path.read_bytes() if path.exists() else gzip.decompress((folder/"runs.jsonl.gz").read_bytes())
    data = list(map(json.loads,content.splitlines()))
    require(len(data)==count,(tag,len(data)))
    return data


def student(df,prob):
    # With t=sqrt(df)*tan(theta) the density is proportional to cos(theta)**(df-1).
    def integral(x):
        older,current = x,sin(x)
        for k in range(2,df):
            older,current = current,(sin(x)*cos(x)**(k-1)+(k-1)*older)/k
        return current if df>1 else older
    low,high = 0.,pi/2
    target = integral(high)*(2*prob-1)
    for _ in range(60):
        mid = (low+high)/2
        if integral(mid)<target:
            low = mid
        else:
            high = mid
    return sqrt(df)*tan(mid)


def paired(row,d):
    t = student(len(d)-1,1-.05/(2*(3 if row["reference"]!="compact_six" else 1)))
    close(row["delta"],mean(d))
    width = t*stdev(d)/sqrt(len(d))
    close(row["low"],mean(d)-width)
    close(row["high"],mean(d)+width)
    close(row["loo_high"],(sum(d)-min(d))/(len(d)-1))
    require(int(row["wins"])==sum(v < -1e-12 for v in d),"Wrong wins")


def check_search():
    groups,ids = defaultdict(list),{}
    for r in archive(115,1008):
        p = .5+r["u"]
        close(r["bound"],-p*log(p)-(1-p)*log(1-p))
        require(r["error"]<1e-9 and r["risk"]>=r["bayes"]-1e-12,"Incorrect 115")
        if not r["ever"]:
            require(r["risk"]>=r["bound"]-1e-10,"Support violation")
        key = r["width"],r["seed"],r["u"]
        require(ids.setdefault(key,r["data_hash"])==r["data_hash"],"Different designs")
        groups[r["width"],r["u"],r["model"]].append(r)
    require(len(ids)==144 and len(groups)==63,"Incomplete 115")
    for row in table(115,"means",63):
        values = groups[int(row["width"]),float(row["u"]),row["model"]]
        close(row["risk"],mean(r["risk"] for r in values))
        require(int(row["below"])==sum(r["risk"]<r["bound"]-1e-10 for r in values),"Bound counts")
    for r in archive(120,96):
        require(r["correct"]==comb(8,4)//2 and r["nominated"],"Wrong first screen")
        if r["size"]==384:
            require(r["bound"]>.98307,"Lower bound")
        if r["size"] in (64,128):
            close(r["bound"],0.)
    arms = defaultdict(list)
    for row in archive(116,26):
        require(len({r["model"] for r in row["fits"]})==12,"116 variants")
        for r in row["fits"]:
            arms[r["model"]].append(r["logloss"])
    for row in table(116,"means",12):
        close(row["logloss"],mean(arms[row["model"]]))
    prior,common = {},{}
    for r in archive(117,168):
        k = r["task"],r["seed"]
        require(common.setdefault(k,r["unchanged"])==r["unchanged"],"Unpaired 117")
        if r["model"]=="joint" and r["panel"]==102:
            prior[r["task"]] = r
    require(len(common)==84 and len(prior)==6,"Missing 117")
    rows = archive(121,12)
    fast = [r for r in rows if r["model"]=="racing"]
    slow = [r for r in rows if r["model"]=="paired"]
    require(len(fast)==len(slow)==6,"Racing coverage")
    for r in slow:
        require(all(r[k]==prior[r["task"]][k] for k in ("raw_hash","phi_hash","rounds","weights")),
                "Different 121 control")
    for r in fast:
        require(r["error"]<1e-8 and r["weights"][2]==0,"Racing paths")
        require(r["active"] or r["base"]["raw_hash"]==r["raw_hash"],"Inactive correction")
    s = table(121,"summary",1)[0]
    close(s["cpu_speedup"],sum(r["cpu"] for r in slow)/sum(r["cpu"] for r in fast))
    close(s["active"],sum(r["active"] for r in fast))
    print("Verified 1,008 synthetic fits, 96 bounds, 312 variants and 180 real-data fits in 117/121.")


def check_benchmark():
    rows = archive(118,417)
    reference = {(r["task"],r["seed"],r["model"]):r for r in rows}
    require(len(reference)==417 and sum(r["model"]=="catboost_native" for r in rows)==57,"118 coverage")
    tasks = sorted({r["task"] for r in rows})
    require(len(tasks)==24,"118 tasks")
    def lookup(t,m):
        return [reference[t,i,m] for i in (118011,118012,118013)]
    require(sum(sum(lookup(t,"joint")[0][k] for k in ("n_train","n_test")) for t in tasks)==115214,
            "Panel size")
    losses = {}
    for row in table(118,"means",5):
        m = row["model"]
        for t in tasks:
            losses[t,m] = mean(r["logloss"] for r in lookup(t,m))
        for k in ("logloss","auc","brier"):
            close(row[k],mean(mean(r[k] for r in lookup(t,m)) for t in tasks))
    for row in table(118,"effects",4):
        paired(row,[losses[t,"joint"]-losses[t,row["reference"]] for t in tasks])
        require(float(row["low"])<0<float(row["high"]) and float(row["loo_high"])<0,"118 claim")
    controls = defaultdict(list)
    common = {}
    for r in archive(122,216):
        t,s,m = r["task"],r["seed"],r["model"]
        j = reference[t,s,"joint"]
        require(common.setdefault((t,s),r["unchanged"])==r["unchanged"],"Different controls")
        for k in ("rounds","evaluated"):
            require(all(r[k][i]==j[k][i] for i in (0,1,3,4,5)),"Changed common path length")
        controls[t,m].append(j["logloss"]-r["logloss"])
    require(len(controls)==72 and all(len(v)==3 for v in controls.values()),"Incomplete controls")
    for row in table(122,"effects",3):
        paired(row,[mean(controls[t,row["reference"]]) for t in tasks])
    first = {}
    for r in archive(119,240):
        t,s,m = r["task"],r["seed"],r["model"]
        if s==118011:
            j = reference[t,s,m]
            require(all(r[k]==j[k] for k in ("raw_hash","pred_hash","curves_hash","rounds","weights")),
                    "Pairing 118/119")
        if m=="joint":
            first[t,s] = r
    require(len(first)==48,"Missing refits")
    checks = [r for r in table(119,"coalitions") if r["model"]=="joint" and r["checked"]=="True"]
    require(len(checks)==86 and max(float(r["error"]) for r in checks)<1e-8,"Direct game")
    singles = {(r["task"],r["model"]):r for r in table(119,"tasks",120) if r["eligible"]=="True"}
    require(len(singles)==105,"Eligibility")
    repeated = {}
    for r in archive(123,48):
        key = r["task"],r["seed"]
        require(key not in repeated and r["jensen"]>=-1e-12,"Repeat coverage or convexity")
        require(len(r["components"])==4 and all(first[key][k]==r["components"][0][k]
                for k in ("raw_hash","pred_hash","rounds","weights","curves_hash")),"123 component")
        repeated[key] = r
    averaged = {r["task"]:r for r in table(123,"tasks",24)}
    for t in tasks:
        v = [repeated[t,s] for s in (118011,118014)]
        close(averaged[t]["logloss"],mean(r["logloss"] for r in v))
        if (t,"joint") in singles:
            x,y = [r["explain"]["top"] for r in v]
            close(averaged[t]["top3"],mean(len((set(map(abs,a))&set(map(abs,b)))-{0})/3
                                           for a,b in zip(x,y,strict=True)))
    for n in (119,123):
        counts = defaultdict(int)
        for r in table(n,"effects",12):
            m,k = r["competitor"],r["metric"]
            d = []
            for t in tasks:
                if (t,m) in singles:
                    model = averaged[t] if n==123 else singles[t,"joint"]
                    d.append((float(model[k])-float(singles[t,m][k]))*(1 if k=="fraction90" else -1))
            crit = student(20,1-.05/(9 if r["family"]=="libraries" else 3))
            upper = mean(d)+crit*stdev(d)/sqrt(21)
            close(upper,r["upper"])
            require((r["pass_3pp"]=="True")==(upper<.03),"Noninferiority")
            counts[r["family"]] += int(upper<.03)
        print(f"{n}: {counts['libraries']}/9 external and {counts['internal']}/3 internal checks passed.")
    print("Verified 417 benchmark fits, 240 explanation fits, 216 controls and 192 ensemble components.")


def check_followups():
    controls = {(r["task"],r["seed"],r["model"]):r for r in archive(119,240)}
    grouped = defaultdict(list)
    for r in archive(124,144):
        k = r["task"],r["seed"],r["model"]
        require(len(r["components"])==4 and all(controls[k][f]==r["components"][0][f]
                for f in ("raw_hash","pred_hash","curves_hash","rounds","weights")),"124 controls")
        grouped[k[0],k[2]].append(r["logloss"])
    for r in archive(123,48):
        grouped[r["task"],"averaged"].append(r["logloss"])
    panel = {(r["task"],r["model"]):r for r in table(124,"tasks",96)}
    require(len(grouped)==len(panel)==96,"124 panel")
    for k,v in grouped.items():
        require(len(v)==2,"Missing slot")
        close(mean(v),panel[k]["logloss"])
    tasks = sorted({t for t,m in panel})
    for row in table(124,"predictive",3):
        paired(row,[mean(grouped[t,"averaged"])-mean(grouped[t,row["reference"]]) for t in tasks])
    for row in table(124,"effects",9):
        m,k = row["competitor"],row["metric"]
        d = [(float(panel[t,"averaged"][k])-float(panel[t,m][k]))*(1 if k=="fraction90" else -1)
             for t in tasks if panel[t,m]["eligible"]=="True"]
        require(len(d)==21,"124 eligibility")
        upper = mean(d)+student(20,1-.05/9)*stdev(d)/sqrt(21)
        close(upper,row["upper"])
        require((row["pass_3pp"]=="True")==(upper<.03),"124 decision")
    for row in table(125,"bounds",12):
        p,q = int(row["width"]),int(row["scanned"])
        close(comb(q,8)/comb(p,8),row["coverage"])
        require(comb(q,4)+comb(q-4,4)==int(row["candidates"]),"Number of tests")
        costs = sum(float(row[k]) for k in ("outside","weak_miss","strong_miss","false_first","false_second"))
        close(max(0.,1-costs)*float(row["coverage"]),row["lower"])
    prior = {(r["width"],r["seed"],r["u"]):r for r in archive(115,1008) if r["model"]=="joint"}
    for row in archive(126,144):
        ref = prior.pop((row["width"],row["seed"],row["u"]))
        require(all(row[k]==ref[k] for k in ("data_hash","offered","nominated")),"Changed screen")
        for family in ("all","multi"):
            trials = {r["method"]:r for r in row["records"] if r["family"]==family}
            values = [trials[m]["score"] for m in ("greedy","root","coordinate","joint")]
            require(values==sorted(values),"Nonmonotone coordinate search")
            for r in trials.values():
                close(r["score"]/values[-1],r["relative"])
            if family=="multi":
                require(trials["joint"]["cover"]==row["nominated"],"Different nomination")
    require(not prior,"Missing 126 designs")
    print("Verified 576 matched components, 12 proposal bounds and 144 first-round designs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    args = parser.parse_args()
    check_search()
    check_benchmark()
    check_followups()
    current = hashes()
    if args.seal:
        with MANIFEST.open("xb") as file:
            file.write((json.dumps(current,indent=2,sort_keys=True)+"\n").encode())
    saved = json.loads(MANIFEST.read_bytes())
    require(saved==current,"Archive changed: "+str(sorted(k for k in saved.keys()|current.keys()
                                                        if saved.get(k)!=current.get(k))))
    print(f"Verified {len(current)} file hashes across 115–126.")


if __name__=="__main__":
    main()
