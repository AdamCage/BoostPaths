"""Independent arithmetic and archive checks for studies 127 through 142."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.joint115.verify import archive, close, require, student, table

RESULTS = ROOT/"results"
MANIFEST = RESULTS/"142/manifest.json"
FOLDERS = ("adaptive127","blend128","tables129","regimes130","holdout131","audit132","transfer133",
           "aggregation134","scale135","factor136","match137","robust138","concentrate139",
           "repeat140","concentrate141","repeat142")
MODULES = ("adaptive_kernel","adaptive_split","adaptive_paths","adaptive_table","concentrated")
LIBS = ("catboost","lightgbm","xgboost")
FIELDS = ("raw_hash","pred_hash","curves_hash","rounds","weights")
METRICS = ("fraction90","top3","mask_win")


def hashes():
    paths = {ROOT/f"src/boostpaths/{m}.py" for m in MODULES}
    paths.add(RESULTS/"126/manifest.json")
    for number,folder in enumerate(FOLDERS,127):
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


def same(a,b,fields=FIELDS):
    require(all(a[k]==b[k] for k in fields),"Incorrect pairing")


def interval(r,d,tests=3):
    err = student(len(d)-1,1-.025/tests)*stdev(d)/sqrt(len(d))
    close(r["delta"],mean(d))
    close(r["low"],mean(d)-err)
    close(r["high"],mean(d)+err)
    if "wins" in r:
        require(int(r["wins"])==sum(x<-1e-12 for x in d),"Wrong wins")
    if "loo_high" in r:
        close(r["loo_high"],(sum(d)-min(d))/(len(d)-1))


def check_development():
    by = defaultdict(list)
    inputs = {}
    for r in archive(127,1008):
        k = r["task"],r["seed"]
        require(inputs.setdefault(k,r["data_hash"])==r["data_hash"],"127 changing inputs")
        require(r["error"]<1e-8 and 0<=r["continued"]<=r["multi"]<=r["size"],"127 geometry")
        close(r["excess"],r["risk"]-r["bayes"])
        by[r["model"]].append(r["risk"])
    require(len(inputs)==112 and len(by)==9,"127 coverage")
    for r in table(127,"means",9):
        close(r["risk"],mean(by[r["model"]]))
    selected,arm = {},defaultdict(list)
    for r in archive(128,50):
        require(len(r["fits"])==12,"128 arms")
        for f in r["fits"]:
            require(f["error"]<1e-8,"128 attribution")
            arm[f["model"]].append(f["logloss"])
            if f["model"]=="single":
                selected[r["panel"],r["task"]] = f
    require(len(selected)==50 and min(arm,key=lambda k:mean(arm[k]))=="single","128 selection")
    for r in table(128,"means",12):
        close(r["logloss"],mean(arm[r["model"]]))
    losses = []
    for r in archive(129,200):
        if r["slot"]==0:
            same(r,selected[r["panel"],r["task"]],(*FIELDS,"conditional_hash"))
        if r["slot"]!=3:
            losses.append(r["logloss"])
        if r["explain"]:
            same(r,r["explain"],["raw_hash"])
            require(r["explain"]["group_error"]<1e-8,"129 attribution")
    require(len(losses)==150,"129 coverage")
    close(mean(losses),next(r["logloss"] for r in table(129,"means",6) if r["model"]=="adaptive"))
    for r in archive(134,50):
        target = next(f for f in r["fits"] if f["model"]=="paired16")
        same(target,selected[r["panel"],r["task"]],(*FIELDS,"conditional_hash"))
    for r in archive(133,108):
        require(0<=r["low"]<=r["wrong"]+1e-11<=r["high"]+2e-11<=1.+2e-11,"133 tail")
        close(abs(r["target"])*r["wrong"]/r["n"],r["regret"])
    for r in archive(135,6):
        require(r["trace_bytes"]==8*(r["n_train"]-r["n_inner"])*sum(r["evaluated"]),"135 trace memory")
        require(r["error"]<1e-8,"135 attribution")
    print("Verified synthetic scores, selection, 200 refits, 108 tail bounds, weights and trace memory.")


def check_benchmark():
    controls = {(r["task"],r["seed"],r["model"]):r for r in archive(131,357)}
    tasks = sorted({t for t,s,m in controls})
    require(len(tasks)==20 and len(controls)==357,"131 coverage")
    def reps(t,m):
        return [controls[t,s,m] for s in (131011,131012,131013)]
    require(sum(sum(reps(t,"adaptive")[0][k] for k in ("n_train","n_test")) for t in tasks)==58512,"131 rows")
    loss = {}
    for r in table(131,"means",5):
        m = r["model"]
        for t in tasks:
            loss[t,m] = mean(p["logloss"] for p in reps(t,m))
            for a,b in zip(reps(t,m),reps(t,"adaptive"),strict=True):
                same(a,b,("data_hash","split_hash","groups_hash"))
        for k in ("logloss","auc","brier"):
            close(r[k],mean(mean(p[k] for p in reps(t,m)) for t in tasks))
    for r in table(131,"effects",4):
        m = r["reference"]
        d = [loss[t,"adaptive"]-loss[t,m] for t in tasks]
        interval(r,d,3 if m in LIBS else 1)
        passed = float(r["high"])<0 and float(r["loo_high"])<0
        require((r["confirmed"]=="True")==passed==(m in LIBS),"131 primary criterion")
    native = {t:mean(r["logloss"] for r in reps(t,"catboost_native"))
              for t in tasks if (t,131011,"catboost_native") in controls}
    require(len(native)==19,"131 native coverage")
    for r in table(131,"native",3):
        names = tasks if r["group"]=="all" else list(native)
        interval(r,[loss[t,r["model"]]-native.get(t,loss[t,"catboost"]) for t in names],1)
    for r in table(138,"summary",5):
        require(int(r["assignments"])==2**20 and int(r["pairs"])==190,"138 permutations")
        close(r["mean_p"],int(r["mean_count"])/2**20)
        close(r["signed_rank_p"],int(r["signed_rank_count"])/2**20)
    expl = {(r["task"],r["seed"],r["model"]):r for r in archive(132,200)}
    for k,r in expl.items():
        if k[1]==131011:
            same(r,controls[k])
        if k[2]=="adaptive":
            require(r["explain"]["group_error"]<1e-8,"132 attribution")
    coal = [r for r in table(132,"coalitions") if r["model"]=="adaptive" and r["checked"]=="True"]
    require(len(coal)==68 and max(float(r["error"]) for r in coal)<1e-8,"132 oracle")
    for tag in (130,132):
        scores = {}
        for r in table(tag,"tasks"):
            if r["eligible"]=="True":
                scores[(r.get("panel",""),r["task"]),r["model"]] = r
        for r in table(tag,"effects"):
            if r.get("panel","pooled")=="pooled":
                harm(r,"adaptive",scores)
    for r in archive(136,60):
        f = next(z for z in r["fits"] if z["model"]=="single_paired")
        same(f,controls[r["task"],r["seed"],"adaptive"],(*FIELDS,"conditional_hash"))
    values = {(r["task"],r["model"]):float(r["logloss"]) for r in table(136,"tasks",120)}
    parts = json.loads((RESULTS/"136/protocol.json").read_bytes())["contrasts"]
    for r in table(136,"effects",4):
        d = [sum(v*values[t,k] for k,v in parts[r["contrast"]].items()) for t in tasks]
        interval(r,d,4)
    other = defaultdict(list)
    for r in archive(137,180):
        t,s,m = r["task"],r["seed"],r["model"]
        same(r,controls[t,s,m],("curves_hash","data_hash"))
        require(r["error"]<1e-5,"137 logits")
        for rule in ("matched","minimum"):
            other[t,m,rule].append(r[rule]["logloss"])
    for r in table(137,"effects",9):
        m,v = r["reference"],r["rule"]
        d = [loss[t,"adaptive"]-(loss[t,m] if v=="original" else mean(other[t,m,v])) for t in tasks]
        interval(r,d)
    print("Verified all three primary decisions, native control, attributions and matched library fits.")
    return controls,expl


def harm(r,model,scores):
    k,m = r["metric"],r["competitor"]
    d = [(float(val[k])-float(scores[t,m][k]))*(1 if k=="fraction90" else -1)
         for (t,name),val in scores.items() if name==model]
    require(len(d)==int(r["tasks"]),"Task count")
    upper = mean(d)+student(len(d)-1,1-.05/(9 if r["family"]=="libraries" else 3))*stdev(d)/sqrt(len(d))
    close(mean(d),r["harm"])
    close(upper,r["upper"])
    require((r["pass_3pp"]=="True")==(upper<.03),"Noninferiority")


def check_repeats(controls,expl):
    cases = {}
    design = {}
    for number,n in ((139,40),(140,120),(141,80),(142,240)):
        for r in archive(number,n):
            t,s,j = r["task"],r["seed"],r.get("outer",131011)
            own = "fits" in r
            parts = r["parts" if own else "components"]
            require([v["seed"] for v in parts]==[s,s+1000,s+2000],"Repeat seeds")
            m = "adaptive" if own else r["model"]
            if j==131011:
                same(parts[0],expl[t,s,m],(*FIELDS,"split_hash"))
            elif s==j:
                same(parts[0],controls[t,j,m],(*FIELDS,"split_hash"))
            for f in r["fits"] if own else [r]:
                e = f["explain"]
                key = t,j,s
                same(f,e,["raw_hash"])
                marks = e["design_hash"],tuple(v["split_hash"] for v in parts)
                require(marks==design.setdefault(key,marks),"Different references or inner splits")
                require(e["error"]<1e-8 and e.get("group_error",0.)<1e-8,"Explanation identity")
                cases[t,j,s,f["model"]] = f
    require(len(design)==120 and len(cases)==600,"Incomplete repeats")
    all_scores = defaultdict(lambda:defaultdict(list))
    for n,count in ((139,40),(140,60),(141,80),(142,120)):
        for r in table(n,"tasks",count):
            t,j,m = r["task"],int(r.get("outer",131011)),r["model"]
            pair = [cases[t,j,s,m] for s in (j,j+3)]
            a,b = [f["explain"] for f in pair]
            scores = {k:mean(f[k] for f in pair) for k in ("logloss","auc","brier")}
            scores["fraction90"] = (a["size_sum"]+b["size_sum"])/(2*a["n"]*a["groups"])
            scores["mask_win"] = (a["mask_points"]+b["mask_points"])/(256*a["n"])
            scores["top3"] = mean(len((set(map(abs,u))&set(map(abs,v)))-{0})/3
                                  for u,v in zip(a["top"],b["top"],strict=True))
            for k,value in scores.items():
                close(value,r[k])
                all_scores[t,m][k].append(value)
    require(len(all_scores)==100 and all(len(z["logloss"])==3 for z in all_scores.values()),"Task grid")
    for number in (140,142):
        scores = {key:{k:vs[0] if number==140 else mean(vs) for k,vs in vals.items()}
                  for key,vals in all_scores.items()}
        for r in table(number,"combined",5):
            for k in ("logloss",*METRICS):
                close(r[k],mean(v[k] for (t,m),v in scores.items() if m==r["model"]))
        for r in table(number,"predictive",8):
            model,other = r["model"],r["reference"]
            d = [v["logloss"]-scores[t,other]["logloss"] for (t,m),v in scores.items() if m==model]
            interval(r,d,3 if other in LIBS else 1)
        for r in table(number,"effects",24):
            harm(r,r["model"],scores)
    print("Verified 1,440 component fits, 600 sets of explanations and pooled paired decisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    args = parser.parse_args()
    check_development()
    check_repeats(*check_benchmark())
    current = hashes()
    if args.seal:
        with MANIFEST.open("xb") as file:
            file.write((json.dumps(current,indent=2,sort_keys=True)+"\n").encode())
    saved = json.loads(MANIFEST.read_bytes())
    require(saved==current,"Archive changed: "+str(sorted(k for k in saved.keys()|current.keys()
                                                        if saved.get(k)!=current.get(k))))
    print(f"Verified {len(current)} file hashes across 127–142.")


if __name__=="__main__":
    main()
