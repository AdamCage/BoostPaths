"""Audit 188–200 with only the Python standard library and local experiment journals."""
from hashlib import sha256
from itertools import product
import json
from math import log, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.confirm143.check_scale import _protocol
from research.confirm143.check_bench import LIBS,_rank,_csv
from research.joint115.verify import RESULTS,archive,require,close,student,table
from research.subtree177.verify import contrast,pooled,weights,checked
from research.suite169 import check as suite

FOLDERS = ("ratio188","transfer189","route190","screen191","hedge192","lock193","wide194","million195",
           "native196","truth197","align198","vary199","real200")
MODULES = ("ratio_kernel","ratio_boost","bit_screen","ranked_routes","route_evidence","route_profiles",
           "route_alignment","aligned_routes","route_rules")
MANIFEST = RESULTS/"200/manifest.json"
FIRST = 143011
MODES = ("gaussian","reuse","held","swap","restricted")
CONTROLS = ("uniform",*LIBS)


def hashes():
    files = {ROOT/f"src/boostpaths/{m}.py" for m in MODULES}
    files.add(RESULTS/"187/manifest.json")
    for n,folder in enumerate(FOLDERS,188):
        files.add(ROOT/f"research/{n}.md")
        files.update(p for p in (ROOT/"research"/folder).iterdir() if p.suffix in (".md",".py"))
        files.update((ROOT/"tests").glob(f"test_*{n}*.py"))
        files.update(p for p in (RESULTS/str(n)).rglob("*") if p!=MANIFEST and
                     p.suffix in (".json",".jsonl",".csv",".html",".gz"))
    result = {}
    for p in sorted(files):
        b = p.read_bytes()
        if p.suffix in (".py",".md",".html",".jsonl"):
            b = b.replace(b"\r\n",b"\n")
        result[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return result


def simulated(tag):
    cfg = _protocol(tag)
    ratio = tag==188
    cases = ("null","offset","xor","deep") if ratio else (0,2,3,4)
    widths = (6,24) if ratio else (12,24)
    modes = ("reuse","held") if ratio else ("random","mixed","ranked")
    require(tuple(cfg["order"])==cases and tuple(cfg["widths"])==widths and
            (cfg["n"],cfg["reps"])==((1024,256) if ratio else (2048,128)), (tag,"protocol"))
    samples = {}
    for r in archive(tag,128):
        k,d = (r["case"],r["d"]) if ratio else (r["degree"],r["width"])
        require(len(r["rows"])==(16 if ratio else 8), (tag,"block"))
        for j,trial in enumerate(r["rows"],r["start"]):
            trial = {x["mode"]:x for x in trial} if ratio else trial
            require(set(trial)==set(modes) and (k,d,j) not in samples, (tag,"paired"))
            if not ratio:
                require(len({x["candidates"] for x in trial.values()})==1 and
                        all(0<=x["chosen"]<=x["found"]<=1 and (k or not x["found"])
                            for x in trial.values()), "190 slots")
            for x in trial.values():
                require(isfinite(x["logz"]) and x["reject"]==int(x["logz"]>=log(20.))
                        and 0<=x.get("root",0)<=1, (tag,"evidence"))
            samples[k,d,j] = trial
    out = []
    for k,d,m in product(cases,widths,modes):
        group = [samples[k,d,j][m] for j in range(cfg["reps"])]
        v = dict(case=k,d=d,mode=m) if ratio else dict(degree=k,width=d,mode=m)
        v.update({field:mean(a[field] for a in group) for field in group[0].keys()-{"mode"}})
        out.append(v)
    _csv(tag,"means","case d mode" if ratio else "degree width mode",out)


def validate(r,key):
    t,s,m = key
    suite._attribution(r,key)
    require((t,s,m)==(r["task"],r["seed"],r["model"]) and len(r["weights"])==6 and
            all(1<=n<=k<=768 for n,k in zip(r["rounds"],r["evaluated"],strict=True))
            and 0<=r["auc"]<=1 and 0<=r["brier"]<=1 and 0<=r["logloss"]<float("inf"),
            (key,"score or settings"))
    require(r["slack"]==max(.0005,1.5/r["n_valid"]),(key,"allowance"))
    for v,w in zip(r["weights"],weights(r["path_losses"],r["slack"]),strict=True):
        close(v,w)
    if m not in LIBS:
        require(abs(r["drift"])<=1.e-10 and len(r["gates"])==6 and
                all(0<=v<=n+1.e-8 and 0<=c<=n and isfinite(z) for n,v,c,z in r["gates"]),
                (key,"gate sequence"))
    elif m=="catboost":
        require(r["stages"]==["search"]*6+["refit"]*6,"CatBoost calls")


def originals():
    rows = {}
    for n,total in ((182,250),(183,1020)):
        for r in archive(n,total):
            if r.get("outer",FIRST)!=FIRST:
                continue
            t,s,m = r["task"],r["seed"],r["model"]
            if m in LIBS:
                rows[t,s,m] = r
            if m=="adaptive" and r["schedule"]=="half":
                rows[t,s,"uniform"] = dict(r,model="uniform",attribution=dict(r["attribution"],method="uniform"))
    for r in archive(185,84):
        if r.get("outer",FIRST)==FIRST:
            rows[r["task"],r["seed"],"uniform"] = r
    require(len(rows)==472,"185 previous fits")
    return rows


def compare(tag,records,models,pairs):
    cfg = _protocol(tag)
    panels = cfg["order"]
    require(panels==_protocol(185)["order"],"source list")
    tasks = panels["field"]+panels["small"]
    points = {}
    for t,m in product(tasks,models):
        seeds = (182011,182014) if t in panels["field"] else (143011,143014)
        pair = [records[t,s,m] for s in seeds]
        for s,r in zip(seeds,pair):
            validate(r,(t,s,m))
            ref = records[t,s,"catboost"]
            require(all(r[k]==ref[k] for k in ("data_hash","split_hash","design_hash","groups_hash",
                    "training_hash","retained","n_valid","n_train","n_test")), (tag,t,s,m,"data"))
        v = suite._pair(*pair)
        del v["predict"],v["explain"]
        v.update(panel="field" if t in panels["field"] else "small",
                 rounds=mean(i for r in pair for i in r["rounds"]))
        if m not in LIBS:
            gates = [g for r in pair for g in r["gates"]]
            total = sum(g[0] for g in gates)
            v.update(retention=sum(g[1] for g in gates)/total if total else None,
                     continued=mean(r["structure"]["continued"] for r in pair))
        points[t,m] = v
    _rank(points,tasks,models)
    _csv(tag,"tasks","task model",list(points.values()))
    means,effects = [],[]
    for name,panel in dict(**panels,all=tasks).items():
        means.extend(pooled([points[t,m] for t in panel],model=m,panel=name) for m in models)
        effects.extend(contrast(points,panel,pairs,name))
    _csv(tag,"means","panel model",means)
    _csv(tag,"effects","panel model metric rival",effects)
    return means


def development():
    rows = originals()
    rows.update(checked(189,590))
    pairs = (("held","reuse"),("held","gaussian"),("held","uniform"),("swap","held"),
             ("restricted","held"),("gaussian","uniform"),*(("held",m) for m in LIBS))
    compare(189,rows,(*MODES,*CONTROLS),pairs)
    scanned = checked(191,236)
    for (t,s,m),r in scanned.items():
        ref = rows[t,s,"held" if m=="scan" else "gaussian"]
        require(all(r[k][i]==ref[k][i] for k in ("evaluated","rounds","path_losses","gates")
                    for i in (0,2,4)), "191 unchanged axis paths")
    rows.update(scanned)
    compare(191,rows,("scan","scan_gaussian","held","gaussian",*CONTROLS),(
        ("scan","held"),("scan_gaussian","gaussian"),("scan","scan_gaussian"),
        ("scan","uniform"),("scan_gaussian","uniform")))
    rows.update(checked(192,236))
    models = ("balanced","shared")
    other = ("uniform","gaussian","held","swap","reuse",*LIBS)
    means = compare(192,rows,(*models,*other),[("balanced","shared"),*product(models,other)])
    vals = {(r["panel"],r["model"]):r for r in means}
    scores = []
    for p,m in product(("field","small"),models):
        a = vals[p,m]
        others = [vals[p,k] for k in LIBS]
        gap = a["logloss"]-min(v["logloss"] for v in others)
        harm = sum(max(0.,max(direction*(a[k]-v[k]) for v in others)-.01)
                   for k,direction in (("top3",-1),("fraction90",1),("mask_win",-1)))
        scores.append(dict(panel=p,model=m,gap=gap,harm=harm,value=gap+.05*harm,selected=False))
    combined = {m:mean(v["value"] for v in scores if v["model"]==m) for m in models}
    chosen = min(combined,key=combined.get)
    scores.extend(dict(panel="mean",model=m,value=combined[m],selected=m==chosen) for m in models)
    _csv(192,"selection","panel model",scores)
    require(_protocol(193)["profile"]==chosen,"193 selected profile")
    return chosen


def scale():
    cfg = _protocol(195)
    design = cfg["data"]
    require(design == _protocol(151)["data"] and cfg["cap"]==48 and
            cfg["order"]==_protocol(193)["models"] and cfg["profile"]=="shared","195 design")
    reports = []
    first = None
    for m,r in zip(cfg["order"],archive(195,5),strict=True):
        validate(r,("mobility",cfg["seed"],m))
        if first is None:
            first = r
        for k in ("data_hash","split_hash","groups_hash","design_hash","groups","features",
                  "n","eligible","training_hash"):
            require(r[k]==first[k],("195",k))
        require(max(r["evaluated"])<=48 and r["n_train"]==r["retained"]>1_000_000 and
                r["n_train"]==design["inner"]+design["valid"] and r["n_test"]==design["test"]
                and r["n_valid"]==design["valid"] and r["n_inner"]==design["inner"],
                (m,"195 size"))
        rss = r["rss"]
        require(0<rss["pre"]<=rss["fit"]<=rss["end"],"195 peak")
        a = r["attribution"]
        reports.append(dict(model=m,**{k:r[k] for k in ("logloss","auc","brier","cpu","predict")},
                            fit_mib=rss["fit"],explain=r["explain"]["seconds"],selected=sum(r["rounds"]),
                            at_cap=r["rounds"].count(48),fraction90=a["size_sum"]/(r["n"]*r["groups"]),
                            error=a["error"]))
    _csv(195,"means","model",reports)


def known_truth():
    cfg = _protocol(197)
    tasks,seeds,models = cfg["order"],cfg["seeds"],cfg["models"]
    require(seeds==list(range(197011,197027)) and models==["shared","random",*LIBS]
            and tasks==["five","four","shift","additive","null"] and
            [cfg[k] for k in ("width","n","valid","test","cap","rows","refs","pairs")]==
            [24,5120,1024,4096,128,32,4,8],"197 protocol")
    points = {}
    for r in archive(197,400):
        k = r["case"],r["seed"],r["model"]
        require(k not in points and len(r["weights"])==len(r["rounds"])==6 and
                min(r["weights"])>=0 and 1<=min(r["rounds"])<=max(r["rounds"])<=128,
                (k,"197 settings"))
        close(sum(r["weights"]),1.)
        close(r["risk"]-r["bayes"],r["excess"])
        if k[2]=="catboost":
            require(r["stages"]==["search"]*6+["refit"]*6,(k,"197 CatBoost stages"))
        if k[0]=="null":
            close(r["bayes"],log(2.))
            close(r["error"],r["off"])
            require(r["noise"]==r["zero"]==0.,(k,"197 null"))
        if k[0]=="additive":
            require(r["noise"]<1.e-12,(k,"197 additive"))
        if k[2] not in LIBS:
            require(r["exact"]+1.e-10>=r["exact_off"] and
                    abs(r["error"]-r["exact"])<=r["approximation"]+1.e-10,(k,"197 exact"))
        ref = points.get((*k[:2],"shared"),r)
        require(all(r[f]==ref[f] for f in ("game","data","noise","zero","bayes")), (k,"197 pairing"))
        points[k] = r
    means = []
    for t,m in product(tasks,models):
        group = [points[t,s,m] for s in seeds]
        fields = [k for k,v in group[0].items() if k!="seed" and type(v) in (float,int)]
        means.append(dict(case=t,model=m,**{f:mean(r[f] for r in group) for f in fields}))
    _csv(197,"means","case model",means)
    effects = []
    for t,f,m in product(tasks,("risk","error"),models[1:]):
        d = [points[t,s,"shared"][f]-points[t,s,m][f] for s in seeds]
        h = stdev(d)*student(15,1-.025/8)/sqrt(16.)
        effects.append(dict(case=t,metric=f,rival=m,delta=mean(d),low=mean(d)-h,high=mean(d)+h,
                            wins=sum(v< -1.e-12 for v in d),losses=sum(v>1.e-12 for v in d)))
    _csv(197,"effects","case metric rival",effects)
    print("197 verified, primary upper bounds below zero:",
          sum(r["high"]<0 for r in effects if r["case"]=="five"),"of 8.")


def transfer():
    cfg = _protocol(200)
    tasks = cfg["order"]
    require(tasks==dict(**_protocol(192)["order"],wide=_protocol(194)["order"]),"200 panels")
    panel = {t:g for g,v in tasks.items() for t in v}
    models = ("aligned","shared",*LIBS)
    require(len(panel)==83 and tuple(cfg["models"])==models,"200 design")
    fields = ("logloss","auc","brier","cpu","fraction90","top3","mask_win")
    points,old,records = {},{},{}
    for tag,n,name in ((192,236,"shared"),(194,240,"evidence")):
        for r in archive(tag,n):
            if r["model"]==name:
                old[r["task"],r["seed"]] = r
        for v in table(tag,"tasks"):
            t,m = v["task"],v["model"]
            if m in (name,*LIBS):
                m = "shared" if m==name else m
                points[t,m] = dict(task=t,panel=panel[t],model=m,modified=None,
                                   **{k:float(v[k]) for k in fields})
    for r in archive(200,166):
        t,s,m = r["task"],r["seed"],r["model"]
        require(m=="aligned" and (t,s) not in records,"200 identity")
        validate(r,(t,s,m))
        ref = old[t,s]
        require(all(r[k]==ref[k] for k in ("data_hash","split_hash","groups_hash","training_hash",
                "design_hash","slack","n_valid","n_train","n_test","retained")),(t,s,"200 pairing"))
        require(all(r[k][i]==ref[k][i] for k in ("path_losses","evaluated","rounds","gates")
                    for i in (0,2,3,4)),(t,s,"200 unchanged paths"))
        require(len(r["aligned"])==6 and all(0<=n<=((r["rounds"][i]+3)//4 if i in (1,5) else 0)
                    for i,n in enumerate(r["aligned"])),"200 modified grids")
        records[t,s] = r
    require(set(records)==set(old),"200 incomplete")
    for t,p in panel.items():
        group = [r for (task,_),r in records.items() if task==t]
        v = suite._pair(*group)
        points[t,"aligned"] = dict(task=t,model="aligned",panel=p,**{k:v[k] for k in fields},
                                   modified=mean(sum(r["aligned"]) for r in group))
    _csv(200,"tasks","task model",list(points.values()))
    means,effects = [],[]
    for p,names in dict(**tasks,all=list(panel)).items():
        means.extend(pooled([points[t,m] for t in names],model=m,panel=p) for m in models)
        effects.extend(contrast(points,names,[("aligned",m) for m in models[1:]],p))
    _csv(200,"means","panel model",means)
    _csv(200,"effects","panel model metric rival",effects)
    print("200 verified 166 fits on 83 known sources, 415 points, 64 contrasts.")


def verify(seal=False):
    from research.wide194 import check,ranking
    from research.native196 import compare as native
    from research.align198 import check as align
    from research.real200 import influence
    digest = hashes()
    if not seal:
        require(digest==json.loads(MANIFEST.read_bytes()),"188–200 manifest")
    simulated(188)
    simulated(190)
    require(development()=="shared","193 selection")
    check.verify()
    ranking.verify()
    scale()
    native.verify()
    known_truth()
    align.verify()
    transfer()
    influence.verify()
    if seal:
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(digest,indent=2,sort_keys=True)+"\n")
    require(digest==hashes()==json.loads(MANIFEST.read_bytes()),"Changed sources or artifacts")
    print(f"188–200 journals, summaries and {len(digest)} hashes verified.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"Expected no arguments or --seal")
    verify(sys.argv[1:]==["--seal"])
