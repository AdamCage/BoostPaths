"""Independent, standard-library checks across the search and scoring registers."""
import json
from math import isfinite, inf, log
from string import hexdigits
from research.capped246 import ledger as l
from research.capped246.ledger import require


def digest(s):
    return isinstance(s,str) and len(s)==64 and all(t in hexdigits[:16] for t in s)


def number(n):
    return type(n) in (float,int) and isfinite(n)


def integer(i,lo,hi):
    return type(i) is int and lo<=i<=hi


def signatures():
    files = ("results/246/protocol.json","results/246/search.jsonl",
             *(f"research/capped246/{s}.py" for s in ("audit","run","records","depth")),
             *(f"src/boostpaths/capped_paths/{s}.py" for s in ("certificate","joint","robust")),
             "research/capped246/checks.md","research/horizon244/trees.py",
             "research/horizon244/panel.py","src/boostpaths/horizon_paths/radius.py",
             "src/boostpaths/horizon_paths/dual.py")
    return {f:l.hash_file(f) for f in files}


def search_checks(rows,meta):
    for (t,m,i),r in rows.items():
        n,v,_ = meta[t]["n"]
        pos = meta[t]["positive"][0]
        require(integer(r["rounds"],1,l.CAP) and integer(r["kept"],1,r["rounds"])
                and digest(r["digest"]) and digest(r["hash"]) and
                abs(log(pos/(n-pos))-r["prior"])<1.e-12,"Incorrect trial details")
        require(number(r["checked"]) and r["checked"]>=0 and number(r["best"])
                and all(number(u) for u in r["curve"]),"Non-numeric log loss")
        for a,b in r["cal"].items():
            require(number(b["error"]) and b["error"]>=0 and integer(b["steps"],0,79)
                    and all(number(z) for z in b["theta"]),"Calibration audit")


def queue(book):
    work = {k:[] for k in l.jobs(book)}
    for t,b in book.items():
        for p in (*l.MODES,"relay"):
            s = b["policies"][p]
            i = s["line"][s["choices"]["matched"]-1]["winner"]
            work[t,l.mode(p),i].append(p)
    return work


def lock():
    rows = l.verify_search()
    meta = json.loads(l.PLAN.read_bytes())["meta"]
    search_checks(rows,meta)
    book = l.decisions(rows)
    work = queue(book)
    jobs = [dict(key=list(k),displays=v) for k,v in work.items()]
    return dict(files=signatures(),book=book,jobs=jobs),rows,work,meta


def verify_lock():
    doc,rows,work,meta = lock()
    require(l.encode(doc)==l.LOCK.read_bytes(),"Changed scoring register")
    return doc["book"],rows,work,meta


def check_game(g,t,p,width):
    require(digest(g["top"]) and digest(g["digest"]) and digest(g["design"]),"Attribution hash")
    require(integer(g["size"],32,32*width) and integer(g["active"],0,32)
            and integer(g["half"],0,96) and integer(g["reserve"],0,96)
            and integer(g["signed"],0,g["reserve"]),"Explanation size or agreement")
    require(0<=g["error"]<(5.e-4 if p=="xgboost" else 1.e-8),"Base/score reconstruction")
    for mode in ("fixed","moving"):
        a = g[mode]
        r = a["stable"]
        require(integer(a["vertices"],1,10000) and integer(a["edges"],0,10000000)
                and integer(a["dual_checks"],0,32) and 0<=a["max_dual_error"]<=1.e-8
                and 0<=a["capped"]<=32 and len(r)==7 and all(integer(j,0,32) for j in r)
                and sorted(r,reverse=True)==r,"Radius audit")
    require(all(i<=j for i,j in zip(g["moving"]["stable"],g["fixed"]["stable"]))
            and g["moving"]["capped"]<=g["fixed"]["capped"]+1.e-6,"Nested reference constraints")


def check_joint(j):
    require(digest(j["hash"]) and 0<=j["error"]<1.e-8,"Component attribution")
    for name in ("original","preserve","free"):
        require(len(j[name])==8,"Joint sample")
        for b in j[name]:
            require(type(b["contrasts"]) is int and integer(b["solved"],0,b["contrasts"]),
                    "Joint constraint count")
            if b["lower"] is None:
                require(b["upper"] is None and b["solved"]==0,"Impossible violation")
            else:
                require(number(b["lower"]) and number(b["upper"]) and 0<=b["lower"]<=b["upper"]
                        and digest(b["witness"]) and b["gap"]<1.e-8
                        and 0<=b["transfer"]<=(0 if name=="original" else .1)+1.e-12,
                        "Joint bounds")
    for a,b in (("original","preserve"),("preserve","free")):
        for i,k in zip(j[a],j[b]):
            lo = inf if k["lower"] is None else k["lower"]
            hi = inf if i["upper"] is None else i["upper"]
            require(lo<=hi+1.e-7,"Joint nesting")


def validate(k,r,trial,displays,meta):
    t,m,i = k
    require(r["key"]==list(k) and r["valid"]==trial["digest"] and r["hash"]==trial["hash"],
            "Trial identity")
    require(set(r["display"])==set(displays) and ("joint" in r)==("relay" in displays),
            "Wrong attribution set")
    require(set(r["scores"])==({"raw","global_cal","relay","before","skip","through"}
            if m=="flat" else {"raw","global_cal"}),"Incorrect score coverage")
    for tok,a in r["scores"].items():
        require(number(a["loss"]) and a["loss"]>=0 and number(a["auc"]) and 0<=a["auc"]<=1
                and number(a["brier"]) and 0<=a["brier"]<=1 and digest(a["digest"]),"Metrics")
    require(("tree" in r)==(m not in l.LIBS),"Structure coverage")
    if "tree" in r:
        z = r["tree"]
        nodes = (2**trial["params"]["max_depth"]-1)*trial["kept"]
        require(digest(z["digest"]) and integer(z["nodes"],0,nodes)
                and integer(z["pairs"],0,z["nodes"]) and integer(z["xor"],0,z["pairs"])
                and integer(z["first"],int(z["pairs"]>0),z["pairs"])
                and integer(z["continued"],0,z["pairs"])
                and integer(z["below"],z["pairs"]-z["first"],z["nodes"]-z["first"])
                and z["continued"]<=z["below"] and (m=="flat" or
                z["pairs"]==z["below"]==0),"Invalid topology")
    if m=="flat":
        require(0<=r["identity"]<1.e-8 and digest(r["partition"]) and len(r["part_rms"])==3
                and all(number(a) and a>=0. for a in r["part_rms"]),"Decomposition")
    for p,g in r["display"].items():
        check_game(g,t,p,meta[t]["width"])
    require(("depth" in r)==("relay" in displays),"Depth control coverage")
    if "joint" in r:
        require(set(r["depth"])=={"local","pooled"},"Depth methods")
        for a in r["depth"].values():
            require(0<=a["error"]<1.e-8 and 0<=a["gap"]<5.e-12 and
                    0<=a["cost"]<=a["prior"]+1.e-7 and len(a["theta"])==4
                    and number(a["loss"]) and a["loss"]>=0 and 0<=a["auc"]<=1 and 0<=a["brier"]<=1
                    and digest(a["digest"]),"Depth control scores")
        check_joint(r["joint"])


def verify():
    book,rows,work,meta = verify_lock()
    fits = l.read(l.FITS)
    require(list(fits)==list(work),"Missing incumbent")
    panels = {t:set() for t in l.TASKS}
    for k,r in fits.items():
        validate(k,r,rows[k],work[k],meta)
        panels[k[0]].update(g["design"] for g in r["display"].values())
    require(all(len(s)==1 for s in panels.values()),"Different queries or references")
    return book,rows,fits,meta
