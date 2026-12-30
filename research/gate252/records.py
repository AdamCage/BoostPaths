"""Reconstruct choices, reachable budget states and measurement invariants."""
import json
from research.guarded247.records import check_game
from research.gate252 import ledger as l,budget
from research.gate252.ledger import require,finite,digest,integer


def files():
    paths = ["results/252/protocol.json","results/252/validation.jsonl",
             "research/gate252/checks.md","research/horizon244/trees.py",
             "src/boostpaths/capped_paths/joint.py","src/boostpaths/guarded_paths/rank.py",
             *(f"research/guarded247/{f}.py" for f in ("records","audit","groups")),
             *(f"research/gate252/{f}.py" for f in ("run","records","audit","proof"))]
    return {p:l.hash_file(p) for p in paths}


def lock():
    doc,rows = l.verify_search()
    jobs = {t:[budget.plans({m:rows[t,j,m] for m in l.MODES}) for j in l.REPS]
            for t in doc["meta"]}
    return dict(files=files(),jobs=jobs,queries=32),doc,rows


def verify_lock():
    receipt,doc,rows = lock()
    require(l.encode(receipt)==l.LOCK.read_bytes(),"Unexpected assignment")
    return doc,rows


def validate(row,doc,rows,jobs):
    t,j,m = k = tuple(row["key"])
    trial = rows[k]
    info = doc["meta"][t][j]
    fields = len(set(info["groups_x"]))
    count = l.slots(m)
    require(len(row["clock"])==1 and [r["index"] for r in row["entries"]]==list(range(count)),"Trial coverage")
    clock = row["clock"][0]
    require(set(clock)=={"train","predict","explain"} and all(
            len(z)==count and all(integer(v,0,10**16) for v in z) for z in clock.values()),"CPU")
    def score(v):
        require(finite(v["loss"]) and v["loss"]>=0 and finite(v["auc"]) and 0<=v["auc"]<=1 and
                finite(v["brier"]) and 0<=v["brier"]<=1 and digest(v["digest"]),"Prediction scores")
    for item in row["entries"]:
        path = trial["paths"][item["index"]]
        score(item["score"])
        require(item["valid"]==path["digest"] and ("structure" in item)==(m not in l.LIBS),"Prefix or structure")
        if m in l.LIBS:
            continue
        r = item["structure"]
        d = path["params"]["max_depth"]
        limit = (2**d-1)*path["kept"]
        require(digest(r["digest"]) and integer(r["nodes"],0,limit) and
                integer(r["pairs"],0,r["nodes"]) and integer(r["continued"],0,r["pairs"]) and
                integer(r["xor"],0,r["pairs"]),"Topology")
        require(r["used"]==r["nodes"] and r["actual"]==r["pairs"] and
                r["nodes"]<=r["parents"]<=limit and digest(r["levels"])
                and 0<=r["offers"]<=r["level_count"]<=path["kept"]*d
                and 0<=r["multiple"]<=r["offers"]<=r["nodes"]
                and 0<=r["best"] and (m=="clip" or r["best"]<=r["selected"]+1.e-6) and r["scratch"]>0
                and abs(r["gain"]-r["selected"])<1.e-6*(1.+abs(r["gain"])),"Level objective")
        require(digest(r["trace"]) and r["offers"]+r["rejected"]==r["proposed"]<=r["level_count"]
                and 0<=r["rejected"] and 0<=r["changed"]<=r["candidates"]<=r["parents"]
                and 0<=r["clips"]<=r["offers"] and 0<=r["spent"]<=r["budget"]+1.e-6
                and 0<=r["worst"]<=r["realized"]+1.e-6<=r["nominal"]+2.e-6,
                "Saddle diagnostics")
        if m in ("cycle","one","veto"):
            require(r["protected"]>=-1.e-6,"Unprotected adoption")
        else:
            require(r["rejected"]==0,"Unexpected veto")
        if m=="one":
            require(r["budget"]==r["proposed"],"Single cycle")
        if m not in ("cycle","clip","one"):
            require(r["changed"]==0,"Changed nominal jump")
        if m=="cycle" and item["index"]==0:
            verify_games(item["games"],d,r)
        if m=="axis":
            require(r["pairs"]==0 and r["best"]==r["selected"],"Unexpected interaction")
    choices = jobs[t][j]["choices"][m]
    require(row["results"].keys()==choices.keys(),"Rule coverage")
    for a,v in row["results"].items():
        w = choices[a]
        require(w==v["weights"] and all(z>=0 for z in w) and abs(sum(w)-1.)<1.e-10,"Decision")
        score(v["score"])
        check_game(m,v["display"],fields)
        target = sum(z*q["score"]["loss"] for z,q in zip(w,row["entries"]))
        require(v["score"]["loss"]<=target+1.e-10,"External Jensen bound")
        if 1. in w:
            require(v["score"]==row["entries"][w.index(1.)]["score"],"One winner")
    if m not in l.CORE:
        require(not row["timing"],"Control fields")
        return
    require(set(row["timing"])=={"earlier","later"} and all(
            set(d)=={"best","mean"} and all(finite(z) and z>=0 for z in d.values())
            for d in row["timing"].values()),"Clock comparison")


def verify_games(games,d,r):
    require(len(games)<=r["proposed"] and sum(v["accepted"] for v in games)<=r["offers"]
            and [v["layer"] for v in games]==sorted({v["layer"] for v in games}),"Games")
    for v in games:
        slack = 1.e-7*(1.+v["nominal"])
        gap = v["integer"]-v["worst"]
        require(integer(v["layer"],0,d-1) and v["k"] in (1,-1,-2) and
                0<v["parents"]<=2**v["layer"] and 0<=v["spent"]<=v["budget"]+slack and
                0<=v["worst"]<=v["clean"]+slack<=v["nominal"]+2*slack and
                -slack<=gap<=v["bound"]+slack and abs(v["gap"]-gap)<slack and
                0<=v["error"]<=slack and 0<=v["jump_error"]<1.e-7 and
                0<=v["score_error"]<=slack and v["threshold"]<=v["nominal"]+slack
                and (v["worst"]-v["threshold"])*(1 if v["accepted"] else -1)>=-slack,
                "Invalid attack certificate")


def verify():
    doc,rows = verify_lock()
    fits = l.read(l.FITS)
    jobs = json.loads(l.LOCK.read_bytes())["jobs"]
    require(list(fits)==l.keys(doc),"Missing evaluation")
    designs = {}
    for k,row in fits.items():
        validate(row,doc,rows,jobs)
        for item in row["results"].values():
            h = item["display"]["design"]
            require(designs.setdefault(k[:2],h)==h,"Different query or reference")
    return doc,rows,fits
