"""Verifiable decisions and integrity tests for the locked external panel."""
from research.guarded247.records import check_game
from research.pooled248 import ledger as l
from research.pooled248.ledger import require,finite,digest,integer


def files():
    paths = ["results/248/protocol.json","results/248/validation.jsonl",
             "src/boostpaths/pooled_paths/frontier.py","research/pooled248/checks.md",
             "research/horizon244/trees.py","src/boostpaths/capped_paths/joint.py",
             *(f"research/guarded247/{f}.py" for f in ("records","audit","groups")),
             *(f"research/pooled248/{f}.py" for f in ("run","records","audit","level"))]
    return {p:l.hash_file(p) for p in paths}


def lock():
    doc,rows = l.verify_search()
    jobs = [{k:v[k] for k in ("key","digest","best","decisions")} for v in rows.values()]
    return dict(files=files(),jobs=jobs,queries=32),doc,rows


def verify_lock():
    receipt,doc,rows = lock()
    require(l.encode(receipt)==l.LOCK.read_bytes(),"Unexpected assignment")
    return doc,rows


def check_path(p,info):
    if p is None:
        return
    n = len(p["parents"])
    require(integer(n,2,16) and integer(p["depth"],1,4) and len(set(p["parents"]))==n
            and all(2**p["depth"]-1<=k<2**(p["depth"]+1)-1 for k in p["parents"])
            and digest(p["design"]) and 0<=p["error"]<1.e-6 and 0<=p["reconstruction"]<1.e-6,
            "Frozen regions")
    v = p["price"]
    path = p["path"]
    require(finite(v) and v>0. and [r["price"] for r in p["probes"]]==[0.,.5*v,v,2.*v]
            and 1<=len(path)<=n+1 and path[0]["start"]==0 and path[-1]["count"]==0,
            "Price domain")
    def value(x):
        return max(r["amount"]-x*r["count"] for r in path)
    for r in path+p["probes"]:
        x = r.get("start",r.get("price"))
        keys = r["members"]+r["exceptions"]
        require(finite(r["beta"]) and integer(r["cut"],-1,info["width"]*p["bins"]-1)
                and finite(x) and x>=0. and finite(r["amount"]) and r["amount"]>=-1.e-6
                and len(set(keys))==len(keys) and all(integer(z,0,n-1) for z in keys)
                and r["count"]==len(r["exceptions"]) and
                abs(value(x)-r["amount"]+x*r["count"])<1.e-6,"Envelope witness")
    for a,b in zip(path,path[1:]):
        require(a["start"]<=b["start"]+1.e-8 and a["count"]>b["count"] and
                abs(a["amount"]-b["amount"]-b["start"]*(a["count"]-b["count"]))<1.e-6,
                "Nonmonotone regularization path")
    require(abs(value(v)-p["deployed"])<2.e-6,"Incorrect nominal score")


def validate(row,doc,rows):
    t,j,m = k = tuple(row["key"])
    trial = rows[k]
    info = doc["meta"][t][j]
    fields = len(set(info["groups_x"]))
    require(row["valid"]==trial["digest"] and digest(row["components"]) and
            digest(row["outputs"]) and len(row["clock"])==1,"External identity")
    clock = row["clock"][0]
    require(set(clock)=={"train","predict","explain"} and all(
            len(z)==len(trial["paths"]) and all(integer(v,0,10**16) for v in z)
            for z in clock.values()),"CPU")
    require(set(row["scores"])==set(row["display"])==set(l.policies(m)),"Missing policies")
    seen = {}
    for rule,v in row["scores"].items():
        require(finite(v["loss"]) and v["loss"]>=0 and finite(v["auc"]) and
                0<=v["auc"]<=1 and finite(v["brier"]) and 0<=v["brier"]<=1 and
                digest(v["digest"]),"Prediction scores")
        d = row["display"][rule]
        check_game(m,d,fields)
        if rule!="mean":
            ix = {"first":0,"standard":1,"best":trial["best"]}[rule]
            require(seen.setdefault(ix,(v,d))==(v,d),"Same prefix, different output")
    require(("structure" in row)==(m not in l.LIBS) and ("frontier" in row)==(m=="joint"),
            "Unexpected measurements")
    if "structure" in row:
        for r,path in zip(row["structure"],trial["paths"],strict=True):
            limit = (2**path["params"]["max_depth"]-1)*path["kept"]
            require(digest(r["digest"]) and integer(r["nodes"],0,limit) and
                    integer(r["pairs"],0,r["nodes"]) and integer(r["continued"],0,r["pairs"]) and
                    integer(r["xor"],0,r["pairs"]),"Topology")
            if m in ("shared","pooled","axis","jump"):
                require(r["pairs"]==0,"Unexpected pair")
            if m in l.NEW:
                require(r["shared"]==r["actual"] and integer(r["shared"],0,r["nodes"]-r["pairs"])
                        and r["nodes"]<=r["parents"]<=limit and digest(r["levels"])
                        and 0<=r["multiple"]<=r["covered"]<=r["level_count"] and
                        0<=r["excess"]<=r["bound"]+1.e-6 and
                        abs(r["gain"]-r["excess"]-r["base"])<1.e-6*(1.+abs(r["gain"])),
                        "Shared gain identity")
                if m in ("pooled","shared"):
                    require(r["shared"]==r["nodes"],"Unexpected local rule")
    if m=="joint":
        check_path(row["frontier"],info)


def verify():
    doc,rows = verify_lock()
    fits = l.read(l.FITS)
    require(list(fits)==l.keys(doc),"Missing evaluation")
    designs = {}
    for k,row in fits.items():
        validate(row,doc,rows)
        for d in row["display"].values():
            require(designs.setdefault(k[:2],d["design"])==d["design"],"Different query or reference")
    return doc,rows,fits
