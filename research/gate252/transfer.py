"""Revisit the exposed development panel. Never include these in the new test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from research.gate252 import history,ledger as l
from research.gate252.ledger import require

FILE = l.OUT/"transfer.jsonl"


def inputs():
    for s in history.COUNTS:
        doc,rows,fits = [history._read(s,f) for f in history.FILES]
        for t,items in doc["meta"].items():
            for j,info in enumerate(items):
                old = {}
                for m in ("shared","common"):
                    k = t,j,m
                    v = rows[k]["paths"][0]
                    e = fits[k]["entries"][0]
                    old[m] = dict(valid=v["digest"],curve=v["hash"],kept=v["kept"],
                                  tree=e["structure"]["digest"],test=e["score"]["digest"])
                yield (s,t,j),info,old


def verify():
    saved = l.read(FILE)
    expected = []
    for key,info,old in inputs():
        expected.append(key)
        item = saved[key]
        require(item["old"]==old,"Didn't reproduce development records")
        z = item["cycle"]
        m = z["score"]
        s = z["structure"]
        g = z["display"]
        p = len(set(info["groups_x"]))
        require(all(l.digest(v) for v in (z["valid"],z["curve"],m["digest"],s["digest"],
                                          g["design"],g["digest"],g["top"])) and
                0<=m["auc"]<=1 and 0<=m["brier"]<=1 and l.finite(m["loss"]) and m["loss"]>=0.
                and 0<=s["continued"]<=s["pairs"]<=s["nodes"]<=255*z["kept"] and
                0<=s["xor"]<=s["pairs"] and 1<=z["kept"]<=l.CAP and
                0<=g["error"]<1.e-7 and 0<=g["free10"]<=g["fixed10"]<=32
                and 32<=g["size"]<=32*p and 0<=z["used"]<=z["offers"]<=8*z["kept"],
                "Invalid transfer audit")
    require(list(saved)==expected and len(saved)==234,"Panel")
    return saved


def rebuild(args):
    from research.shared249 import data as a
    from research.common250 import data as b
    from research.corner251 import data as c
    from boostpaths.cycle_paths import CycleBoost
    from research.guarded247 import audit
    key,info,old = args
    s,t,j = key
    data = {249:a,250:b,251:c}[s]
    train,valid,test = (data.part(t,j,z,info) for z in range(3))
    rebuilt = {}
    for mode in ("axis","common","cycle"):
        clf = CycleBoost(mode=mode).fit(*train,eval_set=valid)
        f = clf.decision_function(test[0])
        stat = audit.structure(clf)
        metrics = dict(valid=data.digest(clf.decision_function(valid[0])),
                       curve=l.path_hash(clf.validation_curve_.tolist()),kept=clf.n_estimators_)
        if mode!="cycle":
            m = "shared" if mode=="axis" else "common"
            rebuilt[m] = dict(**metrics,test=data.digest(f),tree=stat["digest"])
            require(rebuilt[m]==old[m],"Development control mismatch "+str((key,m)))
    base,phi,design,errors,_,_ = audit.games(t,mode,train[0],test[0],info["groups_x"],[clf],[clf])
    game = audit.explanation(t,base[...,0],phi[...,0],f,design,errors[0])
    a = clf.levels_
    print("Transfer",*key,flush=True)
    return dict(key=list(key),old=rebuilt,cycle=dict(**metrics,score=audit.score(test[1],f),
                structure=stat,display=game,offers=int((a[:,:,11]>0).sum()),used=int((a[:,:,9]>0).sum())))


def build(workers,replay):
    from research.gate252 import search
    search.check()
    require(FILE.exists()==replay,"Output exists or missing replay source")
    search.init()
    with ProcessPoolExecutor(max_workers=workers,initializer=search.init) as pool:
        out = list(pool.map(rebuild,inputs()))
    payload = b"".join(l.encode(row) for row in out)
    search.check()
    if replay:
        require(payload==FILE.read_bytes(),"Transfer replay")
    else:
        l.save(FILE,payload)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--build",action="store_true")
    group.add_argument("--replay",action="store_true")
    p.add_argument("--workers",type=int,default=8)
    a = p.parse_args()
    if a.build or a.replay:
        build(a.workers,a.replay)
    print("Checked",len(verify()),"development triples")
