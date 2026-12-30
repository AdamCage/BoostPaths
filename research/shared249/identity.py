"""Reproduce the 54 exposed shared fits from 248 with the streaming implementation."""
from research.pooled248 import records
from research.shared249 import ledger as l
from research.shared249.ledger import require

FILE = l.OUT/"identity.jsonl"


def verify():
    doc,rows,fits = records.verify()
    known = l.read(FILE)
    require(list(known)==[k for k in rows if k[2]=="shared"],"Shared coverage")
    for k,item in known.items():
        v = rows[k]["paths"][0]
        record = fits[k]
        require(item["valid"]==v["digest"] and item["curve"]==v["hash"] and
                item["test"]==record["scores"]["first"]["digest"] and
                item["tree"]==record["structure"][0]["digest"] and item["kept"]==v["kept"],
                "Shared reimplementation mismatch")
    return known


def build():
    from research.pooled248 import data
    from boostpaths.shared_paths import SharedBoost
    from research.guarded247.audit import structure
    doc,rows,_ = records.verify()
    out = []
    for t,j,m in rows:
        if m!="shared":
            continue
        train,valid,test = (data.part(t,j,z,doc["meta"][t][j]) for z in range(3))
        clf = SharedBoost().fit(*train,eval_set=valid)
        out.append(dict(key=[t,j,m],valid=data.digest(clf.decision_function(valid[0])),
                        test=data.digest(clf.decision_function(test[0])),kept=clf.n_estimators_,
                        curve=l.path_hash(clf.validation_curve_.tolist()),tree=structure(clf)["digest"]))
        print("Rebuilt",t,j,flush=True)
    l.OUT.mkdir(parents=True,exist_ok=True)
    l.save(FILE,b"".join(l.encode(r) for r in out))


if __name__=="__main__":
    import sys
    require(sys.argv[1:] in ([],["--replay"]),"Identity arguments")
    if len(sys.argv)>1:
        build()
    print("Verified",len(verify()),"identities")
