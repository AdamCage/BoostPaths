"""External predictions, exact field games, fitted gates and frozen-parent price paths."""
from time import process_time_ns
import numpy as np

from research.guarded247 import audit as previous
from research.pooled248 import level,search,ledger as l,data


def structure(m,model):
    r = previous.structure(model)
    if m not in l.NEW:
        return r
    a = model.levels_
    used = a[:,:,8]>0
    chosen = model.rules_[:,:,4]>=0
    return dict(**r,parents=int(a[:,:,0].sum()),shared=int(model.shared_.sum()),
                level_count=int((a[:,:,0]>0).sum()),calls=int(a[:,:,7].sum()),
                multiple=int((a[:,:,8]>1).sum()),levels=data.digest(a,model.shared_),
                covered=int(used.sum()),actual=int((chosen&model.shared_).sum()),
                excess=float(a[:,:,5].sum()),bound=float(a[:,:,6].sum()),
                gain=float(a[:,:,9].sum()),base=float(a[:,:,4].sum()))


def evaluate(key,grid,info,expected):
    t,j,m = key
    train,valid = (data.part(t,j,z,info) for z in range(2))
    r,models,native = search.fit(key,grid,train,valid)
    search.same(r,expected)
    test,response = data.part(t,j,2,info)
    clock = r["clock"][0]
    clock["predict"] = []
    logits = []
    for model in models:
        start = process_time_ns()
        logits.append(model.decision_function(test))
        clock["predict"].append(process_time_ns()-start)
    bases,phi,design,errors,clock["explain"],_ = previous.games(
        t,m,train[0],test,info["groups_x"],models,native)
    scores,display = {},{}
    for rule in l.policies(m):
        raw = search.select(logits,rule,r["best"])
        scores[rule] = previous.score(response,raw)
        base = search.select(np.moveaxis(bases,-1,0),rule,r["best"])
        contributions = search.select(np.moveaxis(phi,-1,0),rule,r["best"])
        display[rule] = previous.explanation(t,base,contributions,raw,design,max(errors))
    out = dict(key=list(key),clock=[clock],valid=r["digest"],components=data.digest(bases,phi),
               scores=scores,display=display,outputs=data.digest(*logits))
    if m not in l.LIBS:
        out["structure"] = [structure(m,model) for model in models]
    if m=="joint":
        out["frontier"] = level.inspect(models[0],train)
    return out
