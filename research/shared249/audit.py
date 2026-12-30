"""External predictions and original-field games for every distinct incumbent."""
from time import process_time_ns
import numpy as np
from research.guarded247 import audit as previous
from research.shared249 import ledger as l,search,data


def structure(m,model):
    r = previous.structure(model)
    if m=="joint":
        return r
    a = model.levels_
    offered = a[:,:,9]>0
    return dict(**r,parents=int(a[:,:,0].sum()),used=int(a[:,:,8].sum()),
                level_count=int((a[:,:,0]>0).sum()),mixed=int(((a[:,:,8]>a[:,:,9])&offered).sum()),
                offers=int(offered.sum()),multiple=int((a[:,:,9]>1).sum()),
                actual=int(a[:,:,9].sum()),direct=int(a[:,:,11].sum()),
                first_xor=int((model.rules_[:,0,4]==6).sum()),scratch=model.workspace_bytes_,
                levels=data.digest(a),best=float(a[:,:,6].sum()),selected=float(a[:,:,7].sum()),
                gain=float(a[:,:,10].sum()))


def evaluate(key,grid,info,expected):
    t,j,m = key
    train,valid = (data.part(t,j,z,info) for z in range(2))
    ids = sorted(set(l.incumbent(expected,i+1) for i in range(len(grid))))
    clocks = dict(train=[],predict=[],explain=[])
    models,native = [],[]
    for ix in ids:
        path,clf,n,_,elapsed = search.path(m,grid[ix],train,valid,l.CAP)
        l.require(path==expected["paths"][ix],"Different validation prefix")
        clocks["train"].append(elapsed)
        models.append(clf)
        native.append(n)
    test,response = data.part(t,j,2,info)
    bases,phi,design,errors,clocks["explain"],_ = previous.games(
        t,m,train[0],test,info["groups_x"],models,native)
    scores = []
    for i,ix in enumerate(ids):
        start = process_time_ns()
        raw = models[i].decision_function(test)
        clocks["predict"].append(process_time_ns()-start)
        game = previous.explanation(t,bases[:,i],phi[:,:,:,i],raw,design,errors[i])
        record = dict(index=ix,valid=expected["paths"][ix]["digest"],
                      score=previous.score(response,raw),display=game)
        if m not in l.LIBS:
            record["structure"] = structure(m,models[i])
        scores.append(record)
    return dict(key=list(key),entries=scores,clock=[clocks])
