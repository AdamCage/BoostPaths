"""Audit new regimes on the locked validation incumbents."""
from time import process_time_ns
import numpy as np
from research.guarded247 import audit as previous
from research.common250 import ledger as l,search,data,prices


def structure(m,model):
    r = previous.structure(model)
    a = model.levels_
    offered = (a[:,:,5]>0)&(a[:,:,5]!=12)
    fields = ("modified","edits","partner_only","pair_changes")
    stats = {k:int(a[:,:,11+j].sum()) if a.shape[2]==15 else 0 for j,k in enumerate(fields)}
    # Pair offers may resolve to two axis tests, especially when edits are free.
    return dict(**r,**stats,parents=int(a[:,:,0].sum()),used=int(a[:,:,8].sum()),
                level_count=int((a[:,:,0]>0).sum()),mixed=int(((a[:,:,8]>a[:,:,9])&(a[:,:,9]>0)).sum()),
                offers=int(offered.sum()),multiple=int((a[:,:,9]>1).sum()),
                actual=int(a[:,:,9].sum()),changed_levels=int((a[:,:,11]>0).sum()) if a.shape[2]==15 else 0,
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
    if m==l.IF:
        scores = []
        for ix,clf in zip(ids,models):
            start = process_time_ns()
            raw = clf.decision_function(test)
            clocks["predict"].append(process_time_ns()-start)
            scores.append(dict(index=ix,valid=expected["paths"][ix]["digest"],
                               score=previous.score(response,raw)))
        return dict(key=list(key),entries=scores,clock=[clocks])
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
        if m=="template":
            record["price"] = prices.extract(models[i],*train)
        scores.append(record)
    return dict(key=list(key),entries=scores,clock=[clocks])
