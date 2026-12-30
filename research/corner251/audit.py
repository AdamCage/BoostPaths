"""Rebuild complete trials, lock validation weights and measure external games."""
from time import process_time_ns
import numpy as np
from boostpaths.corner_paths.vote import stability
from boostpaths.corner_paths.ensemble import combine
from research.guarded247 import audit as previous
from research.corner251 import ledger as l,search,data


def structure(model):
    a = model.levels_
    base = previous.structure(model)
    return dict(**base,parents=int(a[:,:,0].sum()),used=int(a[:,:,8].sum()),
                level_count=int((a[:,:,0]>0).sum()),offers=int((a[:,:,9]>0).sum()),
                multiple=int((a[:,:,9]>1).sum()),actual=int(a[:,:,9].sum()),
                levels=data.digest(a[:,:,:11].copy()),best=float(a[:,:,6].sum()),
                selected=float(a[:,:,7].sum()),gain=float(a[:,:,10].sum()),
                scratch=model.workspace_bytes_)


def law(v,phi):
    # Uniform primary references stay fixed, the law of perturbing a
    # validation row may change, preserving its conditional mean.
    radii = [stability(v,x) for x in phi[:4,:,:,:len(v.weights)].mean(0)]
    return dict(radii=[d if np.isfinite(d) else None for d in radii],
                nominal=sum(d>0. for d in radii),half=sum(d>.5 for d in radii),
                all=sum(d>1. for d in radii))


def evaluate(key,grid,info,expected,assignment):
    t,j,m = key
    train,valid = (data.part(t,j,z,info) for z in range(2))
    clocks = dict(train=[],predict=[],explain=[])
    models,native,raws,votes = [],[],[],[]
    for ix,p in enumerate(grid):
        path,clf,n,raw,elapsed = search.path(m,p,train,valid,l.CAP)
        l.require(path==expected["paths"][ix],"Different validation prefix")
        clocks["train"].append(elapsed)
        models.append(clf)
        native.append(n)
        raws.append(raw)
        v,report,_ = search.vote_info(valid[1],raws)
        l.require(report==expected["votes"][ix],"Changed intervals before test")
        votes.append(v)
    if m in l.CORE:
        l.require(search.bootstrap(raws,valid[1])[0]==expected["boot"],"Bootstrap replication")
    test,response = data.part(t,j,2,info)
    bases,phi,design,errors,clocks["explain"],_ = previous.games(
        t,m,train[0],test,info["groups_x"],models,native)
    scores,predictions = [],[]
    for ix,clf in enumerate(models):
        start = process_time_ns()
        raw = clf.decision_function(test)
        clocks["predict"].append(process_time_ns()-start)
        predictions.append(raw)
        record = dict(index=ix,valid=expected["paths"][ix]["digest"],score=previous.score(response,raw))
        if m not in l.LIBS:
            record["structure"] = structure(clf)
        scores.append(record)
    by_rule = {}
    diagnostics = {}
    for a,w in assignment["choices"][m].items():
        f = combine(predictions,w)
        base = combine(np.moveaxis(bases,-1,0),w)
        values = combine(np.moveaxis(phi,-1,0),w)
        err = sum(e*x for e,x in zip(errors,w))
        game = previous.explanation(t,base,values,f,design,err)
        by_rule[a] = dict(weights=w,score=previous.score(response,f),display=game)
        if a=="vote":
            diagnostics = law(votes[len(w)-1],phi)
    # Loss under alternative timings, never used to change the deployment policy.
    clockscores = {r:{a:previous.score(response,combine(predictions,assignment[r]["choices"][m][a]))["loss"]
                         for a in ("vote","best")} for r in ("earlier","later")} if m in l.CORE else {}
    return dict(key=list(key),entries=scores,results=by_rule,law=diagnostics,timing=clockscores,clock=[clocks])
