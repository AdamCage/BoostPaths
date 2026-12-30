"""Rebuild complete trials, lock validation weights and measure external games."""
from time import process_time_ns
import numpy as np
from math import exp,sqrt,ceil
from boostpaths.canopy_paths.model import _encode
from research.gate252.proof import oracle
from boostpaths.corner_paths.ensemble import combine
from research.guarded247 import audit as previous
from research.gate252 import ledger as l,search,data


def structure(model):
    a = model.levels_
    base = previous.structure(model)
    accepted = a[:,:,9]>0
    proposed = a[:,:,11]>0
    return dict(**base,parents=int(a[:,:,0].sum()),used=int(a[:,:,8].sum()),
                level_count=int((a[:,:,0]>0).sum()),offers=int((a[:,:,9]>0).sum()),
                multiple=int((a[:,:,9]>1).sum()),actual=int(a[:,:,9].sum()),
                levels=data.digest(a[:,:,:11].copy()),best=float(a[:,:,6].sum()),
                selected=float(a[:,:,7].sum()),gain=float(a[:,:,10].sum()),
                scratch=model.workspace_bytes_,proposed=int(proposed.sum()),
                rejected=int((proposed&~accepted).sum()),budget=int(a[:,:,16].sum()),
                spent=float(a[:,:,17].sum()),candidates=int(a[:,:,20].sum()),
                changed=int(a[:,:,20][accepted].sum()) if model.mode in ("cycle","one","clip") else 0,
                nominal=float(a[:,:,12].sum()),worst=float(a[:,:,13].sum()),
                realized=float(a[:,:,14].sum()),trace=data.digest(a),
                protected=float((a[:,:,13]-model.fee_-a[:,:,6])[accepted].sum()),
                clips=int((accepted&(a[:,:,20]>0)).sum()))


def certificate(model,train):
    """Independently replay the first tree, including rejected nominations."""
    x = _encode(train[0],model.thresholds_)
    y = train[1]
    p = float(y.mean())
    h = p*(1-p)+model.stabilizer_
    rows = {0:np.arange(len(y))}
    games = []
    for layer,v in enumerate(model.levels_[0]):
        l.require(len(rows)==v[0],"Active parents")
        if not rows:
            break
        a,t,b,u,mask = map(int,v[1:6])
        trial = int(v[11])
        children,tables,parents = {},[],[]
        scale = 0.
        for node,ix in rows.items():
            n = len(ix)
            left = (x[ix,a]>t).astype(int)*2
            if trial:
                partner,cut = map(int,v[21:23])
                cell = left+(x[ix,partner]>cut)
                pos = np.bincount(cell[y[ix]==1],minlength=4)
                size = np.bincount(cell,minlength=4)
                r = ((trial>>cell)&1).astype(bool)
                m = int(r.sum())
                if min(m,n-m)>=model.min_leaf:
                    if size.min():
                        scale += h/(1./size).sum()
                    g = int(y[ix[r]].sum())-m*int(y[ix].sum())/n
                    d = model.l2+h*m*(1.-m/n)
                    neg = size-pos
                    lo = -min(pos[0],pos[3],neg[1],neg[2])
                    hi = min(neg[0],neg[3],pos[1],pos[2])
                    tables.append((g,d,int(lo),int(hi)))
                    parents.append(node)
            rule = model.rules_[0,node]
            if rule[4]<0:
                continue
            l.require(tuple(rule)==(a,t,b,u,mask),"Different deployed cut")
            right = ((mask>>(left+(x[ix,b]>u)))&1).astype(bool)
            for s in (0,1):
                ids = ix[right==s]
                l.require(len(ids)>=model.min_leaf,"Child mass")
                if len(ids)>=2*model.min_leaf:
                    children[2*node+1+s] = ids
        rows = children
        if not trial:
            continue
        k = {1:1,2:-1,4:-1,8:1,6:-2}[trial]
        budget = int(v[16])
        l.require(abs(v[15]-scale)<1.e-7 and (ceil(sqrt(scale))==budget
                  or min(abs(sqrt(scale)-q) for q in (budget-1,budget))<1.e-8),"Radius")
        obj,jumps = oracle(tables,k,budget)
        error = max(abs(obj[name]-v[i]) for name,i in
                    (("nominal",12),("worst",13),("clean",14),("spent",17)))
        jump_error = 0.
        if mask!=12:
            for node,q in zip(parents,jumps,strict=True):
                a0,b0 = model.values_[0,2*node+1:2*node+3]
                jump_error = max(jump_error,abs((b0-a0)/model.learning_rate-q))
        l.require(error<=1.e-7*(1.+obj["nominal"]) and jump_error<1.e-7,"First tree replay")
        games.append(dict(**obj,layer=layer,parents=len(tables),k=k,budget=budget,
                          threshold=float(v[6]+model.fee_),accepted=mask!=12,
                          jump_error=float(jump_error),score_error=float(error)))
    return games


def evaluate(key,grid,info,expected,assignment):
    t,j,m = key
    train,valid = (data.part(t,j,z,info) for z in range(2))
    clocks = dict(train=[],predict=[],explain=[])
    models,native = [],[]
    for ix,p in enumerate(grid):
        path,clf,n,raw,elapsed = search.path(m,p,train,valid,l.CAP)
        l.require(path==expected["paths"][ix],"Different validation prefix")
        clocks["train"].append(elapsed)
        models.append(clf)
        native.append(n)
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
        if m=="cycle" and ix==0:
            record["games"] = certificate(clf,train)
        scores.append(record)
    by_rule = {}
    for a,w in assignment["choices"][m].items():
        f = combine(predictions,w)
        base = combine(np.moveaxis(bases,-1,0),w)
        values = combine(np.moveaxis(phi,-1,0),w)
        err = sum(e*x for e,x in zip(errors,w))
        game = previous.explanation(t,base,values,f,design,err)
        by_rule[a] = dict(weights=w,score=previous.score(response,f),display=game)
    # Loss under alternative timings, never used to change the deployment policy.
    clockscores = {r:{a:previous.score(response,combine(predictions,assignment[r]["choices"][m][a]))["loss"]
                         for a in ("mean","best")} for r in ("earlier","later")} if m in l.CORE else {}
    return dict(key=list(key),entries=scores,results=by_rule,timing=clockscores,clock=[clocks])
