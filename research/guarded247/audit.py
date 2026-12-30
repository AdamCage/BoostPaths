"""External measurement for fixed trajectories and registered logit mixtures."""
from time import process_time_ns
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from boostpaths.guarded_paths.model import compile_forest
from boostpaths.guarded_paths.pool import characterize
from boostpaths.guarded_paths.rank import Profile
from boostpaths.capped_paths.joint import transfers
from research.external101 import run as match
from research.guarded247 import data, groups, search, ledger as l
from research.guarded247.ledger import require

SLACK = 1.e-10
N = 32
RANK_N = 8


def score(y,f):
    return dict(loss=float(np.mean(np.logaddexp(0.,(1.-2.*y)*f))),
                auc=float(roc_auc_score(y,f)),brier=float(np.square(y-expit(f)).mean()),
                digest=data.digest(f))


def retention(values,base,fraction,fixed):
    """Count queries stable for every allowed reference transfer."""
    q = transfers(4,fraction,base if fixed else None)
    all_games = np.einsum("lr,rnp->lnp",q,values)
    a = all_games[0]
    order = np.argsort(-np.abs(a),axis=1,kind="stable")
    v = np.take_along_axis(all_games,order[None],axis=-1)
    kept = v[:,:,:3]*np.sign(v[:1,:,:3])
    separation = kept.min(axis=-1)-np.abs(v[:,:,3:]).max(axis=-1)
    return int(np.sum(np.all(separation>SLACK,axis=0)))


def explanation(t,base,values,f,design,per_error):
    phi = values[:4].mean(0)
    size,active = match.compactness(phi)
    top = match.triples(phi)
    hits = match.agreement(top,match.triples(values[4:].mean(0)))
    error = max(float(np.max(np.abs(f[None,:N]-base[:,None]-values.sum(axis=2)))),per_error)
    return dict(size=size,active=active,top=data.digest(top),error=error,reserve=hits[0],
                signed=hits[1],design=design,digest=data.digest(base,values),
                fixed05=retention(values,base,.05,True),fixed10=retention(values,base,.1,True),
                free05=retention(values,base,.05,False),free10=retention(values,base,.1,False))


def games(t,m,x,z,mapping,models,native):
    """Component games, timed separately. The same background is used by all paths."""
    sample = z[:N]
    d = match.design(t,x,sample,mapping)
    ref = x[np.r_[d.background,d.reserve]]
    digest = data.digest(sample,ref,np.asarray(mapping,dtype=np.int64))
    bases,parts,errors,times = [],[],[],[]
    for model,n in zip(models,native,strict=True):
        start = process_time_ns()
        reader = (groups.reader(m,n,mapping) if m in l.LIBS else
                  lambda u,r:model.explain(u,reference=r,groups=mapping))
        measurements = [reader(sample,r) for r in ref]
        times.append(process_time_ns()-start)
        base = np.array([b for b,_ in measurements])
        values = np.stack([v for _,v in measurements])
        errors.append(float(max(np.max(np.abs(base-model.decision_function(ref))),
                                np.max(np.abs(base[:,None]+values.sum(2)-
                                              model.decision_function(sample))))))
        bases.append(base)
        parts.append(values)
    return np.stack(bases,axis=-1),np.stack(parts,axis=-1),digest,errors,times,ref


def boundaries(logits,y,trial,phi,bases):
    profile = Profile(logits,y,trial["k"])
    weights = np.array(trial["pools"]["guard"]["weights"])
    require(np.array_equal(profile.center,weights),"Changed guard solution")
    nominal = bases@weights
    results = {}
    for mode in ("original","preserve","free"):
        fixed = mode=="preserve"
        budget = 0. if mode=="original" else .1
        series = []
        for game in phi[:,:RANK_N].transpose(1,0,2,3):
            r = profile.boundary(game,fraction=budget,baseline=nominal if fixed else None,slack=SLACK)
            more = dict(crossing=r.crossing,solved=r.solved,contrasts=r.contrasts)
            if r.weights is None:
                require(r.lower==r.upper==np.inf,"Missing finite crossing")
                series.append(dict(lo=None,hi=None,**more))
                continue
            # Verify physical witness, including an independently relabeled validation set.
            w,q = r.weights,r.references
            require(min(w)>=0 and min(q)>=0 and max(q)<=.25+1.e-12
                    and abs(sum(w)-1.)<1.e-12 and abs(sum(q)-1.)<1.e-12
                    and sum(q[4:])<=budget+1.e-12 and
                    (not fixed or abs(q@nominal-nominal[:4].mean())<1.e-10),"Transfer audit")
            original = game[:4].mean(0)@weights
            chosen = np.argsort(-np.abs(original),kind="stable")[:3]
            i,j = r.inside,r.outside
            require(i in chosen and j not in chosen,"Wrong challenger")
            moved = q@(game@w)
            gap = float((1. if original[i]>=0 else -1.)*moved[i]-r.direction*moved[j]-SLACK)
            cost = characterize(logits,y,w,trial["k"])[1]
            require(abs(cost-r.upper)<1.e-9 and gap<1.e-9 and
                    abs(gap-r.margin)<1.e-9,"Invalid boundary witness")
            series.append(dict(lo=r.lower,hi=r.upper,gap=gap,witness=data.digest(q,w),
                               transfer=float(q[4:].sum()),**more))
        results[mode] = series
    return results


def structure(model):
    mask = model.rules_[:,:,4]
    split = mask>=0
    pair = split&(mask!=12)
    return dict(nodes=int(split.sum()),pairs=int(pair.sum()),xor=int((mask==6).sum()),
                continued=int(np.sum(pair[:,:mask.shape[1]//2]&(split[:,1::2]|split[:,2::2]))),
                digest=data.digest(model.rules_,model.values_,*model.thresholds_))


def evaluate(key,grid,info,expected):
    t,j,m = key
    train,valid = (data.part(t,j,z,info) for z in range(2))
    trial,models,native,f = search.fit(key,grid,train,valid)
    search.same(trial,expected)
    test,response = data.part(t,j,2,info)
    clock = trial["clock"][0]
    clock.update(predict=[],compile=0)
    predictions = []
    for model in models:
        start = process_time_ns()
        predictions.append(model.decision_function(test))
        clock["predict"].append(process_time_ns()-start)
    table = np.column_stack(predictions)
    mapping = info["groups_x"]
    bases,phi,design,errors,clock["explain"],ref = games(t,m,train[0],test,mapping,models,native)
    scores,display = {},{}
    for rule in l.RULES:
        w = np.array(trial["pools"][rule]["weights"])
        raw = search.combine(table,w)
        scores[rule] = score(response,raw)
        if rule in l.DISPLAY:
            display[rule] = explanation(t,bases@w,phi@w,raw,design,max(errors))
    r = dict(key=list(key),clock=[clock],valid=trial["digest"],components=data.digest(bases,phi),
             scores=scores,display=display,outputs=data.digest(table))
    if m not in l.LIBS:
        w = np.array(trial["pools"]["guard"]["weights"])
        start = process_time_ns()
        compiled = compile_forest(models,w)
        clock["compile"] = process_time_ns()-start
        start = process_time_ns()
        direct = compiled.decision_function(test)
        clock["compiled_predict"] = process_time_ns()-start
        r["identity"] = float(np.max(np.abs(search.combine(table,w)-direct)))
        r["topology"] = dict(first=structure(models[0]),guard=structure(compiled))
        start = process_time_ns()
        check = [compiled.explain(test[:N],reference=v,groups=mapping) for v in ref]
        clock["compiled_explain"] = process_time_ns()-start
        r["attribution"] = float(max(np.max(np.abs(bases@w-np.array([b for b,_ in check]))),
                                     np.max(np.abs(phi@w-np.stack([a for _,a in check])))))
    if m=="flat":
        r["joint"] = boundaries(f,valid[1],trial,phi,bases)
    return r
