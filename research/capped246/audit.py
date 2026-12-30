"""Test-set evaluations. Never import these functions in the search."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from boostpaths.capped_paths import model as z
from boostpaths.capped_paths.robust import from_path
from research.capped246 import ledger as l, data, search, depth
from research.horizon244 import panel, trees
from research.canopy243 import run as old


def metrics(y,raw):
    p = expit(raw)
    return dict(loss=float(np.logaddexp(0.,(1.-2.*y)*raw).mean()),
                brier=float(np.square(p-y).mean()),auc=float(roc_auc_score(y,raw)),
                digest=data.digest(raw))


def game(t,m,fitted,native):
    x,_ = data.part(t,0)
    a = data.part(t,2)[0][:32]
    d = old.match.design(t,x,a,np.arange(x.shape[1]))
    refs = x[np.r_[d.background,d.reserve]]
    explain = (trees.prepare(m,native) if m in l.LIBS else
               lambda q,r:fitted.explain(q,reference=r))
    parts = [explain(a,r) for r in refs]
    base = np.array([b for b,_ in parts])
    u = np.stack([s for _,s in parts])
    f = fitted.decision_function(a)
    err = max(float(np.max(np.abs(base-fitted.decision_function(refs)))),
              float(np.max(np.abs(base[:,None]+u.sum(axis=2)-f))))
    l.require(err<(5.e-4 if m=="xgboost" else 1.e-8),"Incorrect attribution")
    phi = u[:4].mean(axis=0)
    size,active = old.match.compactness(phi)
    top = old.match.triples(phi)
    reserve = old.match.agreement(top,old.match.triples(u[4:].mean(axis=0)))
    half = old.match.agreement(old.match.triples(u[:2].mean(axis=0)),
                               old.match.triples(u[2:4].mean(axis=0)))
    free,moving = panel._radii(base,u,False)
    cal,fixed = panel._radii(base,u,True)
    l.require(np.all(free<=cal+1.e-8),"Inconsistent reference radii")
    result = dict(size=size,active=active,top=data.digest(top),half=half[0],
                  reserve=reserve[0],signed=reserve[1],fixed=fixed,moving=moving,
                  digest=data.digest(base,u),design=data.digest(a,refs),error=err)
    return result,(a,refs,u)


def joint(t,fitted,out,sample):
    a,refs,u = sample
    v,y = data.part(t,1)
    # First eight shuffled test inputs. Each uses all eight reference rows.
    p = from_path(fitted,out,v,y,a[:8],refs)
    err = float(np.max(np.abs(p.contributions()-u[:,:8])))
    l.require(err<1.e-8,"Component attribution identity")
    block = dict(error=err,hash=data.digest(p.phi))
    for label,q,fix in (("original",0.,True),("preserve",.1,True),("free",.1,False)):
        checks = p.audit(fraction=q,fixed=fix)
        rows = []
        for i,c in enumerate(checks):
            if c.weights is None:
                l.require(c.lower==c.upper==float("inf"),"Missing boundary")
                rows.append(dict(lower=None,upper=None,solved=c.solved,contrasts=c.contrasts))
                continue
            w = c.weights
            l.require(min(w)>=-1.e-12 and max(w)<=.25+1.e-12 and abs(w.sum()-1.)<1.e-12
                      and w[4:].sum()<=q+1.e-12 and (not fix or
                      abs(w@p.nominal-p.nominal[:4].mean())<1.e-9),"Invalid transfer")
            # Verify the reported crossing on the actual compiled witness.
            other = z.compile_path(fitted,c.correction)
            draw = np.stack([other.explain(a[i:i+1],reference=r)[1][0] for r in refs])
            g = w@draw
            sign = 1 if u[:4,i,c.selected].mean()>=0. else -1
            crossed = float(sign*g[c.selected]-c.direction*g[c.challenger]-1.e-10)
            l.require(crossed<=1.e-8 and abs(crossed-c.gap)<1.e-8,"Counterexample not attained")
            delta = p.raw+p.design@c.correction
            objective = np.logaddexp(0.,(1.-2.*y)*delta).sum()+.5*np.dot(z.PRECISION,c.correction**2)
            center = p.raw+p.design@p.theta
            prior = np.logaddexp(0.,(1.-2.*y)*center).sum()+.5*np.dot(z.PRECISION,p.theta**2)
            l.require(c.lower-1.e-7<=objective-prior<=c.upper+1.e-7,"Invalid calibration distance")
            rows.append(dict(lower=c.lower,upper=c.upper,solved=c.solved,contrasts=c.contrasts,
                             transfer=float(w[4:].sum()),gap=crossed,
                             witness=data.digest(w,c.correction)))
        block[label] = rows
    return block


def topology(fitted):
    kinds = fitted.rules_[:,:,4]
    split = kinds>=0
    pair = split&(kinds!=12)
    covered = np.zeros_like(pair)
    # Each child inherits the history on its unique path.
    start = 1
    while start<kinds.shape[1]:
        left = (start-1)//2
        covered[:,start:2*start+1] = np.repeat((pair|covered)[:,left:start],2,axis=1)
        start = 2*start+1
    return dict(nodes=int(split.sum()),pairs=int(pair.sum()),xor=int(np.sum(kinds==6)),
                first=int((pair&~covered).sum()),below=int((split&covered).sum()),
                continued=int(np.sum(pair[:,:kinds.shape[1]//2]&(split[:,1::2]|split[:,2::2]))),
                digest=data.digest(fitted.rules_,fitted.values_,*fitted.thresholds_))


def evaluate(k,expected,displays):
    t,m,i = k
    r,fitted,native = search.fit(k,expected["params"],data.part(t,0),data.part(t,1))
    search.same(r,expected)
    test,yt = data.part(t,2)
    raw = fitted.decision_function(test)
    raw_global = raw+z.design(raw,r["prior"])@np.asarray(r["cal"]["global"]["theta"])
    scores = dict(raw=metrics(yt,raw),global_cal=metrics(yt,raw_global))
    result = dict(key=list(k),valid=r["digest"],hash=r["hash"],scores=scores,display={})
    if m not in l.LIBS:
        result["tree"] = topology(fitted)
    if m=="flat":
        beta = np.asarray(r["cal"]["relay"]["theta"])
        out = z.compile_path(fitted,beta)
        adjusted = out.decision_function(test)
        scores["relay"] = metrics(yt,adjusted)
        parts = z.basis(fitted,test)
        result["partition"] = data.digest(parts)
        result["part_rms"] = np.sqrt(np.mean(parts*parts,axis=0)).tolist()
        result["identity"] = float(np.max(np.abs(adjusted-(raw+z.design(raw,r["prior"],parts)@beta))))
        l.require(result["identity"]<1.e-8,"Incorrect recompilation")
        if "relay" in displays:
            result["depth"] = {}
            for name in ("local","pooled"):
                adjusted,info = depth.evaluate(fitted,*data.part(t,1),test,pooled=name=="pooled")
                result["depth"][name] = dict(info,**metrics(yt,adjusted))
        # Remove the first pair and/or its tail with the *raw* fitted routing.
        for token,u in (("before",(0,)),("through",(0,1)),("skip",(0,2))):
            scores[token] = metrics(yt,r["prior"]+parts[:,u].sum(axis=1))
    for p in displays:
        if p=="relay":
            rep,sample = game(t,p,out,out)
            result["joint"] = joint(t,fitted,out,sample)
        else:
            rep,_ = game(t,p,fitted,native)
        result["display"][p] = rep
    return result
