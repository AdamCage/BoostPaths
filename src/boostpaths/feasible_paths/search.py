"""Optimize cuts on a search sample subject to unlabelled confirmation support."""
import numpy as np

from ..direction_kernel import njit
from ..collision_paths.screen import (_join, _codes, LENGTH, PILOT, WIDTH, ALPHA, parity, verify)
from ..conditional_paths.model import confirm
from .score import attainable, evidence


# Anchor in tenths of the bin grid, collision trials, refinement slots per order.
SINGLE = ((5,160,8),)
MULTI = ((5,80,4),(3,40,2),(7,40,2))


@njit(cache=True)
def newton(n,z):
    """The profiled regularized score in 234, evaluated on integer counts."""
    total,pos = n.sum(),z.sum()
    odd,y = 0,0
    for i in range(len(n)):
        if i in (1,2,4,7,8,11,13,14):
            odd += n[i]
            y += z[i]
    p = pos/total
    return (2.*(y-p*odd))**2/(4.*p*(1.-p)*odd*(total-odd)/total+3.)


@njit(cache=True)
def _rate(n,z,b,contrast):
    if not attainable(b):
        # A move between infeasible grids can open a later coordinate.
        balance = 0.
        for count in b:
            balance += np.log1p(count)
        return -1./(1.+balance)
    if contrast:
        first,second,_ = evidence(n,z)
        return min(first,second)
    return newton(n,z)


@njit(cache=True)
def optimize(grid,sizes,cols,cuts,train,labels,check,contrast,cycles=2):
    """Cuts are the first bin taking the value one. No check labels are passed."""
    k = len(cols)
    dim = 1<<k
    test = cuts.copy()
    n,z,b = np.zeros(dim,np.int64),np.zeros(dim,np.int64),np.zeros(dim,np.int64)
    for i in range(len(train)+len(check)):
        j = train[i] if i<len(train) else check[i-len(train)]
        address = 0
        for r in range(k):
            address = 2*address+int(grid[cols[r],j]>=test[r])
        if i<len(train):
            n[address] += 1
            z[address] += labels[i]
        else:
            b[address] += 1
    best = _rate(n,z,b,contrast)
    probes,feasible = 1,int(best>=0.)
    for _ in range(cycles):
        changed = False
        for r in range(k):
            size = sizes[cols[r]]
            if size<=2:
                continue
            mask = 1<<(k-r-1)
            hist = np.zeros((size,dim,3),np.int64)
            # Original addresses allow a single cumulative pass over cuts.
            left = np.zeros((dim,3),np.int64)
            for i in range(len(train)+len(check)):
                j = train[i] if i<len(train) else check[i-len(train)]
                address = 0
                for u in range(k):
                    address = 2*address+int(u!=r and grid[cols[u],j]>=test[u])
                x = grid[cols[r],j]
                if i<len(train):
                    hist[x,address,0] += 1
                    hist[x,address,1] += labels[i]
                    left[address+mask,0] += 1
                    left[address+mask,1] += labels[i]
                else:
                    hist[x,address,2] += 1
                    left[address+mask,2] += 1
            at = test[r]
            margin = max(1,size//8)
            for t in range(1,size-margin+1):
                for v in range(dim):
                    if v&mask:
                        continue
                    for a in range(3):
                        number = hist[t-1,v,a]
                        left[v,a] += number
                        left[v+mask,a] -= number
                if t<margin or t==test[r]:
                    continue
                value = _rate(left[:,0],left[:,1],left[:,2],contrast)
                probes += 1
                feasible += int(value>=0.)
                if value>best+1.e-10:
                    best,at = value,t
            if at!=test[r]:
                changed = True
                test[r] = at
        if not changed:
            break
    return best,test,probes,feasible


def _list(bits,labels,signatures,pilot):
    keys = _codes(bits[:,signatures].transpose(1,0,2))
    target = _codes(labels[signatures][:,None,:])[:,0]
    def pack(a):
        return np.ascontiguousarray(np.packbits(a,axis=-1)).view(np.uint64)
    packed = np.zeros((len(bits)+1,PILOT//64),np.uint64)
    packed[:-1] = pack(bits[:,pilot])
    return _join(keys,target,packed,pack(labels[pilot]))


def select(grid,sizes,y,seed,mode):
    """One proposal. Only the labels on the search subset A enter the ranking."""
    if mode not in ("repair","contrast","multi"):
        raise ValueError("Invalid search mode")
    rng = np.random.default_rng([seed,234])
    columns = rng.permutation(np.flatnonzero(sizes>1))[:WIDTH]
    n = min(len(y),24576)
    order = rng.permutation(len(y))
    train,check = order[:2*n//3],order[2*n//3:n]
    report = dict(width=len(columns),scores=[0]*3,truncated=[0]*2,fields=[],cuts=[],
                  gain=0.,direction=0,table=[0]*4,tail=1.,passed=False,
                  refined=[0]*3,probes=0,feasible=0,anchor=0,fit_counts=[],fit_successes=[],
                  marginal=0.,interaction=0.,objective=0.)
    labels = y[train].astype(np.int64)
    if len(columns)<2 or n<256 or labels.min()==labels.max():
        return report,check
    w = np.abs(labels-labels.mean())
    w /= w.sum()
    draws = rng.choice(len(labels),size=(160,LENGTH),p=w)
    pilot = rng.choice(len(labels),size=PILOT,p=w)
    offset = 0
    count = np.zeros(5,np.int64)
    probes = feasible = 0
    best = 0.
    for anchor,trials,slots in (MULTI if mode=="multi" else SINGLE):
        initial = np.clip(sizes*anchor//10,1,np.maximum(sizes-1,1))
        bits = grid[np.ix_(columns,train)]>=initial[columns,None]
        terms,scores,num = _list(bits,labels,draws[offset:offset+trials],pilot)
        offset += trials
        count += num
        for i in range(3):
            for term,rank in zip(terms[i,:slots],scores[i,:slots],strict=True):
                if rank<0:
                    break
                report["refined"][i] += 1
                cols = columns[term[:i+2]]
                value,cut,visits,ok = optimize(grid,sizes,cols,initial[cols],train,labels,check,mode!="repair")
                probes += visits
                feasible += ok
                if value>best+1.e-10:
                    winner,threshold,best,origin = cols,cut-1,value,anchor
    report.update(scores=count[:3].tolist(),truncated=count[3:].tolist(),
                  probes=int(probes),feasible=int(feasible))
    if best>0.:
        ids = np.zeros(len(train),np.int64)
        for j,c in zip(winner,threshold,strict=True):
            ids = 2*ids+(grid[j,train]>c)
        d = 1<<len(winner)
        fit = np.bincount(ids,minlength=d)
        pos = np.bincount(ids[labels==1],minlength=d)
        first,second,direction = evidence(fit,pos)
        gain = newton(fit,pos)
        if abs(best-(gain if mode=="repair" else min(first,second)))>1.e-8 or not direction:
            raise ValueError("Inconsistent search objective")
        report.update(fields=winner.tolist(),cuts=threshold.tolist(),direction=int(direction),
                      gain=float(gain),marginal=float(first),interaction=float(second),
                      anchor=origin,fit_counts=fit.tolist(),fit_successes=pos.tolist(),objective=float(best))
    return report,check


def screen(encoded,y,seed,mode):
    """Read B labels once the unique proposal and its direction have been fixed."""
    grid,_,sizes,_ = encoded
    u,check = select(grid,sizes,y,seed,mode)
    if u["fields"]:
        test = parity(grid,np.asarray(u["fields"]),np.asarray(u["cuts"]),check)
        labels = y[check].astype(np.int64)
        p = verify(test,labels,u["direction"])
        b,z,m = int(test.sum()),int(labels[test].sum()),int(labels.sum())
        u.update(table=[z,b-z,m-z,len(check)-b-m+z],tail=p,passed=bool(p<=ALPHA))
    t = confirm(encoded,y,seed,u)
    if u["fields"] and not attainable(np.asarray(t["counts"])):
        raise ValueError("Infeasible candidate")
    return u,t
