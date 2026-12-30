"""A signed join over threshold products, then an independent directional test."""
import numpy as np
from scipy.stats import hypergeom

from ..bit_screen import _count
from ..direction_kernel import njit
from ..route_alignment import refine

LENGTH, TRIALS, WIDTH = 12, 160, 192
PILOT, KEEP, LIMIT = 768, 8, 32
ALPHA = .005


@njit(cache=True)
def _offer(i,j,k,l,degree,packed,y,best,terms,counts):
    """Rank by absolute correlation on a class-balanced sample with replacement."""
    order = degree-2
    counts[order] += 1
    mismatch = 0
    for b in range(len(y)):
        diff = packed[i,b]^packed[j,b]^packed[k,b]^packed[l,b]^y[b]
        mismatch += _count(diff)
    value = abs(64*len(y)-2*mismatch)
    if value<=best[order,-1]:
        return
    at = KEEP
    for a in range(KEEP):
        if best[order,a]<value:
            at = a
            break
        if (terms[order,a,0]==i and terms[order,a,1]==j and terms[order,a,2]==k
                and terms[order,a,3]==l):
            return
    for a in range(KEEP-1,at,-1):
        best[order,a] = best[order,a-1]
        for c in range(4):
            terms[order,a,c] = terms[order,a-1,c]
    terms[order,at,0],terms[order,at,1] = i,j
    terms[order,at,2],terms[order,at,3] = k,l
    best[order,at] = value


@njit(cache=True)
def _join(keys,target,packed,y):
    """Each split into two blocks has one canonical increasing index order.

    keys are already canonicalized modulo bitwise complement. Traverse right
    blocks in reverse lexicographic order, stopping when their first index is
    too small. Bound work even for duplicate or severely skewed columns.
    """
    d = keys.shape[1]
    best = np.full((3,KEEP),-1,np.int64)
    terms = np.full((3,KEEP,4),-1,np.int64)
    counts = np.zeros(5,np.int64)
    for i in range(d):
        for j in range(i+1,d):
            _offer(i,j,d,d,2,packed,y,best,terms,counts)
    slots = 1 << (LENGTH-1)
    singles,pairs = np.empty(slots,np.int64),np.empty(slots,np.int64)
    previous = np.empty(d,np.int64)
    link = np.empty(d*d,np.int64)
    for t in range(len(target)):
        singles[:] = -1
        pairs[:] = -1
        for i in range(d):
            key = keys[t,i]
            previous[i] = singles[key]
            singles[key] = i
            for j in range(i+1,d):
                a = key^keys[t,j]
                link[i*d+j] = pairs[a]
                pairs[a] = i*d+j
        for i in range(d-2):
            for j in range(i+1,d-1):
                key = target[t]^keys[t,i]^keys[t,j]
                k = singles[key]
                seen = 0
                while k>j:
                    if seen>=LIMIT:
                        counts[3] += 1
                        break
                    _offer(i,j,k,d,3,packed,y,best,terms,counts)
                    k = previous[k]
                    seen += 1
                node = pairs[key]
                seen = 0
                while node>=0 and node//d>j:
                    if seen>=LIMIT:
                        counts[4] += 1
                        break
                    _offer(i,j,node//d,node%d,4,packed,y,best,terms,counts)
                    node = link[node]
                    seen += 1
    return terms,best,counts


def _codes(bits):
    # The xor of every row with the first erases a common sign.
    delta = bits[:,:,1:] ^ bits[:,:,:1]
    return np.ascontiguousarray(delta @ (1 << np.arange(LENGTH-1)),dtype=np.int64)


def shortlist(bits,labels,rng):
    """bits is boolean [column,row]. Sampling mass is |y - prevalence|."""
    p = float(labels.mean())
    weight = np.abs(labels-p)
    weight /= weight.sum()
    sample = rng.choice(len(labels),size=(TRIALS,LENGTH),p=weight)
    pilot = rng.choice(len(labels),size=PILOT,p=weight)
    signatures = _codes(bits[:,sample].transpose(1,0,2))
    target = _codes(labels[sample][:,None,:])[:,0]
    def pack(a):
        return np.ascontiguousarray(np.packbits(a,axis=-1)).view(np.uint64)
    packed = np.zeros((len(bits)+1,PILOT//64),np.uint64)
    packed[:-1] = pack(bits[:,pilot])
    return _join(signatures,target,packed,pack(labels[pilot]))


def parity(grid,fields,cuts,rows):
    return np.logical_xor.reduce(grid[np.ix_(fields,rows)]>cuts[:,None],axis=0)


def verify(bits,y,direction):
    """One-sided Fisher tail with orientation fixed on proposal rows."""
    n,m,b = len(y),int(y.sum()),int(bits.sum())
    z = int(y[bits].sum())
    if not direction or min(b,n-b,m,n-m)==0:
        return 1.
    dist = hypergeom(n,m,b)
    return float(dist.sf(z-1) if direction>0 else dist.cdf(z))


def discover(grid,sizes,y,seed,*,local=False):
    """Select one candidate once at the start of an inner or full path.

    No validation observations or labels from other training calls enter
    this search. Only the strongest refined proposal reaches confirmation.
    """
    empty = np.empty(0,np.int64)
    fields = np.flatnonzero(sizes>1)
    rng = np.random.default_rng([seed,234])
    columns = rng.permutation(fields)[:24 if local else WIDTH]
    report = dict(width=len(columns),scores=[0]*3,truncated=[0]*2,fields=[],cuts=[],
                  gain=0.,direction=0,table=[0]*4,tail=1.,passed=False)
    if len(columns)<2 or len(y)<256:
        return empty,empty,report
    rows = rng.permutation(len(y))
    n = min(len(y),24576)
    train,check = rows[:2*n//3],rows[2*n//3:n]
    labels = y[train].astype(np.int64)
    if labels.min()==labels.max():
        return empty,empty,report
    midpoint = sizes[columns]//2
    bits = grid[np.ix_(columns,train)]>=midpoint[:,None]
    terms,values,counts = shortlist(bits,labels,rng)
    report.update(scores=counts[:3].tolist(),truncated=counts[3:].tolist())
    p = float(labels.mean())
    g,h = y-p,np.full(len(y),p*(1.-p))
    best = 0.
    for i in range(3):
        for term,score in zip(terms[i],values[i],strict=True):
            if score<0:
                break
            cols = columns[term[:i+2]]
            value,cut = refine(grid,sizes,cols,train,g,h,sizes[cols]//2,3.,2)
            if value>best+1.e-10:
                winner,threshold,best = cols,cut-1,value
    if best==0.:
        return empty,empty,report
    probe = parity(grid,winner,threshold,train)
    direction = int(np.sign(g[train][probe].sum()-probe.mean()*g[train].sum()))
    test = parity(grid,winner,threshold,check)
    target = y[check].astype(np.int64)
    tail = verify(test,target,direction)
    b,z,m = int(test.sum()),int(target[test].sum()),int(target.sum())
    report.update(fields=winner.tolist(),cuts=threshold.tolist(),gain=float(best),direction=direction,
                  table=[z,b-z,m-z,len(check)-b-m+z],tail=tail,passed=bool(tail<=ALPHA))
    if tail<=ALPHA:
        return winner,threshold,report
    return empty,empty,report
