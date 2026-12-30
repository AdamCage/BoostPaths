"""Two-level Newton boosting with shared binary predicates and exact leaf games."""
from math import comb
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .contrast_kernel import bin_columns
from .direction_kernel import njit
from .geometry import GeometryBoost, GeometryTree, _supports
from .geometry_kernel import _scalar


@njit(cache=True)
def _ones(x):
    # Vectorizable population count on uint64 words.
    x -= (x >> np.uint64(1)) & np.uint64(0x5555555555555555)
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0f0f0f0f0f0f0f0f)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _four(words, response, size):
    """Scan four-column sign splits for maximum balanced centered label contrast."""
    best = -1.
    chosen = np.zeros(4, np.int64)
    prefix = np.empty_like(response)
    ones = 0.
    for r in range(len(response)):
        ones += _ones(response[r])
    for i in range(len(words)-3):
        for j in range(i+1, len(words)-2):
            for k in range(j+1, len(words)-1):
                for r in range(len(response)):
                    prefix[r] = words[i,r] ^ words[j,r] ^ words[k,r]
                for l in range(k+1, len(words)):
                    count = hit = 0.
                    for r in range(len(response)):
                        b = prefix[r] ^ words[l,r]
                        count += _ones(b)
                        hit += _ones(b & response[r])
                    if min(count, size-count) < .1*size:
                        continue
                    u = hit - ones*(count/size)
                    score = u*u/(count*(size-count))
                    if score > best:
                        best = score
                        chosen[0], chosen[1], chosen[2], chosen[3] = i,j,k,l
    return chosen, best


def _pack(bits):
    # The padding bits are zero, including after any XOR of columns.
    bits = np.pad(bits, ((0,0),(0,(-bits.shape[1])%64)))
    return np.ascontiguousarray(np.packbits(bits, axis=1)).view(np.uint64)


def _guided(z, y, rows, active, rng):
    """Add a strong sign partition and a complementary conditional partition.

    Used only at the intercept. Agreement after flipping the labels in one
    branch is the contrast between the two branch-specific sign effects.
    """
    if len(active) < 8 or len(rows) < 64:
        return []
    cols = active if len(active) <= 100 else np.sort(rng.choice(active,100,replace=False))
    rows = rows[:3072]
    b = z[np.ix_(rows,cols)].T > 0.
    response = y[rows].astype(bool)
    result = []
    for _ in range(2):
        subset, score = _four(_pack(b), _pack(response[None,:])[0], len(rows))
        if score <= 0.:
            break
        result.append(tuple(cols[subset]))
        response ^= np.logical_xor.reduce(b[subset])
        b = np.delete(b, subset, axis=0)
        cols = np.delete(cols, subset)
    return result


def _bank(cuts, active, rng, axis_only, extra):
    """Precompute each scalar map once. The per-round dictionary is a subset."""
    entries = [(1,(j,),(),t) for j, thresholds in enumerate(cuts) for t in thresholds]
    axes = len(entries)
    if not axis_only:
        supports = _supports(active, rng, 512)
        pairs = []
        seen = set()
        for row in supports:
            cols = tuple(row[row >= 0])
            entries.append((5,cols,(),0.))
            seen.add(cols)
            if len(cols)==2:
                pairs.append(cols)
        for cols in extra:
            if cols not in seen:
                entries.append((5,cols,(),0.))
        for cols in pairs:
            s = np.sqrt(.5)
            entries.extend([(2,cols,(s,s),0.), (2,cols,(s,-s),0.),
                            (3,cols,(),.75), (3,cols,(),2.25),
                            (4,cols,(),-.75), (4,cols,(),.75)])
    n = len(entries)
    kind = np.zeros(n, np.int64)
    width = np.zeros(n, np.int64)
    columns = np.full((n,4),-1,np.int64)
    weights = np.zeros((n,4))
    thresholds = np.zeros(n)
    for i,(k,cols,w,t) in enumerate(entries):
        kind[i], width[i], thresholds[i] = k,len(cols),t
        columns[i,:len(cols)] = cols
        weights[i,:len(w)] = w
    guided = [i for i,(k,c,_,_) in enumerate(entries) if k==5 and c in extra]
    return (kind,width,columns,weights,thresholds),axes,guided


@njit(cache=True)
def _code(z, rows, indices, kind, width, cols, weights, cuts):
    out = np.empty((len(indices),len(rows)), np.float32)
    for j,k in enumerate(indices):
        for i,r in enumerate(rows):
            out[j,i] = _scalar(kind[k],z[r],cols[k],weights[k],width[k]) > cuts[k]
    return out


@njit(cache=True)
def _leaders(x, axis, g, h, minimum, penalty, strategy):
    """One proposal per class. Compute joint moments without row-pair matrices."""
    n,m = x.shape
    # Pair cell 11 has the cross moment. The other three follow by subtraction.
    gram_g = (x*g) @ x.T
    gram_h = (x*h) @ x.T
    gram_n = x @ x.T
    gt, ht = float(g.sum()), float(h.sum())
    scores = np.full(5,-np.inf)
    ids = np.full((5,2),-1,np.int64)
    for j in range(n):
        pos = gram_n[j,j]
        if min(pos,m-pos) < minimum:
            continue
        a, b = gram_g[j,j], gram_h[j,j]
        score = a*a/(b+penalty) + (gt-a)**2/(max(0.,ht-b)+penalty)
        family = 0 if axis[j] else 1
        if score > scores[family]:
            scores[family] = score
            ids[family,0] = j
    first = ids[0,0] if scores[0]>=scores[1] else ids[1,0]
    for j in range(n):
        for k in range(j):
            if strategy==1 and k!=first and j!=first:
                continue
            n11 = gram_n[j,k]
            n10, n01 = gram_n[j,j]-n11, gram_n[k,k]-n11
            n00 = m-n11-n10-n01
            if min(n11,n10,n01,n00) < minimum:
                continue
            a = float(gram_g[j,k])
            b, c = gram_g[j,j]-a, gram_g[k,k]-a
            d = gt-a-b-c
            ha = float(gram_h[j,k])
            hb, hc = gram_h[j,j]-ha, gram_h[k,k]-ha
            hd = ht-ha-hb-hc
            ia = 1./(max(0.,ha)+penalty)
            ib = 1./(max(0.,hb)+penalty)
            ic = 1./(max(0.,hc)+penalty)
            idd = 1./(max(0.,hd)+penalty)
            if strategy==2:
                score = (a*ia-b*ib-c*ic+d*idd)**2/(ia+ib+ic+idd)
            else:
                score = a*a*ia + b*b*ib + c*c*ic + d*d*idd
            family = 2+int(not axis[j])+int(not axis[k])
            if score > scores[family]:
                scores[family] = score
                if strategy==1 and k==first:
                    ids[family,0],ids[family,1] = k,j
                else:
                    ids[family,0],ids[family,1] = j,k
    return ids


@njit(cache=True)
def _choose(z, rows, split, g, h, choices, l2, penalty, minimum, guard,
            kind, width, cols, weights, cuts):
    """Compare proposed stumps and paired tests using disjoint rows when possible."""
    winner = -1
    best = -np.inf
    leaves = np.zeros(4)
    for q in range(len(choices)):
        j, k = choices[q]
        if j<0:
            continue
        n = 2 if k<0 else 4
        stats = np.zeros((2,4,3))
        for i,r in enumerate(rows):
            cell = int(_scalar(kind[j],z[r],cols[j],weights[j],width[j]) > cuts[j])
            if k>=0:
                cell = 2*cell+int(_scalar(kind[k],z[r],cols[k],weights[k],width[k]) > cuts[k])
            block = int(i>=split)
            stats[block,cell,0] += g[r]
            stats[block,cell,1] += h[r]
            stats[block,cell,2] += 1
        if min(stats[0,:n,2]) < minimum:
            continue
        hold = int(guard and len(rows)-split>=8)
        ratio = (len(rows)-split)/split if hold else 1.
        score = 0.
        for cell in range(n):
            v = max(-4., min(4.,stats[0,cell,0]/(stats[0,cell,1]+l2)))
            score += v*stats[hold,cell,0]-.5*v*v*(stats[hold,cell,1]+l2*ratio)
        cost = width[j]-1
        if k>=0:
            cost += width[k]+1
        score -= penalty*cost
        if score > best:
            best, winner = score,q
            for cell in range(n):
                num = stats[0,cell,0]+stats[1,cell,0]
                den = stats[0,cell,1]+stats[1,cell,1]+l2
                leaves[cell] = max(-4.,min(4.,num/den))
    return winner, leaves


def _tree(bank, selected, values, rate):
    """Use the exact same predicate representation at fit and prediction."""
    kind = np.zeros(7,np.int64)
    arity = np.zeros(7,np.int64)
    cols = np.full((7,4),-1,np.int64)
    weights = np.zeros((7,4))
    cuts, leaves = np.zeros(7),np.zeros(7)
    tree = GeometryTree(kind,arity,cols,weights,cuts,leaves)
    j,k = selected
    if j<0:
        leaves[0] = rate*values[0]
    else:
        for i, index in enumerate((j,k,k)):
            if index>=0:
                for dest,source in zip(tree.arrays()[:-1],bank,strict=True):
                    dest[i] = source[index]
        if k<0:
            leaves[1:3] = rate*values[:2]
        else:
            leaves[3:] = rate*values
    return tree

class PairedPredicateBoost(GeometryBoost):
    """Fit one or two predicates jointly at each binary boosting step.

    strategy='joint' compares all admissible pairs in a sampled dictionary.
    'greedy' requires the best single predicate in the pair. 'contrast'
    nominates pairs by the curvature-weighted nonadditive component only.
    All variants can keep an ordinary one-split tree. The first screen may
    search four-column supports directly and conditionally via guided=True.
    """

    def __init__(self, *, n_estimators=160, learning_rate=.10, l2=3.,
                 min_leaf=4, strategy="joint", axis_only=False, penalty=.12,
                 guided=True, guard=True, screen=384, width=96,
                 patience=24, random_state=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.l2 = l2
        self.min_leaf = min_leaf
        self.strategy = strategy
        self.axis_only = axis_only
        self.penalty = penalty
        self.guided = guided
        self.guard = guard
        self.screen = screen
        self.width = width
        self.patience = patience
        self.random_state = random_state

    def _check(self):
        for name in ("n_estimators","patience","min_leaf","screen","width"):
            v = getattr(self,name)
            if not isinstance(v, Integral) or isinstance(v,bool) or v<1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width < 4:
            raise ValueError("width must be at least four")
        for name in ("learning_rate","l2","penalty"):
            v = getattr(self,name)
            if not isinstance(v,Real) or isinstance(v,bool) or not np.isfinite(v) or v<0:
                raise ValueError(f"Invalid {name}")
        if self.l2 <= 0 or self.learning_rate <= 0:
            raise ValueError("l2 and learning_rate must be positive")
        for name in ("guided","guard","axis_only"):
            if not isinstance(getattr(self,name),(bool,np.bool_)):
                raise ValueError(f"Invalid {name}")
        return ("joint","greedy","contrast").index(self.strategy)

    def _train(self, x, y, length, flags, valid=None):
        with threadpool_limits(limits=1, user_api="blas"):
            return self._fit_path(x,y,length,flags,valid)

    def _fit_path(self,x,y,length,strategy,valid):
        with np.errstate(over="ignore", invalid="ignore"):
            center = np.median(x,axis=0)
            scale = x.std(axis=0)
        if (not np.isfinite(center).all() or not np.isfinite(scale).all() or
                np.any((scale==0.) & (x.max(axis=0)!=x.min(axis=0)))):
            raise ValueError("Rescale features before fitting")
        scale[scale==0.] = 1.
        z = np.ascontiguousarray((x-center)/scale)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite standardized features")
        _,cuts = bin_columns(z, 16)
        active = np.flatnonzero([len(t) for t in cuts])
        intercept = float(np.log((y.sum()+.5)/((1-y).sum()+.5)))
        logits = np.full(len(y),intercept)
        if valid is not None:
            vx, vy = valid
            vz = np.ascontiguousarray((vx-center)/scale)
            if not np.isfinite(vz).all():
                raise ValueError("Nonfinite standardized validation data")
            vf = np.full(len(vy),intercept)
        rng, draw, scan = map(np.random.default_rng,np.random.SeedSequence(self.random_state).spawn(3))
        m = min(16384,len(y))
        split = int(.7*m)
        size = min(self.screen,split)
        previous = np.empty(0,np.int64)
        trees, losses, best = [], [], 0
        for t in range(length):
            rows = rng.choice(len(y),m,replace=False)
            if t==0:
                exhaustive = comb(len(active),4)<=512
                extra = (_guided(z,y,rows[:split],active,scan)
                         if self.guided and not self.axis_only and not exhaustive else [])
                self.proposals_ = extra
                bank,n_axes,ids = _bank(cuts,active,draw,self.axis_only,extra)
                total = len(bank[0])
                first = np.asarray(ids,np.int64)
                if exhaustive:
                    first = np.flatnonzero(bank[0]==5)
                self.initial_supports_ = np.empty((0,4),np.int64)
                self.initial_pair_ = np.empty((0,4),np.int64)
            p = expit(logits)
            g, h = y-p, np.maximum(1e-6,p*(1-p))
            if total and split>=2*self.min_leaf:
                n_geom = min(total-n_axes,self.width//2)
                n_axis = min(n_axes,self.width-n_geom)
                n_geom = min(total-n_axes,self.width-n_axis)
                axes = draw.choice(n_axes,n_axis,replace=False)
                multi = n_axes+draw.choice(total-n_axes,n_geom,replace=False)
                startup = first if t==0 else first[:0]
                ids = np.unique(np.concatenate((axes,multi,startup,previous)))
                bits = _code(z,rows[:size],ids,*bank)
                minimum = max(1,int(np.ceil(self.min_leaf*size/split)))
                leaders = _leaders(bits,ids<n_axes,g[rows[:size]].astype(np.float32),
                                   h[rows[:size]].astype(np.float32),minimum,
                                   self.l2*size/split,strategy)
                choices = np.where(leaders<0,-1,ids[leaders])
                if t==0:
                    self.initial_supports_ = bank[2][ids[bank[1][ids]==4]]
                    if choices[4,0]>=0:
                        self.initial_pair_ = bank[2][choices[4]]
                if len(previous):
                    choices = np.vstack([choices,[previous[0],previous[-1] if len(previous)==2 else -1]])
                selected,values = _choose(z,rows,split,g,h,choices,float(self.l2),
                                          float(self.penalty),self.min_leaf,self.guard,*bank)
            else:
                selected = -1
            if selected<0:
                pair = (-1,-1)
                values = [np.clip(g[rows].sum()/(h[rows].sum()+self.l2),-4.,4.)]
            else:
                pair = choices[selected]
                previous = pair[pair>=0]
            tree = _tree(bank,pair,values,self.learning_rate)
            trees.append(tree)
            logits += tree.predict_standardized(z)
            if valid is not None:
                vf += tree.predict_standardized(vz)
                losses.append(float(np.mean(np.logaddexp(0.,vf)-vy*vf)))
                if losses[-1] < losses[best]:
                    best = t
                if t-best>=self.patience:
                    break
        return center,scale,intercept,trees,np.asarray(losses)
