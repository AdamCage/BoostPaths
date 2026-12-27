"""Common-permutation correction of the maximum centered split score."""
import numpy as np

from .direction_kernel import njit
from .search_kernel import null_term
from .symmetric_kernel import _loss


@njit(cache=True)
def spread(values):
    """The nonnegative control variate max(T) - mean(T)."""
    best = values.max()
    return (best-values).mean()


@njit(cache=True)
def correction(groups, g, cells, expected, width, repeats, rng):
    """Keep splits fixed. Shuffle gradient positions independently by parent.

    Each row of cells holds the child ID of every observation for a valid split.
    Only the same shuffled gradient vector is used across the rows of cells.
    """
    k, n = cells.shape
    if k <= 1:
        return 0., 0.
    count = np.zeros(width, np.int32)
    for i in range(n):
        count[groups[i]] += 1
    offsets = np.zeros(width+1, np.int32)
    for j in range(width):
        offsets[j+1] = offsets[j]+count[j]
    loc = np.empty(n, np.int32)
    for i in range(n):
        u = groups[i]
        count[u] -= 1
        loc[offsets[u]+count[u]] = i
    denom = np.full((k,2*width),2.)
    for j in range(k):
        for i in range(n):
            denom[j,cells[j,i]] += 1.
    sums = np.empty(2*width)
    v = np.empty(k)
    mean, ss = 0., 0.
    perm = g.copy()
    for b in range(repeats):
        # Fisher-Yates on each disjoint interval. Re-shuffling a uniform orbit
        # element with fresh random draws is uniform conditionally on the past.
        for u in range(width):
            start = offsets[u]
            for i in range(offsets[u+1]-1,start,-1):
                p = loc[i]
                q = loc[rng.integers(start,i+1)]
                perm[p],perm[q] = perm[q],perm[p]
        for j in range(k):
            sums.fill(0.)
            for i in range(n):
                sums[cells[j,i]] += perm[i]
            score = 0.
            for c in range(2*width):
                score += sums[c]**2/denom[j,c]
            v[j] = score-expected[j]
        difference = spread(v)-mean
        mean += difference/(b+1.)
        ss += difference*(spread(v)-mean)
    return mean, np.sqrt(max(0.,ss)/(repeats*(repeats-1)))


@njit(cache=True)
def split(xt, sizes, gaps, draw, g, ids, width, mode, repeats, rng, assigned, trace):
    n = len(g)
    parent = np.zeros(width,np.int32)
    total = np.zeros(width)
    sq = np.zeros(width)
    for i in range(n):
        u = ids[i]
        parent[u] += 1
        total[u] += g[i]
        sq[u] += g[i]*g[i]
    occupied = np.count_nonzero(parent)
    children = np.empty((len(draw),n), np.int32)
    expected = np.empty(len(draw))
    sums = np.empty(width*2)
    counts = np.empty(width*2,np.int32)
    best, winner, valid, col, cut = -np.inf, -1, 0, -1, 0.
    for j in range(len(draw)):
        c = draw[j,0]
        if sizes[c] == 0:
            continue
        threshold = gaps[c,(draw[j,1]*sizes[c])//1073741824]
        sums.fill(0.)
        counts.fill(0)
        for i in range(n):
            u = ids[i]+width*int(xt[c,i]>threshold)
            children[valid,i] = u
            counts[u] += 1
            sums[u] += g[i]
        if np.count_nonzero(counts) <= occupied:
            continue
        score, null = 0., 0.
        for u in range(width*2):
            if counts[u]:
                a = u%width
                term = null_term(parent[a],total[a],sq[a],counts[u])
                score += sums[u]**2/(counts[u]+2.)
                score -= term
                null += term
        expected[valid] = null
        if score > best+1.e-12:
            best, winner, col, cut = score, valid, c, threshold
        valid += 1
    if not valid:
        return -1, 0., 0.
    bias, se = 0., 0.
    if mode == 2:
        bias,se = correction(ids,g,children[:valid],expected[:valid],width,repeats,rng)
    if mode == 0:
        alpha = 1.
    elif mode == 3:
        alpha = assigned
    else:
        alpha = max(0., 1.-bias/best) if best>1.e-12 else 0.
    trace[0],trace[1],trace[2],trace[3],trace[4] = best,bias,alpha,valid,se
    ids[:] = children[winner]
    return col, cut, alpha


@njit(cache=True)
def blend(ids, grad, hess, width, prev, alpha):
    g = np.zeros(width)
    h = np.ones(width)
    for i in range(len(ids)):
        g[ids[i]] += grad[i]
        h[ids[i]] += hess[i]
    result = -g/h
    if width>1:
        for i in range(width):
            result[i] = alpha*result[i]+(1.-alpha)*prev[i%(width//2)]
    return result


@njit(cache=True)
def train(xt,sizes,gaps,y,draws,init,mode,repeats,rng,assigned):
    rounds, depth = draws.shape[:2]
    splits = np.full((rounds,depth),-1,np.int32)
    cuts = np.zeros((rounds,depth))
    values = np.zeros((rounds,1<<depth))
    stats = np.zeros((rounds,5))
    attempts = np.zeros((rounds,depth),np.int32)
    trace = np.zeros((rounds,depth,5))
    z = np.full(len(y),init)
    ids = np.empty(len(y),np.int32)
    g,h = np.empty(len(y)),np.empty(len(y))
    old = _loss(z,y)
    active = np.count_nonzero(sizes)
    for t in range(rounds):
        for i in range(len(y)):
            p = 1./(1.+np.exp(-z[i]))
            g[i] = p-y[i]
            h[i] = p*(1.-p)
        ids.fill(0)
        width = 1
        w = blend(ids,g,h,width,np.zeros(1),1.)
        for d in range(depth):
            if not active:
                break
            attempts[t,d] = draws.shape[2]
            col,cut,alpha = split(xt,sizes,gaps,draws[t,d],g,ids,width,mode,repeats,
                                  rng,assigned[t,d],trace[t,d])
            if col < 0:
                break
            splits[t,d],cuts[t,d] = col,cut
            width *= 2
            w = blend(ids,g,h,width,w,alpha)
        delta = w[ids]
        eta = .04
        for b in range(41):
            trial = z+eta*delta
            loss = _loss(trial,y)
            if np.isfinite(loss) and loss<=old+1.e-14:
                break
            if b==40:
                raise ValueError("Descent check failed")
            eta *= .5
        z,old = trial,loss
        values[t,:width] = eta*w
        stats[t,0] = eta*np.sqrt(np.mean(delta**2))
        stats[t,1],stats[t,2],stats[t,3],stats[t,4] = eta,loss,b,width
    return splits,cuts,values,stats,attempts,trace
