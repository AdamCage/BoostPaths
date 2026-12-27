"""Numerics for search-budget experiments. No dependence on validation or test rows."""
import numpy as np

from .direction_kernel import njit
from .symmetric_kernel import _loss


@njit(cache=True)
def budget(energy, parents, active, n, scale):
    """Minimize the frozen-level proxy. energy = ||g||^2, parents = occupied cells."""
    if active == 0:
        return 0
    b = np.sqrt(active)
    miss = b/(1.+b)
    amplitude = scale*np.sqrt(energy/parents)
    rank = min(n, 2*parents)
    best = np.inf
    chosen = 2
    for k in range(2, 17):
        t = np.log(k)
        risk = amplitude*miss**k + .5*np.sqrt(rank+2.*np.sqrt(rank*t)+2.*t)
        if risk < best:
            best, chosen = risk, k
    return chosen


@njit(cache=True)
def null_term(n, total, sq, size):
    """Conditional expectation of a regularized child term under parent permutation."""
    if size == 0:
        return 0.
    mu = total/n
    var = max(0., sq/n - mu*mu)
    expectation = (size*mu)**2
    if n > 1:
        expectation += size*(n-size)*var/(n-1.)
    return expectation/(size+2.)


@njit(cache=True)
def grow(xt, sizes, gaps, draw, g, deviations, active, scale, fixed,
         center, geometry, ids, chosen, cuts, attempts):
    ids.fill(0)
    capacity = 1 << len(cuts)
    sums = np.empty(capacity)
    counts = np.empty(capacity,np.int32)
    parent = np.empty(capacity,np.int32)
    total = np.empty(capacity)
    sq = np.empty(capacity)
    diff = np.empty((capacity,3))
    energy = 0.
    for i in range(len(g)):
        energy += g[i]*g[i]
    width, occupied = 1, 1
    for d in range(len(cuts)):
        if not active:
            break
        k = fixed[d]
        if k == 0:
            k = budget(energy,occupied,active,len(g),scale)
        attempts[d] = k
        if center:
            for j in range(width):
                parent[j], total[j], sq[j] = 0, 0., 0.
            for i in range(len(g)):
                j = ids[i]
                parent[j] += 1
                total[j] += g[i]
                sq[j] += g[i]*g[i]
        best, col, cut, new_used = -np.inf, -1, 0., 0
        for t in range(k):
            c = draw[d,t,0]
            threshold = gaps[c,(draw[d,t,1]*sizes[c])//1073741824]
            for j in range(2*width):
                sums[j], counts[j] = 0., 0
                if geometry:
                    for m in range(3):
                        diff[j,m] = 0.
            for i in range(len(g)):
                j = ids[i]+width*int(xt[c,i]>threshold)
                sums[j] += g[i]
                counts[j] += 1
                if geometry:
                    for m in range(3):
                        diff[j,m] += deviations[m,i]
            used, score = 0, 0.
            for j in range(2*width):
                if not counts[j]:
                    continue
                used += 1
                denom = counts[j]+2.
                score += sums[j]**2/denom
                if center:
                    u = j%width
                    score -= null_term(parent[u], total[u], sq[u], counts[j])
                if geometry:
                    score -= (diff[j,0]**2+diff[j,1]**2+diff[j,2]**2)/(3.*denom)
            if used > occupied and score > best+1.e-12:
                best, col, cut, new_used = score, c, threshold, used
        if col < 0:
            break
        chosen[d], cuts[d] = col, cut
        for i in range(len(g)):
            ids[i] += width*int(xt[col,i]>cut)
        width *= 2
        occupied = new_used
    return width


@njit(cache=True)
def train(xt, sizes, gaps, y, draws, schedule, scale, center, geometry, init):
    """Each ticker starts from a snapshot of *all* members before any member updates."""
    members, rounds, depth = draws.shape[:3]
    splits = np.full((members,rounds,depth),-1,np.int32)
    cuts = np.zeros((members,rounds,depth))
    values = np.zeros((members,rounds,1<<depth))
    stats = np.zeros((members,rounds,5))
    attempts = np.zeros((members,rounds,depth),np.int32)
    active = np.count_nonzero(sizes)
    z = np.full((members,len(y)),init)
    ids = np.empty(len(y),np.int32)
    grad, hess, dev = np.empty_like(z), np.empty_like(z), np.empty_like(z)
    old = np.full(members,_loss(z[0],y))
    for t in range(rounds):
        for i in range(len(y)):
            avg = 0.
            for m in range(members):
                p = 1./(1.+np.exp(-z[m,i]))
                grad[m,i] = p-y[i]
                hess[m,i] = p*(1.-p)
                dev[m,i] = p
                avg += p/members
            for m in range(members):
                dev[m,i] -= avg
        for m in range(members):
            width = grow(xt,sizes,gaps,draws[m,t],grad[m],dev,active,scale,schedule[m,t],
                         center,geometry,ids,splits[m,t],cuts[m,t],attempts[m,t])
            g = np.zeros(width)
            h = np.ones(width)
            for i in range(len(y)):
                g[ids[i]] += grad[m,i]
                h[ids[i]] += hess[m,i]
            w = -g/h
            delta = w[ids]
            rate = .04
            for b in range(41):
                trial = z[m]+rate*delta
                loss = _loss(trial,y)
                if np.isfinite(loss) and loss <= old[m]+1.e-14:
                    break
                if b == 40:
                    raise ValueError("Descent check failed")
                rate *= .5
            z[m] = trial
            old[m] = loss
            values[m,t,:width] = rate*w
            stats[m,t,0] = rate*np.sqrt(np.mean(delta**2))
            stats[m,t,1] = rate
            stats[m,t,2] = loss
            stats[m,t,3] = b
            stats[m,t,4] = width
    return splits, cuts, values, stats, attempts
