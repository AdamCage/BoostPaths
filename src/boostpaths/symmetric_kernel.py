"""Numerical kernels for small-data symmetric boosting, all arrays local to fit."""
import numpy as np

from .direction_kernel import njit


@njit(cache=True)
def leaf_values(ids, grad, hess, factor, strength, beta, leaves):
    """Solve (diag(H+beta)+strength*UU')w=-G by a rank-sized Cholesky."""
    r = factor.shape[1] if strength > 0 else 0
    g = np.zeros(leaves)
    a = np.full(leaves, float(beta))
    u = np.zeros((leaves, r))
    for i in range(len(ids)):
        v = ids[i]
        g[v] += grad[i]
        a[v] += hess[i]
        for j in range(r):
            u[v,j] += factor[i,j]
    w = -g/a
    if not r:
        return w
    # (I + lambda U' A^-1 U) q = lambda U' w0
    chol = np.eye(r)
    q = np.zeros(r)
    for v in range(leaves):
        for j in range(r):
            z = strength * u[v,j]
            if z == 0.:
                continue
            q[j] += z * w[v]
            for k in range(j+1):
                chol[j,k] += z * u[v,k]/a[v]
    for j in range(r):
        for k in range(j+1):
            s = chol[j,k]
            for l in range(k):
                s -= chol[j,l]*chol[k,l]
            if j == k:
                if not s > 0:
                    raise ValueError("Nonpositive pivot in leaf solve")
                chol[j,j] = np.sqrt(s)
            else:
                chol[j,k] = s/chol[k,k]
                q[j] -= chol[j,k]*q[k]
        q[j] /= chol[j,j]
    for j in range(r-1,-1,-1):
        for k in range(j+1,r):
            q[j] -= chol[k,j]*q[k]
        q[j] /= chol[j,j]
    for v in range(leaves):
        correction = 0.
        for j in range(r):
            correction += u[v,j]*q[j]
        w[v] -= correction/a[v]
    return w


@njit(cache=True)
def grow_symmetric(xt, grad, columns, thresholds, proposal, attempted, cuts, chosen, ids):
    """Choose one shared split per depth. Only refinements of the partition count."""
    ids.fill(0)
    capacity = 1 << len(cuts)
    sums = np.empty(capacity)
    counts = np.empty(capacity,np.int32)
    width = 1
    occupied = 1
    for level in range(len(cuts)):
        best = -1.
        best_col = -1
        best_cut = 0.
        best_used = 0
        for trial in range(attempted):
            col = proposal[level,trial,0]
            cnt = columns[col]
            if not cnt:
                continue
            # Map an integer in [0,2**30) to a gap in distinct sorted observations.
            threshold = thresholds[col,(proposal[level,trial,1]*cnt)//1073741824]
            for k in range(2*width):
                sums[k], counts[k] = 0., 0
            for i in range(len(grad)):
                leaf = ids[i]+width*int(xt[col,i] > threshold)
                sums[leaf] += grad[i]
                counts[leaf] += 1
            score = 0.
            used = 0
            for k in range(2*width):
                if counts[k]:
                    used += 1
                    score += sums[k]**2/(counts[k]+2.)
            if used > occupied and score > best+1.e-12:
                best = score
                best_col = col
                best_cut = threshold
                best_used = used
        if best_col < 0:
            break
        chosen[level], cuts[level] = best_col,best_cut
        for i in range(len(grad)):
            ids[i] += width*int(xt[best_col,i] > best_cut)
        width *= 2
        occupied = best_used
    return width


@njit(cache=True)
def _loss(z,y):
    total = 0.
    for i in range(len(z)):
        m = z[i] if y[i] == 0. else -z[i]
        total += max(0.,m)+np.log1p(np.exp(-abs(m)))
    return total/len(z)


@njit(cache=True)
def train_path(xt, y, columns, thresholds, proposal, start, eta, beta, init,
               strength, factor, target, newton):
    """Each step may be assigned the RMS of a separate training-only path."""
    rounds, depth, attempted, _ = proposal.shape
    splits = np.full((rounds,depth),-1,np.int32)
    cuts = np.zeros((rounds,depth))
    values = np.zeros((rounds,1<<depth))
    stats = np.zeros((rounds,5))
    z = np.full(len(y),init)
    ids = np.empty(len(y),np.int32)
    grad,hess = np.empty(len(y)),np.empty(len(y))
    old_loss = _loss(z,y)
    for t in range(rounds):
        for i in range(len(y)):
            p = 1./(1.+np.exp(-z[i]))
            grad[i] = p-y[i]
            hess[i] = p*(1.-p) if newton else .25
        leaves = grow_symmetric(xt,grad,columns,thresholds,proposal[t],attempted,
                                cuts[t],splits[t],ids)
        lam = strength if t+1 >= start else 0.
        w = leaf_values(ids,grad,hess,factor,lam,beta,leaves)
        sq = 0.
        for idx in ids:
            sq += w[idx]**2
        rms = np.sqrt(sq/len(ids))
        rate = eta
        if len(target) and t+1>=start:
            rate = target[t]/rms if rms>1.e-15 else 0.
        trials = 0
        delta = w[ids]
        while True:
            update = rate*delta
            trial = z+update
            loss = _loss(trial,y)
            if np.isfinite(loss) and loss<=old_loss+1.e-14:
                break
            if trials>=40:
                raise ValueError("Failed descent check")
            trials += 1
            rate *= .5
        z,old_loss = trial,loss
        values[t,:leaves] = rate*w
        stats[t,0] = rate*rms
        stats[t,1] = rate
        stats[t,2] = loss
        stats[t,3] = trials
        stats[t,4] = leaves
    return splits,cuts,values,stats


@njit(cache=True)
def predict_path(x, init, splits, cuts, values, steps):
    """Evaluate margins for the specified increasing prefix lengths."""
    pred = np.empty((len(x),len(steps)))
    z = np.full(len(x),init)
    ids = np.empty(len(x),np.int32)
    j = 0
    for t in range(steps[-1]):
        ids.fill(0)
        for k in range(splits.shape[1]):
            col = splits[t,k]
            if col < 0:
                break
            cut = cuts[t,k]
            for i in range(len(x)):
                ids[i] += (1<<k)*int(x[i,col]>cut)
        for i in range(len(x)):
            z[i] += values[t,ids[i]]
        if t+1 == steps[j]:
            pred[:,j] = z
            j += 1
    return pred
