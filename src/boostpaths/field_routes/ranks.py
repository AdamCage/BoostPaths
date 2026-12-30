"""Fit per-step nominal orders and pull their routes back to physical bins."""
import numpy as np
from scipy.special import expit
from ..direction_kernel import njit
from ..ranked_routes import make
from ..route_alignment import align


@njit(cache=True)
def ordered(grid,sizes,cols,nominal,rows,g,h,ridge):
    """Rank levels by a ridge Newton fit, returning old-bin -> rank permutations."""
    width = grid.shape[0]
    result = grid.copy()
    order = np.zeros((width,int(sizes.max())),np.uint8)
    for c in cols:
        if not nominal[c]:
            continue
        n = sizes[c]
        grad,mass = np.zeros(n),np.zeros(n)
        for i in rows:
            v = grid[c,i]
            grad[v] += g[i]
            mass[v] += h[i]
        index = np.argsort(grad/(mass+ridge))
        for j in range(n):
            order[c,index[j]] = j
        for i in range(grid.shape[1]):
            result[c,i] = order[c,grid[c,i]]
    return result,order


def pullback(tree,sizes,nominal,order):
    """Restore both lookup types. Prediction evaluates the original compressed matrix."""
    changed = False
    for j in tree.fields:
        if not nominal[j]:
            continue
        n = sizes[j]
        ix = order[j,:n]
        axis = (tree.nodes[:,0]==1)&(tree.nodes[:,1]==j)
        tree.routes[axis,:n] = tree.routes[axis,:n][:,ix]
        if (tree.nodes[:,0]>1).any():
            if not changed:
                tree.coords = tree.coords.copy()
                changed = True
            tree.coords[j,:n] = tree.coords[j,ix]
    return tree


def path(grid,sizes,coords,y,seed,length,params,model,valid,rule,nominal,policy):
    """A is the routing sample. The complementary B is used only for the separate policy."""
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y),bias)
    if valid is not None:
        z,target = valid
        vf = np.full(len(target),bias)
    active = np.flatnonzero(sizes>1)
    width = min(24,max(min(6,len(active)),int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed,189])
    rows = np.arange(len(y))
    size = min(model.sample,len(y)//2)
    losses,trees,best = [],[],0
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        idx = draw.permutation(len(y))[:2*size]
        a,b = idx[:size],idx[size:]
        ranked,lookup = ordered(grid,sizes,cols,nominal,a if policy=="pilot" else b,g,h,params[1])
        fraction = rule.fraction if t%rule.period==0 else 0.
        adapted = align(ranked,sizes,coords,cols,a,g,h,params[1],"refine") if fraction else coords
        table,ids,part = make(ranked,sizes,adapted,f,y,g,h,cols,a,b,rows,[seed,t,165],
                              params,model,fraction)
        pullback(table,sizes,nominal,lookup)
        stats += part
        f += table.values[ids]
        if valid is None:
            trees.append(table)
        else:
            vf += table.predict(z,sizes)
            losses.append(np.mean(np.logaddexp(0.,vf)-target*vf))
            if losses[-1]<losses[best]:
                best = t
            if t-best>=model.patience:
                break
    return bias,trees,np.asarray(losses),stats
