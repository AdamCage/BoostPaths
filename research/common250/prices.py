"""Independent first-tree audit. No test or validation labels enter the price sweep."""
import numpy as np
from boostpaths.canopy_paths.model import _encode
from boostpaths.common_paths.path import frontier,at_price
from boostpaths.common_paths.kernel import MASKS
from research.common250 import ledger as l


def regions(rows,tree,minimum,depth):
    active = {0:np.arange(len(rows))}
    for _ in range(depth):
        children = {}
        for node,idx in active.items():
            a,t,b,u,mask = tree[node]
            if mask<0:
                continue
            key = 2*(rows[idx,a]>t)+(rows[idx,b]>u)
            flag = (mask>>key)&1
            for side in range(2):
                use = idx[flag==side]
                if len(use)>=2*minimum:
                    children[2*node+1+side] = use
        active = children
    return list(active.values())


def scores(y,anchor,other,bins,h,minimum,reg):
    """All seven partitions for every partner cut, by counts of positive labels."""
    n = len(y)
    order = bins*anchor.astype(int)+other
    def totals(weights):
        v = np.bincount(order,weights=weights,minlength=2*bins).reshape(2,bins)
        low = np.cumsum(v,axis=1)[:,:-1]
        high = v.sum(axis=1,keepdims=True)-low
        return np.array([low[0],high[0],low[1],high[1],high[0]+low[1],
                         low[1]+high[1],high[0]+high[1]],dtype=float)
    sizes = totals(None)
    good = totals(y)
    gain = np.square(good-(y.sum()/n)*sizes)/(reg+h*sizes*(1.-sizes/n))
    return np.where((sizes>=minimum)&(n-sizes>=minimum),gain,0.).T


def extract(model,x,y):
    # At most sixteen parents. If the frontier died earlier, audit its last live level.
    levels = model.levels_[0]
    depth = min(4,int(np.flatnonzero(levels[:,0]>0)[-1]))
    active,a,t = map(int,levels[depth,:3])
    rows = _encode(x,model.thresholds_)
    parts = regions(rows,model.rules_[0],model.min_leaf,depth)
    l.require(len(parts)==active,"Active parents for price path")
    rate = float(y.mean())
    h = rate*(1.-rate)+model.stabilizer_
    anchor = rows[:,a]>t
    def offers():
        for j,cuts in enumerate(model.thresholds_):
            if j==a or not len(cuts):
                continue
            qq = np.asarray([scores(y[i],anchor[i],rows[i,j],len(cuts)+1,h,
                                   model.min_leaf,model.l2) for i in parts])
            for k in range(len(cuts)):
                yield (j,k),qq[:,k,:]
    axis = float(levels[depth,6])
    path = frontier(axis,model.fee_,offers())
    deployed = float(levels[depth,7])
    l.require(abs(float(at_price(path,model.edit_cost)[0])-deployed)<1.e-7*(1.+abs(deployed)),
              "Histogram score does not match the independent price sweep")
    return dict(depth=depth,parents=active,axis=axis,anchor=[a,t],deployed=deployed,
                edits=int(levels[depth,12]),segments=[
                    dict(start=str(v),score=str(b),edits=k,partner=list(key) if key else None,
                         mask=MASKS[c] if c>=0 else 12) for v,b,k,key,c in path])
