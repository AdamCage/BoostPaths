"""Exact average of artificial entry and tail *designs* under level-wise shuffling."""
import numpy as np
from boostpaths.capped_paths import model as z


def tables(rules,values,*,pooled):
    """Shuffle *flags* across internal nodes, not the actual routing decisions.

    Marks at different levels are independent. Along a particular path only
    the marginal fraction at each level matters. A virtual mark after an
    earlier one contributes to the continuation, never to the entry again.
    """
    first = np.zeros_like(values)
    tail = np.zeros_like(values)
    survival = np.ones((len(rules),1))
    start = 0
    while start<rules.shape[1]:
        stop = 2*start+1
        g = rules[:,start:stop,4]
        axis = None if pooled else 1
        n = (g>=0).sum(axis=axis)
        pairs = ((g>=0)&(g!=12)).sum(axis=axis)
        h = np.asarray(pairs/np.maximum(n,1)).reshape(-1,1)
        kids = slice(stop,2*stop+1)
        parents = slice(start,stop)
        jump = values[:,kids]-np.repeat(values[:,parents],2,axis=1)
        jump *= np.repeat(g>=0,2,axis=1)
        first[:,kids] = np.repeat(first[:,parents],2,axis=1)+survival*h*jump
        tail[:,kids] = np.repeat(tail[:,parents],2,axis=1)+(1.-survival)*jump
        survival = survival*(1.-h)
        start = stop
    return first,tail


def evaluate(path,v,y,test,pooled):
    basis = tables(path.rules_,path.values_,pooled=pooled)
    raw = path.decision_function(v)
    x = z.design(raw,path.intercept_,z.basis(path,v,basis))
    b,stats = z.solve(raw,y,x)
    model = z.compile_path(path,b,basis)
    err = float(np.max(np.abs(model.decision_function(v)-(raw+x@b))))
    if err>=1.e-8:
        raise ArithmeticError("Depth-only control mismatch")
    return model.decision_function(test),dict(stats,error=err,theta=b.tolist())
