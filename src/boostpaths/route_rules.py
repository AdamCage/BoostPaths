"""Translate a stored multiway split to exact input-space intervals."""
from dataclasses import dataclass
from itertools import product
from math import inf

import numpy as np

from .fork_kernel import geometry
from .fork_table import ARITY, NAMES


@dataclass(frozen=True)
class Region:
    """One rectangle in the preprocessed numeric inputs, with open lower endpoints."""
    columns: tuple
    lower: tuple
    upper: tuple
    branch: int

    def contains(self, row):
        return all(lo<row[col]<=hi for col,lo,hi in zip(self.columns,self.lower,self.upper,strict=True))

    def describe(self,names=None):
        clauses = []
        for j,lo,hi in zip(self.columns,self.lower,self.upper,strict=True):
            label = f"x[{j}]" if names is None else names[j]
            if lo==-inf and hi==inf:
                continue
            if lo==-inf:
                clauses.append(f"{label} <= {hi}")
            elif hi==inf:
                clauses.append(f"{label} > {lo}")
            else:
                clauses.append(f"{lo} < {label} <= {hi}")
        return " and ".join(clauses) or "always"


def _blocks(values,cuts):
    left = -inf
    for end in np.r_[np.flatnonzero(values[1:]!=values[:-1]),len(values)-1]:
        right = inf if end==len(cuts) else float(cuts[end])
        yield left,right,int(values[end])
        left = right


def regions(model,path,tree,depth,parent):
    """Emit disjoint rectangles covering a single node's decision.

    Arguments are zero-based, matching boostpaths.subtree_trace.trace.
    The rectangles describe only the node, conditional on its ancestors.
    Domain of validity is finite numeric rows supplied to fit/predict.
    """
    if any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or i<0
           for i in (path,tree,depth,parent)):
        raise ValueError("Expected nonnegative integer indices")
    _,cuts,sizes,tables = model.estimators_[path]
    table = tables[tree]
    if depth>=len(table.fanout):
        raise IndexError("Unknown depth")
    width,offset = 1,0
    for n in table.fanout[:depth]:
        offset += width
        width *= int(n)
    if parent>=width:
        raise IndexError("Unknown parent")
    node = table.nodes[offset+parent]
    route = table.routes[offset+parent]
    kind = int(node[0])
    cols = tuple(map(int,node[1:1+ARITY[kind]]))
    if kind==0:
        yield Region((),(),(),0)
        return
    if kind==1:
        j, = cols
        for lo,hi,b in _blocks(route[:sizes[j]],cuts[j]):
            yield Region(cols,(lo,),(hi,),b)
        return
    if kind>=len(NAMES):
        raise ValueError("Unknown predicate")
    step = 8 if kind in (3,4) else 4 if kind==2 else 1
    axes = [_blocks((table.coords[j,:sizes[j]]//step)*step,cuts[j]) for j in cols]
    for box in product(*axes):
        lower,upper,levels = zip(*box,strict=True)
        code = geometry(kind,*levels,*([0]*(4-len(cols))))
        yield Region(cols,lower,upper,int(route[code]))
