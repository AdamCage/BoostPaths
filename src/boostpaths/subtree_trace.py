"""Audit one prediction through the fitted routing tables, including idle addresses."""
from dataclasses import dataclass

import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from . import fork_kernel
from .fork_table import ARITY, NAMES
from .partition_table import _encode


@dataclass(frozen=True)
class Decision:
    depth: int
    parent: int
    family: str
    columns: tuple
    bins: tuple
    coordinates: tuple
    code: int
    branch: int
    arity: int


@dataclass(frozen=True)
class TreeTrace:
    path: int
    tree: int
    weight: float
    address: int
    increment: float
    decisions: tuple

    @property
    def contribution(self):
        return self.weight*self.increment

    @property
    def continues(self):
        active = [d for d in self.decisions if d.family != "idle"]
        return any(len(d.columns) > 1 for d in active[:-1])


def trace(model, row):
    """Return weighted bias and traces of all trees for one 1D input row.

    Branch indices and encoded column numbers are zero-based. The rule reads
    the observed code in the node's routing table. Contributions here are
    per tree. Use model.explain for the reference-based field game.
    """
    check_is_fitted(model, ("weights_", "estimators_"))
    row = np.asarray(row, dtype=float)
    if row.ndim != 1:
        raise ValueError("Expected one 1D row")
    x = validate_data(model, row[None,:], reset=False, dtype=float, order="C")
    bias, parts = 0., []
    for path, (w, (base, cuts, _, trees)) in enumerate(zip(model.weights_,model.estimators_,strict=True)):
        grid = _encode(x, cuts)
        bias += float(w*base)
        for t, table in enumerate(trees):
            width, offset, parent = 1, 0, 0
            steps = []
            for depth, size in enumerate(table.fanout):
                j = offset+parent
                node = table.nodes[j]
                kind = int(node[0])
                columns = tuple(map(int,node[1:1+ARITY[kind]]))
                bins = tuple(int(grid[k,0]) for k in columns)
                coords = tuple(int(table.coords[k,grid[k,0]]) for k in columns) if kind > 1 else ()
                code = int(fork_kernel.code(grid,table.coords,node,0)) if kind else 0
                branch = int(table.routes[j,code]) if kind else 0
                steps.append(Decision(depth,parent,NAMES[kind],columns,bins,coords,code,branch,int(size)))
                parent = parent*int(size)+branch
                offset += width
                width *= int(size)
            parts.append(TreeTrace(path,t,float(w),parent,float(table.values[parent]),tuple(steps)))
    return bias, tuple(parts)
