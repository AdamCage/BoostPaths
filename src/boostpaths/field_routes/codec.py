"""One-hot block contraction without using labels, preserving the original field game."""
import numpy as np


def blocks(x,groups):
    """Record the first appearance order using only the internal training fold."""
    parts,seen = [],set()
    for i,j in enumerate(groups):
        if i in seen:
            continue
        cols = np.flatnonzero(groups==j)
        if 2<=len(cols)<=95:
            z = x[:,cols]
            if ((z==0.)|(z==1.)).all() and (z.sum(axis=1)<=1.).all():
                first = np.where(z.any(0),z.argmax(0),len(x))
                parts.append(tuple(map(int,cols[np.argsort(first,kind="stable")])))
                seen.update(cols)
                continue
        parts.append((i,))
    return tuple(parts)


def encode(x,bodies,strict=True):
    """The all-zero state is 0. For column games, multi-hot hybrids also map to 0."""
    z = np.empty((len(x),len(bodies)))
    for j,body in enumerate(bodies):
        if len(body)==1:
            z[:,j] = x[:,body[0]]
        else:
            a = x[:,body]
            count = a.sum(axis=1)
            if not ((a==0.)|(a==1.)).all() or strict and (count>1.).any():
                raise ValueError("Expected mutually exclusive binary columns")
            z[:,j] = np.where(count==1.,1+a.argmax(axis=1),0)
    return z


def contracted(bodies,groups):
    """Group vector on the reduced matrix, or None when a coalition can split a block."""
    result = []
    for body in bodies:
        k = groups[body[0]]
        if any(groups[j]!=k for j in body):
            return None
        result.append(k)
    return np.asarray(result,dtype=np.int64)
