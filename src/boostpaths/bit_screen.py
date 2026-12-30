"""Bounded pilot scan for pure two-, three- and four-column signed interactions."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from .direction_kernel import njit
from .fork_table import dictionary


@lru_cache(maxsize=32)
def subsets(d):
    if not 1 <= d <= 24:
        raise ValueError("Expected 1 to 24 active columns")
    terms = [(*s,*([d]*(4-k))) for k in (2,3,4) for s in combinations(range(d),k)]
    result = np.asarray(terms,np.int32).reshape(-1,4)
    result.flags.writeable = False
    return result


@njit(cache=True)
def _count(v):
    n = 0
    while v:
        v &= v-np.uint64(1)
        n += 1
    return n


@njit(cache=True)
def packed(grid, coords, cols, rows, g, h):
    """Four bits per signed gradient, encoded as sign and three magnitude planes."""
    n = len(rows)
    width = (n+63)//64
    bits = np.zeros((len(cols)+1,width),np.uint64)
    planes = np.zeros((4,width),np.uint64)
    bias = g[rows].sum()/max(h[rows].sum(),1.e-12)
    scale = 1.e-15
    for i in rows:
        scale = max(scale,abs(g[i]-bias*h[i]))
    total,absolute = 0,0
    for j in range(n):
        pos = j//64
        mask = np.uint64(1)<<np.uint64(j%64)
        i = rows[j]
        for c in range(len(cols)):
            col = cols[c]
            if coords[col,grid[col,i]] >= 8:
                bits[c,pos] |= mask
        q = int(round(7.*(g[i]-bias*h[i])/scale))
        total += q
        absolute += abs(q)
        if q<0:
            planes[3,pos] |= mask
        for b in range(3):
            if (abs(q)>>b)&1:
                planes[b,pos] |= mask
    return bits,planes,total,absolute


@njit(cache=True)
def scores(bits, planes, total, absolute, terms, n, ridge):
    """Univariate centered ridge score of every parity in the pilot, bit-exact for q."""
    out = np.empty(len(terms))
    for j in range(len(terms)):
        a,b,c,d = terms[j]
        k,opposite = 0,0
        for r in range(bits.shape[1]):
            sign = bits[a,r]^bits[b,r]^bits[c,r]^bits[d,r]
            k += _count(sign)
            discord = sign^planes[3,r]
            opposite += (_count(discord&planes[0,r])+2*_count(discord&planes[1,r])+
                         4*_count(discord&planes[2,r]))
        dot = (absolute-2*opposite)-total*(1.-2.*k/n)
        out[j] = dot**2/(4.*k*(n-k)/n+ridge)
    return out


def screened(grid,coords,cols,sizes,rows,g,h,seed,ridge,fraction=1.):
    """Substitute ranked interactions in fixed slots. The tree search is unchanged."""
    tests,masks,dims = dictionary(cols,sizes,seed,"surface")
    d = len(cols)
    if d<3 or len(rows)<2 or fraction==0.:
        return tests,masks,dims
    pilots = rows[:min(512,len(rows))]
    terms = subsets(d)
    value = scores(*packed(grid,coords,cols,pilots,g,h),terms,len(pilots),ridge)
    for k in (2,3,4):
        slots = np.flatnonzero(tests[:,0]==k)
        if not len(slots):
            continue
        lo = 0 if k==2 else hi
        hi = lo+(d*(d-1)//2 if k==2 else d*(d-1)*(d-2)//6 if k==3 else len(terms)-lo)
        # Keep the input order as a reproducible tie breaker.
        take = min(len(slots),int(np.ceil(len(slots)*fraction)))
        if take==0:
            continue
        index = np.argpartition(-value[lo:hi],take-1)[:take]+lo
        floor = min(value[index])
        higher = np.flatnonzero(value[lo:hi]>floor)+lo
        tied = np.flatnonzero(value[lo:hi]==floor)[:take-len(higher)]+lo
        ordered = np.r_[higher,tied]
        ranked = ordered[np.argsort(-value[ordered],kind="stable")]
        chosen = []
        for j in ranked:
            s = tuple(map(int,terms[j,:k]))
            chosen.append((sum(1<<p for p in s),cols[list(s)]))
        if take < len(slots):
            used = set(m for m,_ in chosen)
            for slot in slots:
                if masks[slot] not in used:
                    chosen.append((masks[slot],tests[slot,1:k+1].copy()))
                    used.add(masks[slot])
                    if len(chosen)==len(slots):
                        break
        for slot,(mask,columns) in zip(slots,chosen,strict=True):
            tests[slot,1:k+1] = columns
            masks[slot] = mask
    return tests,masks,dims
