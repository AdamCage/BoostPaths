"""Independent exact certificate for the sharp path bound. No fitted inputs."""
from fractions import Fraction as F

Z = ((63,-21,-21,-21),(5,2,0,-7),(13,21,-10,-24),
     (9,-18,11,-2),(14,-5,9,-18),(-1,3,-15,13))
SINGLE = ((3,1,-2,-2),)
BITS = (1,2,4,8,6,12,10)


def bound(parents):
    """Upper bound on the number of maximal affine pieces, for the full five-template search."""
    return 1+4*parents//3-int(parents%6==3)


def distance(left,right):
    x = (left^right).bit_count()
    return min(x,4-x)


def gains(z):
    if sum(z)!=0 or min(z)<-64 or max(z)>64:
        raise ArithmeticError("Invalid cell counts")
    return [F(sum(x for i,x in enumerate(z) if mask>>i&1)**2,30 if mask.bit_count()==1 else 38)
            for mask in BITS]


def candidates(q,center):
    return [(v,distance(mask,center)) for v,mask in zip(q,BITS)]+[(F(0),0)]


def score(rows,center,t):
    choices = [max((a-k*t,-k) for a,k in candidates(q,center)) for q in rows]
    return sum(v for v,k in choices),-sum(k for v,k in choices)


def certificate(size=6):
    def check(b):
        if not b:
            raise ArithmeticError("Invalid envelope certificate")
    check([sum(distance(c,v) for c in (*BITS[:5],6)) for v in BITS]==[8,8,8,8,4,8,8])
    check(1<=size<=6)
    rows = list(map(gains,SINGLE if size==1 else Z[:size]))
    edits = bound(size)-1
    axis,other = (sum(q[i] for q in rows) for i in (5,6))
    check(axis>other)
    # Construct the exact slope -> best intercept map by a small, independent
    # dynamic program. It permits stopping with no edits and no gain.
    states = {0:F(0)}
    for q in rows:
        new = {}
        for (k,v) in states.items():
            for a,j in candidates(q,1):
                new[k+j] = max(new.get(k+j,0),v+a)
        states = new
    # Intersections with adjacent slopes. Monotonicity and the maximization
    # checks imply each line is active throughout its corresponding interval.
    x = [F(0)]+[states[k]-states[k-1] for k in range(edits,0,-1)]
    check(all(a<b for a,b in zip(x,x[1:])))
    result = []
    for k,t in zip(range(edits,-1,-1),x):
        v,j = score(rows,1,t)
        check(j==k and v==states[k]-k*t and v>axis+(60 if size>1 else -1))
        gaps = [v-score(rows,c,t)[0] for c in BITS[1:5]]
        check(min(gaps)>=0)
        result.append((t,k,states[k],*gaps))
    ticks = [[],[69],[196,260],[196,260,14129],[156,196,260,4461,14129],
             [156,196,260,4211,4461,14129],[156,196,260,435,3821,4211,4461,14129]]
    check([570*t for t in x[1:]]==ticks[size])
    check(all(10000*a<9801*b for a,b in zip(ticks[6],ticks[6][1:])))
    return result


def blocks(m):
    """Integer block scales for an actual Newton table with m fixed parents."""
    if m<2:
        raise ValueError("An optimal shared axis makes the one-parent path constant")
    full,rest = divmod(m,6)
    parts = [6]*full+([rest] if rest else [])
    n = 100*len(parts)
    return n,[(n-j,size) for j,size in enumerate(parts)]


if __name__=="__main__":
    print("Price | edits | intercept | gaps to corner 1, 2, 3 and XOR")
    for size in range(1,7):
        print("Block",size)
        for row in certificate(size):
            print(" | ".join(map(str,row)))
