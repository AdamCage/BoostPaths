"""Exhaustive conditional-null checks for 061. Rational arithmetic, no training data."""
from collections import Counter
from fractions import Fraction as Q
from itertools import chain, permutations, product
from math import factorial, prod

TOL = Q(1,10**12)


def mean(xs):
    return sum(xs, Q(0)) / len(xs)


def var(xs):
    m = mean(xs)
    return mean([(x-m)**2 for x in xs])


def covariance(xs, ys):
    return mean([x*y for x, y in zip(xs, ys)]) - mean(xs)*mean(ys)


def score(g, children):
    return sum((sum(g[i] for i in child)**2 / (len(child)+2)
                for child in children if child), Q(0))


def expectation(blocks, cut):
    """Analytic FB centering, to be checked against the enumeration."""
    start = 0
    expected = Q(0)
    for block in blocks:
        n = len(block)
        b = sum(i in cut for i in range(start, start+n))
        for size in (b, n-b):
            v = size*(n-size)*var(block)/(n-1) if n>1 else Q(0)
            expected += ((size*mean(block))**2 + v)/(size+2)
        start += n
    return expected


def partition(blocks, cut):
    children = []
    start = 0
    for block in blocks:
        ids = set(range(start, start+len(block)))
        children.extend((ids & cut, ids - cut))
        start += len(block)
    assert sum(bool(c) for c in children)>len(blocks)
    return children


def independent_bias(columns):
    """Wrong reference distribution. Use product CDF instead of an enormous grid."""
    n = len(columns[0])
    previous, bias = Q(0), Q(0)
    for value in sorted(set(chain.from_iterable(columns))):
        cdf = prod(Q(sum(x<=value for x in c), n) for c in columns)
        bias += value*(cdf-previous)
        previous = cdf
    assert previous == 1
    return bias


def convolve(values, repeats):
    """Integer multiplicities of sums over all ordered iid draws, aggregated by value."""
    pmf = Counter(values)
    result = Counter({Q(0): 1})
    for _ in range(repeats):
        tmp = Counter()
        for x, u in result.items():
            for y, v in pmf.items():
                tmp[x+y] += u*v
        result = tmp
    assert sum(result.values()) == len(values)**repeats
    return Counter({x/repeats: u for x,u in result.items()})


def evaluate(raw, cuts, repeats=None):
    blocks = [tuple(Q(i,8) for i in block) for block in raw]
    cols = [partition(blocks,set(cut)) for cut in cuts]
    orders = product(*(permutations(block) for block in blocks))
    n = prod(factorial(len(v)) for v in blocks)
    scores = []
    for order in orders:
        g = tuple(chain.from_iterable(order))
        scores.append(tuple(score(g,c) for c in cols))
    assert n == len(scores)
    center = tuple(mean(col) for col in zip(*scores))
    assert center == tuple(expectation(blocks,set(cut)) for cut in cuts)
    rows = [tuple(v-a for v,a in zip(s,center)) for s in scores]
    columns = list(zip(*rows))
    assert all(mean(col)==0 for col in columns)
    maxes = [max(r) for r in rows]
    averages = [mean(r) for r in rows]
    gaps = [m-a for m,a in zip(maxes,averages)]
    b = mean(maxes)
    assert all(abs(u-v)>TOL for row in rows for u in row for v in row if u!=v)
    assert mean(gaps)==b and min(gaps)>=0
    assert all(v<=max(row)-min(row) for v,row in zip(gaps,rows))
    assert var(gaps)==var(maxes)+var(averages)-2*covariance(maxes,averages)
    k = len(cuts)
    # Deterministic upper bound from the centered range and pooled variance.
    assert b>=0 and b*b <= (k-1)*mean([var(row) for row in rows])
    assert mean([var(row) for row in rows])==mean([var(c) for c in columns])-var(averages)
    assert b <= max(map(max,columns))
    assert (b==0) == all(len(set(row))==1 for row in rows)
    assert mean([v-b for v in maxes]) == 0
    winners = [r.index(max(r)) for r in rows]  # first maximum resolves ties
    conditional = {}
    for j in sorted(set(winners)):
        subset = [m-b for m,w in zip(maxes,winners) if w==j]
        conditional[j] = len(subset), mean(subset)
    assert sum(count*residual for count,residual in conditional.values())==0
    result = dict(n=n, b=b, wrong=independent_bias(columns), var_M=var(maxes),
                  var_gap=var(gaps), p_above=Q(sum(m>max(TOL,b) for m in maxes),n),
                  conditional=conditional)
    if repeats:
        estimates = convolve(gaps,repeats)
        mass = n**repeats
        assert sum(u*v for u,v in estimates.items())==b*mass
        assert sum((u-b)**2*v for u,v in estimates.items())==var(gaps)*mass/repeats
        joint = Counter(maxes)
        assert sum((m-u)*v*w for m,w in joint.items() for u,v in estimates.items())==0
        moment = sum((m-u)**2*v*w for m,w in joint.items() for u,v in estimates.items())
        assert moment == (var(maxes)+var(gaps)/repeats)*mass*n
        result["p_mc"] = Q(sum(v for m in maxes for u,v in estimates.items()
                               if m>max(TOL,u)),n*mass)
        result["positive_part"] = sum((m-u)*v*w for m,w in joint.items()
                                      for u,v in estimates.items() if m>max(TOL,u))/(n*mass)
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks.")
    balanced = [(4,4,-4,-4)]
    a,b,c = (0,1),(0,2),(0,3)
    rows = dict(
        single=evaluate(balanced,[a],8),
        clone=evaluate(balanced,[a,a,(2,3)],8),
        pair=evaluate(balanced,[a,b],8),
        complete=evaluate(balanced,[a,b,c],8),
        uneven=evaluate(balanced,[a,b,c,a],8),
        asymmetric=evaluate([(4,4,4,-4,-4)],[(0,),a,(1,2)],8),
        several=evaluate([(1,2,-3,4),(-2,5,-4),(1,)],
                         [(0,1,4,7),(0,2,5),(0,3,6,7),(4,5)]),
        constant=evaluate([(2,2,2,2),(-3,-3,-3)],[(0,1,4),(1,2,5)]),
    )
    assert rows["single"]["b"]==rows["clone"]["b"]==rows["constant"]["b"]==0
    assert rows["clone"]["wrong"]>0
    assert rows["complete"]["b"]==rows["uneven"]["b"]==Q(1,3)
    assert rows["complete"]["wrong"]<rows["complete"]["b"]
    assert rows["uneven"]["var_gap"]>rows["uneven"]["var_M"]==0
    assert rows["pair"]["var_gap"]<rows["pair"]["var_M"]
    assert rows["pair"]["p_above"]>Q(1,2)
    assert rows["pair"]["p_mc"]>Q(1,2)
    assert rows["uneven"]["positive_part"]>0
    assert any(v!=0 for _,v in rows["asymmetric"]["conditional"].values())
    for name,row in rows.items():
        print(name, " ".join(f"{key}={value}" for key,value in row.items()
                             if key!="conditional"))
        print("  winner:count:residual", " ".join(
            f"{j}:{count}:{residual}" for j,(count,residual) in row["conditional"].items()))


if __name__=="__main__":
    main()
