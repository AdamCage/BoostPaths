"""Exact conditional calibration for one binary anchor at the root.

The finite model has one binary anchor (first in tie order), an ordered
list of bins per second field and a constant working probability. It uses
strict comparisons in exact arithmetic, independently of training code.
See research/angle245/theory.md for the sampling assumptions.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import total_ordering
from itertools import groupby
from math import comb, sqrt
from numbers import Integral


def _sign(x):
    return int(x>0)-int(x<0)


def _one(x,y,b):
    """Sign of x + y sqrt(b), b nonnegative."""
    if not b or not y:
        return _sign(x)
    if x*y>=0:
        return _sign(y)
    return _sign(y)*_sign(y*y*b-x*x)


@total_ordering
@dataclass(frozen=True,eq=False)
class Level:
    """A rational plus a nonnegative square root, compared exactly."""
    offset: Q
    radicand: Q

    def __post_init__(self):
        if not isinstance(self.offset,Q) or not isinstance(self.radicand,Q) or self.radicand<0:
            raise ValueError("Expected rational coefficients and nonnegative radicand")

    __hash__ = None

    def compare(self,other):
        # x + sqrt(a) versus sqrt(b). Square only for nonnegative LHS.
        x,a,b = self.offset-other.offset,self.radicand,other.radicand
        if _one(x,1,a)<0:
            return -1
        return _one(x*x+a-b,2*x,a)

    def __eq__(self,other):
        if not isinstance(other,Level):
            return NotImplemented
        return self.compare(other)==0

    def __lt__(self,other):
        if not isinstance(other,Level):
            return NotImplemented
        return self.compare(other)<0

    def __float__(self):
        if self.offset<0:
            return float(self.radicand-self.offset**2)/(sqrt(self.radicand)-float(self.offset))
        return float(self.offset)+sqrt(self.radicand)


ZERO = Level(Q(0),Q(0))


@dataclass(frozen=True)
class Field:
    """Numbers of assignments surviving the axis comparison and hitting the level."""
    survive: int
    hit: int


@dataclass(frozen=True)
class RootTest:
    """An inclusive selective tail interval. Use upper as the conservative p-value."""
    level: Level
    assignments: int
    fields: tuple[Field,...]
    min_survive: int
    max_survive: int
    lower: Q
    upper: Q


def envelope(level,total,fields):
    """Sharp over event couplings with these counts and a nonempty intersection.

    A particular ordered design can restrict dependence further. This calculation
    uses just the marginal counts, not which individual labels attain the level.
    """
    if not fields or any(not 0<=f.hit<=f.survive<=total or f.survive==0 for f in fields):
        raise ValueError("Infeasible field counts")
    low = max(1,total-sum(total-f.survive for f in fields))
    high = min(f.survive for f in fields)
    missed = min(f.survive-f.hit for f in fields)
    lower = Q(max(0,low-missed),low)
    upper = Q(min(low,sum(f.hit for f in fields)),low)
    return RootTest(level,total,tuple(fields),low,high,lower,upper)


class _Root:
    def __init__(self,n,k,h,ridge,minimum,mode):
        self.n,self.k = n,k
        self.size,self.positive = sum(n),sum(k)
        self.h,self.ridge,self.minimum,self.mode = h,ridge,minimum,mode
        self.va = self.variance(n[1])
        self.ca = self.va/(self.va+ridge)
        self.anchor = self.gain(n[1],k[1])

    def variance(self,r):
        return self.h*Q(r*(self.size-r),self.size)

    def gain(self,r,positive):
        # G_R - G H_R/H with a common working probability.
        t = positive-Q(r*self.positive,self.size)
        return t*t/(self.variance(r)+self.ridge)

    def level(self,r0,r1,positive):
        r = r0+r1
        if min(r,self.size-r)<self.minimum:
            return ZERO
        gain = self.gain(r,positive)-self.anchor
        if gain<=0:
            return ZERO
        if self.mode=="flat":
            return Level(gain,Q(0))
        v = self.variance(r)
        cb = v/(v+self.ridge)
        slope = Q(r1,self.n[1])-Q(r0,self.n[0])
        s2 = 1-self.va*slope**2/v
        if s2<=0:
            raise ArithmeticError("Collinear gates cannot improve the score")
        if self.mode=="residual":
            return Level(gain*(self.ca-cb*(1-s2))/(self.ca*cb*s2),Q(0))
        # Rationalize gain / lambda_plus before comparing different thresholds.
        gap = cb-self.ca
        z = self.ca*cb*s2
        scale = gain/(2*z)
        return Level(-gap*scale,scale**2*(gap**2+4*z))

    def threshold(self,prefix,ones):
        i,j = prefix
        a,b = ones
        n,m = self.n
        k,l = self.k
        if min(i+j,self.size-i-j)>=self.minimum and self.gain(i+j,a+b)>self.anchor:
            raise _Lost
        return max(self.level(i,0,a),self.level(n-i,0,k-a),self.level(0,j,b),
                   self.level(0,m-j,l-b),self.level(n-i,j,k-a+b))

    def count(self,bins,level):
        # (successes on side 0, successes on side 1) -> (all live, live and below).
        # Each tied block is advanced one row at a time without testing interior cuts.
        states = {(0,0):(1,1)}
        prefix = [0,0]
        for (u,v),_ in bins:
            for side,length in enumerate((u,v)):
                for _ in range(length):
                    prefix[side] += 1
                    need,rest = self.k[side],self.n[side]-prefix[side]
                    after = {}
                    for pair,(all_live,below) in states.items():
                        for bit in (0,1):
                            if pair[side]+bit<=need<=pair[side]+bit+rest:
                                next_pair = (pair[0]+bit,pair[1]) if not side else (pair[0],pair[1]+bit)
                                x,y = after.get(next_pair,(0,0))
                                after[next_pair] = x+all_live,y+below
                    states = after
            if tuple(prefix)!=self.n:
                for pair,(all_live,below) in list(states.items()):
                    try:
                        top = self.threshold(prefix,pair)
                    except _Lost:
                        del states[pair]
                    else:
                        if top>=level:
                            states[pair] = all_live,0
        live,below = states[self.k]
        return Field(live,live-below if level>ZERO else live)


class _Lost(Exception):
    pass


def _bins(a,y,column):
    if len(column)!=len(a) or not all(isinstance(z,Integral) for z in column):
        raise ValueError("Each field must supply one integer bin per row")
    out = []
    for _,rows in groupby(sorted(range(len(a)),key=column.__getitem__),key=column.__getitem__):
        n,k = [0,0],[0,0]
        for i in rows:
            n[a[i]] += 1
            k[a[i]] += y[i]
        out.append((tuple(n),tuple(k)))
    return out


def _bits(seq):
    values = tuple(seq)
    if not all(isinstance(a,Integral) and a in (0,1) for a in values):
        raise ValueError("Expected binary integers")
    return tuple(map(int,values))


def root_test(anchor,columns,labels,*,l2=2,min_leaf=16,mode="angle",probability=None):
    """Test extra structure beyond a binary anchor, conditional on that axis winning.

    columns is a sequence of columns (not rows) of ordered integer bin IDs.
    Every boundary after a distinct occupied bin is considered. The axis has
    precedence on ties. Use rationals for l2 and probability. The default
    working probability is the sample mean, fixed under the conditioning.
    Failure to win the observed axis search raises ValueError.

    For a fixed design, labels must be independent Bernoulli with one success
    probability on each side of the anchor under the null. The function is
    intended for small roots. Runtime can be cubic in sample size per column.
    """
    a,y = _bits(anchor),_bits(labels)
    if (len(a)!=len(y) or len(set(y))!=2 or mode not in ("angle","flat","residual")
            or isinstance(min_leaf,bool) or not isinstance(min_leaf,Integral) or min_leaf<1):
        raise ValueError("Invalid sample, mode or minimum leaf count")
    n = (a.count(0),a.count(1))
    if min(n)<min_leaf:
        raise ValueError("Ineligible anchor")
    k = tuple(sum(z for i,z in zip(a,y) if i==b) for b in (0,1))
    p = Q(sum(k),len(y)) if probability is None else Q(probability)
    if not 0<p<1 or Q(l2)<=0:
        raise ValueError("Expected interior probability and positive ridge")
    root = _Root(n,k,p*(1-p),Q(l2),int(min_leaf),mode)
    fields = [_bins(a,y,tuple(col)) for col in columns]
    if not fields:
        raise ValueError("At least one second field is required")
    level = ZERO
    for bins in fields:
        prefix,counts = (0,0),(0,0)
        for sizes,positive in bins[:-1]:
            prefix = tuple(map(sum,zip(prefix,sizes)))
            counts = tuple(map(sum,zip(counts,positive)))
            try:
                level = max(level,root.threshold(prefix,counts))
            except _Lost as exc:
                raise ValueError("The specified anchor lost to a second field") from exc
    total = comb(n[0],k[0])*comb(n[1],k[1])
    return envelope(level,total,[root.count(b,level) for b in fields])


def paired_markers(n,low,high,reversed_pair,*,l2=2,min_leaf=16,mode="angle",probability=None):
    """Closed form of root_test for n matched pairs and n pair indicators.

    low, high are counts of positive labels on the two sides, low <= high.
    reversed_pair flags the presence of a (1,0) pair in that orientation.
    The minimum child size excludes markers and singletons as standalone
    branches. Returns (maximum normalized improvement, inclusive tail).
    """
    if (not all(isinstance(z,Integral) and not isinstance(z,bool) for z in (n,low,high,min_leaf))
            or not 0<=low<=high<=n or not 0<low+high<2*n or not 3<=min_leaf<n
            or type(reversed_pair) is not bool or (reversed_pair and (not low or high==n))
            or mode not in ("angle","flat","residual")):
        raise ValueError("Invalid paired-marker design")
    n,low,high = map(int,(n,low,high))
    p = Q(low+high,2*n) if probability is None else Q(probability)
    if not 0<p<1 or Q(l2)<=0:
        raise ValueError("Expected interior probability and positive ridge")
    root = _Root((n,n),(low,high),p*(1-p),Q(l2),int(min_leaf),mode)
    corner = ZERO
    for bit in (0,1):
        if 0<=low-bit<n:
            corner = max(corner,root.level(n-1,0,low-bit))
        if 0<=high-bit<n:
            corner = max(corner,root.level(0,n-1,high-bit))
    flipped = root.level(1,n-1,high+1) if reversed_pair else ZERO
    if flipped<=corner:
        return corner,Q(1)
    return flipped,1-Q(comb(high,low),comb(n,low))
