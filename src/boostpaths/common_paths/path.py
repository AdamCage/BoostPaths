"""Exact regularization path for one fixed level of a Boolean template tree.

Scores are nonnegative binary64 numbers. Convert to units of 2**-1074 and
sweep local switches at twice the price in these units. The final global
envelope has at most 2*m+1 pieces irrespective of the number of partners.
"""
from fractions import Fraction
from math import isfinite

UNIT = 1 << 1074


def _integer(x):
    x = float(x)
    if not isfinite(x) or x<0.:
        raise ValueError("Gains and fees must be finite and nonnegative")
    a,b = x.as_integer_ratio()
    return a << (1075-b.bit_length())


def _events(q0,q1,q2):
    """Return starting intercept and (twice switch price, edits lost) pairs."""
    if q2>max(q0,q1):
        a,b = 2*(q2-q1),q2-q0
        if a<b:
            return q2,((a,1),(2*(q1-q0),1))
        return q2,((b,2),)
    if q1>q0:
        return q1,((2*(q1-q0),1),)
    return q0,()


def _lines(parents,code,fee):
    """Sum the parent envelopes by merging events, not Cartesian products."""
    intercept = -fee
    events = {}
    edits = 0
    for q in parents:
        own = q[code]
        if code<4:
            one,two = max(q[4:]),max(q[:4])
        else:
            one,two = max(q[:4]),max(q[4:])
        # Including 'own' in 'two' can never beat the zero-edit option.
        value,batch = _events(own,one,two)
        intercept += value
        for price,drop in batch:
            events[price] = events.get(price,0)+drop
            edits += drop
    yield edits,intercept
    for price,drop in sorted(events.items()):
        edits -= drop
        intercept -= price*drop//2
        yield edits,intercept


def frontier(axis,fee,offers):
    """Return (start, unpenalized net score, edits, partner id, template index).

    Each offer is (id, scores), scores of shape (parents,7), with the
    four corners, XOR, the anchor and the partner in that order. The
    entry with index -1 is the outside shared-axis option. Each interval
    includes its left endpoint. Break ties in favor of fewer edits, then
    the axis, then the earliest offer and template in enumeration order.
    """
    lines = {0:(_integer(axis),None,-1)}
    charge = _integer(fee)
    n = None
    for key,rows in offers:
        parents = [tuple(map(_integer,row)) for row in rows]
        if n is None:
            n = len(parents)
        if not n or len(parents)!=n or any(len(row)!=7 for row in parents):
            raise ValueError("Expected the same positive number of rows of seven scores")
        for code in range(5):
            for edits,value in _lines(parents,code,charge):
                if edits not in lines or value>lines[edits][0]:
                    lines[edits] = (value,key,code)
    hull = []
    for k in sorted(lines,reverse=True):
        score,key,code = lines[k]
        while hull:
            left,base,j,_,_ = hull[-1]
            price = Fraction(base-score,j-k)
            if price>left:
                break
            hull.pop()
        if not hull:
            price = Fraction(0)
        hull.append((price,score,k,key,code))
    return [(v/UNIT,Fraction(b,UNIT),k,key,c) for v,b,k,key,c in hull]


def at_price(path,price):
    """Read the right-continuous choice and its exact net gain."""
    price = Fraction(price)
    if price<0:
        raise ValueError("Negative edit price")
    for start,base,edits,partner,code in reversed(path):
        if price>=start:
            return base-price*edits,edits,partner,code
    raise ValueError("Path must start at zero")
