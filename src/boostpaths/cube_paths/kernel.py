"""One synchronous step on a projected graph smoother for bit-indexed leaf updates."""
import numpy as np

from ..direction_kernel import njit


@njit(cache=True)
def smooth(raw, revised, mass, neighbors):
    """Filter accepted corrections on the complete cube, including empty addresses.

    Inputs are finite rate-scaled leaf vectors and nonnegative Hessian masses.
    Both rollback and zero projection preserve the original floating point bits.
    """
    n = len(raw)
    if n < 1 or n > 64 or n & (n-1) or len(revised) != n or len(mass) != n:
        raise ValueError("Expected three arrays of size 2**d with d in 0..6")
    if n == 1:
        return revised.copy()
    d = 0
    while 1 << d < n:
        d += 1
    r = revised-raw
    out = raw.copy()
    for j in range(n):
        if r[j] == 0.:
            continue
        total = 0.
        if neighbors:
            for bit in range(d):
                total += r[j ^ (1 << bit)]
        target = (mass[j]*r[j]+4.*total)/(mass[j]+4.*d)
        if (target > 0. and r[j] > 0.) or (target < 0. and r[j] < 0.):
            out[j] = revised[j] if abs(target) >= abs(r[j]) else raw[j]+target
    return out


@njit(cache=True)
def diagnostics(raw, revised, final, mass):
    """Accumulate squared differences over unordered edges, once per pair."""
    r, v = revised-raw, final-raw
    counters = np.zeros(6)
    bit = 1
    while bit < len(raw):
        for j in range(len(raw)):
            if not j & bit:
                counters[0] += (r[j]-r[j+bit])**2
                counters[1] += (v[j]-v[j+bit])**2
        bit *= 2
    for j in range(len(raw)):
        counters[2] += mass[j]*(v[j]-r[j])**2
        counters[3] += r[j]*r[j]
        counters[4] += v[j]*v[j]
        counters[5] += v[j] != 0.
    return counters
