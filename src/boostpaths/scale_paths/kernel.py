"""Locally scaled priors on Hessian-centered sibling effects."""
from math import exp, log
import numpy as np
from ..direction_kernel import njit
from ..subtree_kernel import contrast, messages


@njit(cache=True)
def mixture(grad, mass, ridge, power):
    """Three equally weighted Gaussian components on the same contrast subspace."""
    v0,z0,active = contrast(grad,mass,ridge,power)
    if not active:
        return v0,z0,False
    # Trace per dimension of the likelihood precision on the constrained plane.
    h = h2 = h3 = 0.
    occupied = 0
    for m in mass:
        h += m
        h2 += m*m
        h3 += m*m*m
        occupied += int(m>0.)
    scale = power*max(0.,h-h3/h2)/(occupied-1)
    v1,z1,_ = contrast(grad,mass,ridge+.25*scale,power)
    v2,z2,_ = contrast(grad,mass,ridge+2.*scale,power)
    top = max(z0,z1,z2)
    a,b,c = exp(z0-top),exp(z1-top),exp(z2-top)
    den = a+b+c
    for j in range(len(v0)):
        v0[j] = (a*v0[j]+b*v1[j]+c*v2[j])/den
    return v0,top+log(den/3.),True


@njit(cache=True)
def estimate(ids, fanout, g, h, ridge, power, prior, mixed, nested):
    """Accumulate once per address, then integrate scale and shape bottom up."""
    width, offset = 1, 0
    for b in fanout:
        offset += width
        width *= b
    grad = np.zeros(offset+width)
    mass = np.zeros(len(grad))
    for i in range(len(ids)):
        grad[offset+ids[i]] += g[i]
        mass[offset+ids[i]] += h[i]
    evidence = np.zeros(offset)
    active = np.zeros(offset,np.bool_)
    delta = np.zeros(len(grad))
    for level in range(len(fanout)-1,-1,-1):
        b = fanout[level]
        width //= b
        for parent in range(width):
            j = offset-width+parent
            a = offset+b*parent
            for c in range(a,a+b):
                grad[j] += grad[c]
                mass[j] += mass[c]
            if mixed:
                v,z,flag = mixture(grad[a:a+b],mass[a:a+b],ridge,power)
            else:
                v,z,flag = contrast(grad[a:a+b],mass[a:a+b],ridge,power)
            delta[a:a+b] = v
            evidence[j] = z
            active[j] = flag
        offset -= width
    delta[0] = power*grad[0]/(ridge+power*mass[0])
    step,retain,z = messages(fanout,delta,evidence,active,prior,nested)
    return step,retain,active,z
