"""Matched controls for four-child updates on the same lattice as study 231."""
from math import exp, log, log1p
import numpy as np
from ..direction_kernel import njit
from ..lattice_paths.integral import topology, solve as original


MODES = ("pure","bridge","main","full","blend")


@njit(cache=True)
def _mix(a,b):
    top = max(a[0],b[0])
    x,y = exp(a[0]-top),exp(b[0]-top)
    den = x+y
    return (top+log(.5*den),(x*a[1]+y*b[1])/den,(x*a[2]+y*b[2])/den,
            (x*a[3]+y*b[3])/den,(x*a[4]+y*b[4])/den)


@njit(cache=True)
def _main(gl,gr,hl,hr,ridge,power):
    x,y = 1./hl,1./hr
    t = gl*x-gr*y
    norm = 2.*(x*x+y*y)  # two copies of each response in four-cell coordinates
    value = power*t/(ridge*norm+power*(x+y))
    return .5*(power*value*t-log1p(power*(x+y)/(ridge*norm))),x*value,-y*value


@njit(cache=True)
def _four(g,h,i,j,k,l,ridge,power,mode):
    if mode==1:
        return 0.,0.,0.,0.,0.
    if mode==2:
        u,a,b = _main(g[i]+g[j],g[k]+g[l],h[i]+h[j],h[k]+h[l],ridge,power)
        v,c,d = _main(g[i]+g[k],g[j]+g[l],h[i]+h[k],h[j]+h[l],ridge,power)
        return _mix((u,a,a,b,b),(v,c,d,c,d))
    # Three centered coefficients. Same total prior energy as one unit direction.
    r = 3.*ridge
    norm = numer = denom = det = 0.
    for t in (i,j,k,l):
        den = r+power*h[t]
        norm += h[t]**2
        numer += h[t]*power*g[t]/den
        denom += h[t]**2/den
        det += log1p(power*h[t]/r)
    det += log(r*denom/norm)
    shift = numer/denom
    a = (power*g[i]-shift*h[i])/(r+power*h[i])
    b = (power*g[j]-shift*h[j])/(r+power*h[j])
    c = (power*g[k]-shift*h[k])/(r+power*h[k])
    d = (power*g[l]-shift*h[l])/(r+power*h[l])
    z = .5*(power*(g[i]*a+g[j]*b+g[k]*c+g[l]*d)-det)
    if mode==3:
        return z,a,b,c,d
    x,y,u,v = 1./h[i],1./h[j],1./h[k],1./h[l]
    t = g[i]*x-g[j]*y-g[k]*u+g[l]*v
    norm = x*x+y*y+u*u+v*v
    info = x+y+u+v
    value = power*t/(ridge*norm+power*info)
    pure = .5*(power*value*t-log1p(power*info/(ridge*norm)))
    return _mix((pure,x*value,-y*value,-u*value,v*value),(z,a,b,c,d))


@njit(cache=True)
def _integral(grad,mass,offset,edges,leaves,steps,ridge,power,prior,mode):
    """Same reach and subset-sum recurrences. Each edge stores its vector mean."""
    if mode<1 or mode>4:
        raise ValueError("Expected a four-child control from 1 to 4")
    size = len(offset)-1
    g,h = np.zeros(size),np.zeros(size)
    for i in range(len(leaves)):
        g[leaves[i]],h[leaves[i]] = grad[i],mass[i]
    z = np.zeros(size)
    prob = np.zeros(len(edges))
    means = np.zeros((len(edges),4))
    stop = log1p(-prior)
    single = np.zeros(size,np.int64)
    double = np.zeros(size,np.int64)
    for s in range(size-1,-1,-1):
        a,b = offset[s],offset[s+1]
        if a==b:
            continue
        i,j = edges[a,0],edges[a,1]
        g[s],h[s] = g[i]+g[j],h[i]+h[j]
        if h[s]<=0.:
            continue
        for e in range(a,b):
            i,j,k,l = edges[e]
            if h[i]<=0. or h[j]<=0.:
                continue
            if k>=0:
                if h[k]<=0. or h[l]<=0.:
                    continue
                q,d0,d1,d2,d3 = _four(g,h,i,j,k,l,ridge,power,mode)
                means[e,0],means[e,1],means[e,2],means[e,3] = d0,d1,d2,d3
                prob[e] = z[i]+z[j]+z[k]+z[l]+q
                double[s] += 1
            else:
                x,y = 1./h[i],1./h[j]
                num = g[i]*x-g[j]*y
                info,norm = x+y,x*x+y*y
                value = power*num/(ridge*norm+power*info)
                means[e,0],means[e,1] = x*value,-y*value
                prob[e] = z[i]+z[j]+.5*(power*value*num-log1p(power*info/(ridge*norm)))
                single[s] += 1
        if not single[s]:
            continue
        p = .5*prior if double[s] else prior
        one = log(p/single[s])
        two = log(p/double[s]) if double[s] else 0.
        top = stop
        for e in range(a,b):
            i,j,k,l = edges[e]
            if h[i]<=0. or h[j]<=0. or (k>=0 and (h[k]<=0. or h[l]<=0.)):
                prob[e] = -np.inf
            else:
                prob[e] += two if k>=0 else one
                top = max(top,prob[e])
        den = exp(stop-top)
        for e in range(a,b):
            prob[e] = exp(prob[e]-top)
            den += prob[e]
        z[s] = top+log(den)
        for e in range(a,b):
            prob[e] /= den

    reach,inc = np.zeros(size),np.zeros(size)
    reach[0] = 1.
    inc[0] = power*g[0]/(ridge+power*h[0])
    nodes = splits = below = pairs = root = root_pair = 0.
    for s in range(size):
        if not single[s] or reach[s]==0.:
            continue
        nodes += 1.
        total = 0.
        for e in range(offset[s],offset[s+1]):
            r = reach[s]*prob[e]
            if r==0.:
                continue
            total += r
            i,j,k,l = edges[e]
            reach[i] += r
            reach[j] += r
            inc[i] += r*means[e,0]
            inc[j] += r*means[e,1]
            if k>=0:
                reach[k] += r
                reach[l] += r
                inc[k] += r*means[e,2]
                inc[l] += r*means[e,3]
                pairs += r
                if s==0:
                    root_pair += r
        splits += total
        below += 1. if total<.5 else 0.
        if s==0:
            root = total
    # Broadcast each increment to all full addresses extending this subcube.
    for t in steps:
        for i in range(0,size,3*t):
            for j in range(i,i+t):
                inc[j+t] += inc[j]
                inc[j+2*t] += inc[j]
    return inc[leaves],np.array([nodes,splits,below,z[0],pairs,root,root_pair])


def solve(grad,mass,depth,mode,*,ridge=3.,power=.5,prior=.65):
    """Integrate contrasts. The common Newton intercept is a separate shared term."""
    g,h = np.asarray(grad,np.float64),np.asarray(mass,np.float64)
    if (not isinstance(mode,str) or mode not in MODES or not 0<prior<1 or not 0<ridge<np.inf or not 0<power<=1
            or not isinstance(depth,(int,np.integer)) or not 0<=depth<=6
            or g.shape!=(1<<depth,) or h.shape!=g.shape or not np.isfinite(g).all()
            or not np.isfinite(h).all() or np.any(h<0.) or np.any((h==0.)&(g!=0.))):
        raise ValueError("Invalid address statistics or model")
    if mode=="pure":
        return original(g,h,depth,2,ridge=ridge,power=power,prior=prior)
    return _integral(g,h,*topology(depth),ridge,power,prior,MODES.index(mode))
