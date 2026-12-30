"""One-row critical case by enumerating the binomial types, standard library only."""
import math
from math import exp, fsum, log, log1p


def boundary(k, alpha):
    """Signed logits (-2,2), ceiling log(2)+alpha/k, strict slack required."""
    if type(k) is not int or k<=0 or not math.isfinite(alpha):
        raise ValueError("Invalid tuple length or offset")
    if log(2.)+alpha/k <= log1p(exp(-2.)):
        raise ValueError("No strictly feasible individual path")
    # i counts copies of the first path. Normalize to the maximum binomial mass.
    grid = [i/k for i in range(k+1)]
    delta = [log1p(exp(2.-4.*x))-log(2.)-alpha/k for x in grid]
    # Store log multiplicities. At long lengths, the probabilities of
    # extreme strings can underflow even though their tilted mass is high.
    logprior = [0.]
    for i in range(1,k+1):
        logprior.append(logprior[-1]+log((k-i+1)/i))
    for i in range((k+1)//2):
        logprior[k-i] = logprior[i]

    def value(r):
        scores = [m-r*d for d,m in zip(delta,logprior)]
        peak = max(scores)
        q = [exp(v-peak) for v in scores]
        return fsum(w*d for w,d in zip(q,delta)), q, peak

    lo, hi = 0., 0.
    if value(0.)[0]>0.:
        hi = 1.
        while value(hi)[0]>0.:
            hi *= 2.
        for _ in range(60):
            mid = .5*(lo+hi)
            if value(mid)[0]<=0.:
                hi = mid
            else:
                lo = mid
    if hi==0.:
        return 0.,0.,0.
    residual,q,peak = value(hi)
    total = fsum(q)
    first = fsum(w*(x-.5) for w,x in zip(q,grid))/total
    # Relative entropy to the independent uniform law, computed from the tilt.
    _,raw,base = value(0.)
    kl = fsum([-hi*residual/total,base,-peak,log(fsum(raw)/total)])
    return hi,k*first,k*kl


def verify():
    rows = []
    for alpha in (-.5,0.,.25,.5,1.):
        b = max(0.,.5-alpha)
        for k in (4,16,64,256,1024):
            t,d,h = boundary(k,alpha)
            if k==1024 and max(abs(t-b),abs(2*d-b),abs(h-.5*b*b))>.002:
                raise ArithmeticError("Critical limit mismatch")
            if b==0. and (t!=0 or abs(d)>1.e-12 or abs(h)>1.e-12):
                raise ArithmeticError("Uniform law should be feasible by smoothness")
            rows.append((alpha,k,t,d,h,b,.5*b,.5*b*b))
    return rows


if __name__=="__main__":
    print("offset,length,k_t,k_dw,k2_deficit,t_limit,dw_limit,deficit_limit")
    for row in verify():
        print(*row,sep=",")
