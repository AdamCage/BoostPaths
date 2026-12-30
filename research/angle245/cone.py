"""Small selected-axis comparison. Exponential face enumeration, not a training routine.

Return both a feasible gradient and polar multipliers. Independent checks use
only matrix identities. A residual bound concerns all off-axis energy.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy.linalg import eigh, null_space
from scipy.optimize import nnls


@dataclass(frozen=True)
class Certificate:
    bound: float
    gradient: np.ndarray
    positive: np.ndarray
    negative: np.ndarray


def _design(a,b,rivals,residual):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.ndim!=1 or a.size<2 or a.shape!=b.shape or np.linalg.norm(a)<1.e-10:
        raise ValueError("Invalid pair of score directions")
    r = np.asarray(rivals,dtype=float)
    if r.shape==(0,):
        r = np.empty((0,len(a)))
    if r.ndim!=2 or r.shape[1]!=a.size or not np.all(np.isfinite(np.vstack([a,b,r]))):
        raise ValueError("Invalid score directions")
    u = a/np.linalg.norm(a)
    if np.any(np.abs(r@u)>=np.linalg.norm(a)-1.e-10):
        raise ValueError("Remove duplicate or degenerate axes first")
    if residual and abs(b@u)>=np.linalg.norm(a)-1.e-10:
        raise ValueError("Residual comparison requires strict curvature along the anchor")
    P = np.eye(len(a))-np.outer(u,u) if residual else np.eye(len(a))
    polar = np.vstack([-a,r-a,-r-a]).T
    return a,b,r,P,polar


def _directions(a,b,r,P,residual):
    """Yield the only possible positive maximum in each face span."""
    D = np.outer(b,b)-np.outer(a,a)
    # If the anchor projection vanishes, both signs of every constraint
    # bind. The only improving component is the one perpendicular to them.
    Q0 = null_space(np.vstack([a,r]))
    normal = Q0@(Q0.T@b)
    if np.linalg.norm(normal)>1.e-12:
        yield normal/np.linalg.norm(normal)
    for signs in product((0,-1,1),repeat=len(r)):
        faces = [a-s*v for s,v in zip(signs,r,strict=True) if s]
        if residual and not faces:
            # Profile the coefficient along a. Only the residual of b can help.
            u = a/np.linalg.norm(a)
            ortho = P@b
            norm = np.linalg.norm(ortho)
            if norm>1.e-12:
                yield ortho/norm+u*((u@b)*norm/(a@a-(u@b)**2))
            continue
        Q = null_space(np.stack(faces)) if faces else np.eye(len(a))
        if not Q.shape[1]:
            continue
        # Any active hyperplane excludes the null direction of the residual metric.
        values,coeff = eigh(Q.T@D@Q,Q.T@P@Q)
        if values[-1]>1.e-12:
            yield Q@coeff[:,-1]


def selected(a,b,rivals=(),*,residual=False):
    """Numerical certificates for small regular instances. Supply scaled vectors."""
    a,b,r,P,H = _design(a,b,rivals,residual)
    if len(r)>7:
        raise ValueError("Use only for small geometries")
    records = {1:(0.,np.zeros_like(a)),-1:(0.,np.zeros_like(a))}
    for v in _directions(a,b,r,P,residual):
        for z in (v,-v):
            if np.max(H.T@z)>1.e-9:
                continue
            sign = 1 if b@z>=0 else -1
            score = (b@z)**2-(a@z)**2
            if score>records[sign][0]:
                records[sign] = score,z
    dual = []
    for sign,(t,z) in records.items():
        g = sign*b
        q = (a*(a@z)+t*(P@z))/(g@z) if t>0 else a
        weights,error = nnls(H,g-q)
        if error>1.e-8:
            raise ArithmeticError("Could not verify the polar decomposition")
        dual.append(weights)
    t,z = max(records.values(),key=lambda x:x[0])
    cert = Certificate(float(t),z,*dual)
    check(cert,a,b,r,residual=residual)
    return cert


def check(cert,a,b,rivals=(),*,residual=False,tol=1.e-8):
    a,b,_,P,H = _design(a,b,rivals,residual)
    z,t = cert.gradient,cert.bound
    if not np.isfinite(t) or t<0 or z.shape!=a.shape or not np.all(np.isfinite(z)):
        raise ValueError("Invalid witness")
    if (np.max(H.T@z)>tol or (t>0 and abs(z@P@z-1)>tol)
            or abs((b@z)**2-(a@z)**2-t)>tol):
        raise ValueError("No matching feasible direction")
    for g,coef in ((b,cert.positive),(-b,cert.negative)):
        if coef.shape!=(H.shape[1],) or not np.all(np.isfinite(coef)) or np.any(coef<0):
            raise ValueError("Invalid polar weights")
        q = g-H@coef
        gap = np.outer(a,a)+t*P-np.outer(q,q)
        if np.linalg.eigvalsh(gap)[0]<-tol:
            raise ValueError("Failed upper certificate")
    return t


if __name__=="__main__":
    x,y,v = np.eye(3)
    a,b,r = x/np.sqrt(3),(x+y+v)/np.sqrt(11),y/np.sqrt(3)
    for flag in (False,True):
        print("Residual" if flag else "Total",
              [selected(a,b,axes,residual=flag).bound for axes in ((),[r])])
