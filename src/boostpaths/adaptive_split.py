"""Adaptive geometry inside Hessian-centered multilevel decision tables."""
from dataclasses import dataclass
from math import comb
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import adaptive_kernel as kernel
from .contrast_kernel import bin_columns
from .geometry import GeometryBoost, _supports
from .joint import _bank, _code, _guided, _leaders


@dataclass
class AdaptiveTree:
    kind: np.ndarray
    arity: np.ndarray
    columns: np.ndarray
    weights: np.ndarray
    cuts: np.ndarray
    values: np.ndarray
    scores: np.ndarray
    paired: bool

    def arrays(self):
        return self.kind,self.arity,self.columns,self.weights,self.cuts,self.values

    def predict_standardized(self,z):
        return kernel.predict(z,*self.arrays())


def _nomination(z,active,rows,y,g,h,draw,scan,l2):
    """Propose two sign partitions from A alone at the intercept."""
    if len(active)<2 or len(rows)<16:
        return []
    exhaustive = comb(len(active),4)<=512
    extra = [] if exhaustive else _guided(z,y,rows,active,scan)
    bank,_,forced = _bank([()]*z.shape[1],active,draw,False,extra)
    parity = np.flatnonzero(bank[0]==5)
    if not exhaustive:
        parity = np.unique(np.concatenate((draw.choice(parity,min(96,len(parity)),replace=False),
                                           np.asarray(forced,dtype=np.int64))))
    if len(parity)<2:
        return []
    sub = rows[:384]
    bits = _code(z,sub,parity,*bank)
    leaders = _leaders(bits,np.zeros(len(parity),np.bool_),g[sub].astype(np.float32),
                       h[sub].astype(np.float32),max(1,int(np.ceil(4*len(sub)/len(rows)))),
                       l2*len(sub)/len(rows),0)
    if leaders[4,0]<0:
        return []
    return [tuple(bank[2][j,:bank[1][j]]) for j in parity[leaders[4]]]


def _maps(z,axes,thresholds,active,rng,proposal,mode):
    """Quantize maps once. Exact prediction reuses the same scalar operations."""
    p = z.shape[1]
    specs = [(1,(j,),()) for j in range(p)]
    if mode!="axis":
        selected = _supports(active,rng,72)
        for row in selected:
            ids = tuple(row[row>=0])
            if len(ids)==2:
                s = np.sqrt(.5)
                specs.extend([(2,ids,(s,s)),(2,ids,(s,-s)),(3,ids,()),(4,ids,())])
            specs.append((5,ids,()))
    start = len(specs)
    specs.extend((5,ids,()) for ids in proposal)
    kind = np.array([s[0] for s in specs],np.int64)
    arity = np.array([len(s[1]) for s in specs],np.int64)
    cols = np.full((len(kind),4),-1,np.int64)
    weights = np.zeros_like(cols,dtype=float)
    for j,(_,ids,beta) in enumerate(specs):
        cols[j,:len(ids)] = ids
        weights[j,:len(beta)] = beta
    sizes = np.array(list(map(len,thresholds)),dtype=np.int64)
    if len(kind)>p:
        # Keep one byte per row and map. Bound the floating-point workspace.
        grid = np.empty((len(kind),len(z)),np.uint8)
        grid[:p] = axes
        thresholds = list(thresholds)
        for i in range(p,len(kind),16):
            part = slice(i,i+16)
            extra = kernel.mapped(z,kind[part],arity[part],cols[part],weights[part])
            if not np.isfinite(extra).all():
                raise ValueError("Nonfinite map, rescale features")
            grid[part],extra_cuts = bin_columns(extra,16)
            thresholds.extend(extra_cuts)
        axes = grid
        sizes = np.array(list(map(len,thresholds)),np.int64)
    pair = np.arange(start,len(kind),dtype=np.int64)
    if np.any(sizes[pair]!=1):
        raise ValueError("Nominated sign predicate must have two values")
    pool = p+np.flatnonzero(sizes[p:start])
    return axes,thresholds,sizes,kind,arity,cols,weights,pool,pair


class AdaptiveSplitBoost(GeometryBoost):
    """Binary boosted tables with level-wise competition and exact reference games.

    At each level nominate the best axis and sparse multivariate tests by
    their parent-centered Newton contrasts on the proposal block. Compare
    the nominated tests on a second block. A two-sign-predicate refinement
    may compete with the root test in mode='adaptive'. Mode 'single'
    disables this proposal. Mode 'axis' also removes all multivariate tests.
    The shrink parameter in [0,1] controls attenuation of weak refinements.
    """

    def __init__(self, *, n_estimators=160, depth=4, learning_rate=.10, l2=2.,
                 mode="adaptive", penalty=.35, guard=True, shrink=.65, replay=True,
                 patience=50, random_state=0):
        self.n_estimators = n_estimators
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2 = l2
        self.mode = mode
        self.penalty = penalty
        self.guard = guard
        self.shrink = shrink
        self.replay = replay
        self.patience = patience
        self.random_state = random_state

    def _check(self):
        for name in ("n_estimators","depth","patience"):
            n = getattr(self,name)
            if isinstance(n,bool) or not isinstance(n,Integral) or n<1:
                raise ValueError(f"{name} must be a positive integer")
        if self.depth>8:
            raise ValueError("Maximum depth is eight")
        for name in ("learning_rate","l2","penalty","shrink"):
            a = getattr(self,name)
            if isinstance(a,bool) or not isinstance(a,Real) or not np.isfinite(a) or a<0:
                raise ValueError(f"Invalid {name}")
        if self.learning_rate==0 or self.l2==0 or self.shrink>1:
            raise ValueError("Require positive rate and ridge, shrink in [0,1]")
        if (self.mode not in ("axis","single","adaptive") or
                any(not isinstance(v,(bool,np.bool_)) for v in (self.guard,self.replay))):
            raise ValueError("Invalid mode or guard")
        return self.mode

    def _train(self,x,y,length,flags,valid=None):
        with threadpool_limits(limits=1,user_api="blas"):
            return self._grow(x,y,length,flags,valid)

    def _grow(self,x,y,length,mode,valid):
        center,scale = np.median(x,axis=0),x.std(axis=0)
        if (not np.isfinite(scale).all() or not np.isfinite(center).all() or
                np.any((scale==0.)&(x.max(axis=0)!=x.min(axis=0)))):
            raise ValueError("Rescale features before fitting")
        scale[scale==0.] = 1.
        # A median equal to the maximum would make every sign nonpositive.
        end = center==x.max(axis=0)
        center[end] = .5*x.min(axis=0)[end]+.5*center[end]
        z = np.ascontiguousarray((x-center)/scale)
        if not np.isfinite(z).all():
            raise ValueError("Invalid standardized features")
        bins,cuts = bin_columns(z,48)
        active = np.flatnonzero([len(c) for c in cuts])
        intercept = float(np.log((y.sum()+.5)/((1-y).sum()+.5)))
        f = np.full(len(x),intercept)
        if valid is not None:
            vx,vy = valid
            vz = np.ascontiguousarray((vx-center)/scale)
            if not np.isfinite(vz).all():
                raise ValueError("Invalid validation values")
            vf = np.full(len(vx),intercept)
        rng,draw,scan,features,more = map(np.random.default_rng,
                                        np.random.SeedSequence(self.random_state).spawn(5))
        m = min(len(x),16384)
        split = int(.7*m)
        trees,losses,best = [],[],0
        previous = np.empty(0,np.int64)
        for t in range(length):
            rows = rng.choice(len(x),m,replace=False)
            a,b = rows[:split],rows[split:]
            prob = expit(f)
            g,h = y-prob,np.maximum(prob*(1-prob),1e-6)
            if t==0:
                proposal = (_nomination(z,active,a,y,g,h,draw,scan,self.l2)
                            if mode=="adaptive" and self.depth>=2 else [])
                self.proposals_ = proposal
                grid,thresholds,sizes,kind,arity,cols,weights,pool,pair = _maps(
                    z,bins,cuts,active,more,proposal,mode)
            axes = features.permutation(active)[:max(1,int(np.ceil(.9*len(active))))]
            challengers = more.choice(pool,min(len(pool),24),replace=False)
            if self.replay and len(previous):
                fresh = challengers[~np.isin(challengers,previous)]
                challengers = np.concatenate((previous,fresh))[:len(challengers)]
            candidates = np.concatenate((axes,challengers))
            chosen,values,stats,paired = kernel.refine(
                grid,sizes,candidates,a,b,g,h,float(self.l2),self.depth,float(self.penalty),
                bool(self.guard and len(b)>=8),float(self.shrink),cols,arity,pair,8)
            ids = chosen[:,0]
            previous = np.unique(ids[(ids>=z.shape[1]) & (ids<len(kind)-len(pair))])
            cut = np.array([thresholds[j][k] for j,k in chosen],dtype=float)
            tree = AdaptiveTree(kind[ids],arity[ids],cols[ids],weights[ids],cut,
                                self.learning_rate*values,stats,paired)
            trees.append(tree)
            f += tree.predict_standardized(z)
            if valid is not None:
                vf += tree.predict_standardized(vz)
                losses.append(float(np.mean(np.logaddexp(0.,vf)-vy*vf)))
                if losses[-1]<losses[best]:
                    best = t
                if t-best>=self.patience:
                    break
        return center,scale,intercept,trees,np.asarray(losses)

    def explain(self,X,*,reference=None,groups=None):
        """One fixed-reference logit game per row, with optional grouped columns."""
        z = self._input(X)
        ref = self.center_ if reference is None else np.asarray(reference,dtype=float)
        if ref.shape!=self.center_.shape or not np.isfinite(ref).all():
            raise ValueError("Expected a finite reference row")
        g = np.arange(len(ref)) if groups is None else np.asarray(groups)
        if (g.shape!=ref.shape or g.dtype.kind not in "iu" or
                not np.array_equal(np.unique(g),np.arange(len(np.unique(g))))):
            raise ValueError("Expected consecutive integer group IDs from zero")
        g = g.astype(np.int64)
        r = (ref-self.center_)/self.scale_
        if not np.isfinite(r).all():
            raise ValueError("Nonfinite reference")
        out = np.zeros((len(z),int(g.max())+1))
        base = self.intercept_
        fractions = np.zeros((9,9))
        for n in range(1,9):
            for j in range(n):
                fractions[n,j] = 1./(n*comb(n-1,j))
        for tree in self.estimators_:
            base += tree.predict_standardized(r[None,:])[0]
            kernel.attribute(out,z,r,g,*tree.arrays(),fractions)
        return base,out
