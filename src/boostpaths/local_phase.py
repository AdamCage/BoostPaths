"""Local regularisation of boosting via nested cross-fitted estimates of stopping times.

fit() uses labelled training rows only. A complete unpenalised pilot is required
at prediction time. The assigned time is a policy for a second, weighted fit,
not a causal stopping time of an online learner. One tree updates all classes.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from .phase_model import STEPS, fit_path

GRID = np.r_[0, 1:STEPS+1:4]
_GRID = {int(t): i for i,t in enumerate(GRID)}
_FITTED = ("local", "global", "matched", "shuffle", "fixed")
MODES = _FITTED + ("plain", "cv", "post", "hard", "post_global")


def _features(path):
    """Four label-free statistics of a pilot path, invariant to class permutation."""
    z = path-path[0:1]
    if z.shape[-1] > 1:
        z = z-z.mean(axis=-1, keepdims=True)
    dist = np.linalg.norm(z[[17,33,65]], axis=-1)
    steps = np.diff(z[1::4],axis=0)
    length = np.linalg.norm(steps,axis=-1).sum(axis=0)
    bend = np.linalg.norm(np.diff(steps,axis=0),axis=-1).sum(axis=0)
    h = np.divide(bend,length,out=np.zeros_like(length),where=length>0)
    return np.column_stack((dist[0],dist[1],np.linalg.norm(z[-1]-z[33],axis=1),h))


def _losses(path, y):
    p = path[GRID]
    if p.shape[-1]==1:
        losses = (p[...,0]-y)**2
    else:
        losses = logsumexp(p,axis=-1)-p[:,np.arange(len(y)),y]
    return (losses-losses[0]).T


@dataclass
class _RiskRule:
    features: np.ndarray
    losses: np.ndarray
    scale: np.ndarray
    prior: float

    @property
    def global_time(self):
        return int(GRID[self.losses.mean(axis=0).argmin()])

    def curve(self, path):
        query = _features(path)
        # Work in batches to keep memory O(n_train) for any query size.
        out = np.empty((len(query),len(GRID)))
        base = self.losses.mean(axis=0)
        for start in range(0,len(query),512):
            diff = (query[start:start+512,None]-self.features[None])/self.scale
            kernel = np.exp(-.5*np.sum(diff**2,axis=-1))
            risk = np.einsum("ij,jt->it",kernel,self.losses)
            out[start:start+len(kernel)] = (risk+self.prior*base)/(kernel.sum(1,keepdims=True)+self.prior)
        return out

    def times(self,path):
        return GRID[self.curve(path).argmin(axis=1)]


def _pilot(x,y,query,k,seed,**kw):
    return fit_path(x,y,query,k,"plain",seed,**kw)


def _rule(x,y,k,seed,prior):
    """Fit the entire risk rule on x,y only, including OOF feature scaling."""
    features = np.empty((len(y),4))
    losses = np.empty((len(y),len(GRID)))
    for j,(train,val) in enumerate(KFold(3,shuffle=True,random_state=seed).split(x)):
        p = _pilot(x[train],y[train],x[val],k,seed+10000000*(j+1))[:,len(train):]
        features[val] = _features(p)
        losses[val] = _losses(p,y[val])
    scale = features.std(axis=0)
    scale[scale<=1e-14] = 1.
    return _RiskRule(features,losses,scale,float(prior))


def _nested(x,y,k,seed,prior):
    """Reuse the outer pilot to score held-out rows and fit the final risk rule."""
    n = len(y)
    folds = np.empty(n,dtype=int)
    tau = np.empty(n,dtype=int)
    global_tau = np.empty_like(tau)
    features = np.empty((n,4))
    losses = np.empty((n,len(GRID)))
    local_curves = np.empty_like(losses)
    for j,(train,val) in enumerate(KFold(3,shuffle=True,random_state=seed).split(x)):
        folds[val] = j
        p = _pilot(x[train],y[train],x[val],k,seed+10000000*(j+1))[:,len(train):]
        inner = _rule(x[train],y[train],k,seed+100000*(j+1),prior)
        local_curves[val] = inner.curve(p)
        tau[val] = GRID[local_curves[val].argmin(axis=1)]
        global_tau[val] = inner.global_time
        features[val] = _features(p)
        losses[val] = _losses(p,y[val])
    scale = features.std(axis=0)
    scale[scale<=1e-14] = 1.
    final = _RiskRule(features,losses,scale,float(prior))
    return final,folds,tau,global_tau,local_curves


def _fit_weighted(x,y,k,seed,tau,shrink):
    """Fit one weighted tree per round. The same row multiplier acts on its update."""
    n = len(y)
    target = np.eye(k)[y] if k>1 else y[:,None]
    score = np.zeros_like(target,dtype=float)
    if k==1:
        score[:] = y.mean()
    trees = []
    for t in range(1,STEPS+1):
        g = np.where(t>tau,shrink,1.)
        w = (.08*k)*(target-(softmax(score,axis=1) if k>1 else score))
        tree = DecisionTreeRegressor(max_depth=2,min_samples_leaf=6,random_state=seed+t)
        tree.fit(x,w,sample_weight=None if g.min()==g.max() else g)
        score += g[:,None]*tree.predict(x).reshape(-1,k)
        trees.append(tree)
    return trees


def _path(x,trees,k,initial,tau=None,shrink=1.):
    path = np.empty((STEPS+1,len(x),k),dtype=float)
    path[0] = initial
    for t,tree in enumerate(trees,1):
        v = tree.predict(x).reshape(-1,k)
        if tau is not None:
            v *= np.where(t>tau,shrink,1.)[:,None]
        path[t] = path[t-1]+v
    return path


def _post(pilot,tau,c):
    t = np.arange(STEPS+1)[:,None]
    anchor = pilot[np.minimum(t,tau),np.arange(len(tau))[None,:]]
    return anchor+c*(pilot-anchor)


class LocalPhaseBoost:
    """Research estimator for regression (k=1) or classes numbered 0,...,k-1.

    transition(x) returns the last ordinary round for each new row. With no
    arguments, transition() and path() use the nested out-of-fold training gates.
    path(x_train) instead treats x_train as fresh inference inputs. The shuffle
    control is batch-dependent and must never be used for deployment.
    """

    def __init__(self,k,seed=0,shrink=.15,prior=24.,*,controls=True):
        self.k = k
        self.seed = seed
        self.shrink = shrink
        self.prior = prior
        self.controls = controls

    def fit(self,x,y):
        if not isinstance(self.k,(int,np.integer)) or self.k<1:
            raise ValueError("k=1 for regression or integer number of classes >=2")
        if not isinstance(self.seed,(int,np.integer)) or not 0<=self.seed<=2**32-32000000:
            raise ValueError("seed must allow all internal random states")
        if not (0<self.shrink<=1 and 0<self.prior<np.inf):
            raise ValueError("shrink in (0,1] and positive finite prior required")
        x = np.asarray(x,dtype=np.float32)
        y = np.asarray(y,dtype=float)
        if x.ndim!=2 or len(x)<18 or not x.shape[1] or y.shape!=(len(x),):
            raise ValueError("Need at least 18 rows, 2D x and 1D y")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite training data")
        k,seed = int(self.k),int(self.seed)
        if k>1:
            if np.any((y<0)|(y>=k)|(np.floor(y)!=y)):
                raise ValueError("Expected labels in 0..k-1")
            y = y.astype(int)
            self.classes_ = np.arange(k)
        self.n_features_in_ = x.shape[1]
        self._x = x.copy()
        self.initial_ = 0. if k>1 else float(y.mean())
        self.gain_ = float(self.shrink)
        rule,folds,tau,glob,curves = _nested(x,y,k,seed,self.prior)
        self.rule_ = rule
        self.fold_ = folds
        self.train_transition_ = tau
        self.train_risk_curve_ = curves
        self.global_transition_ = rule.global_time
        self.matched_transition_ = glob
        self.grid_ = GRID.copy()
        permuted = tau.copy()
        for j in range(3):
            idx = np.flatnonzero(folds==j)
            permuted[idx] = np.random.default_rng([seed,239,j]).permutation(tau[idx])
        self._training = {"local":tau,"global":np.full(len(x),rule.global_time),
                          "matched":glob,"fixed":np.full(len(x),33),"shuffle":permuted}
        pilot = []
        _pilot(x,y,x[:0],k,seed,observer=lambda _,tree:pilot.append(tree))
        self.pilot_ = pilot
        self.trees_ = {mode:_fit_weighted(x,y,k,seed,self._training[mode],self.gain_)
                       for mode in (_FITTED if self.controls else ("local",))}
        return self

    def _query(self,x):
        if not hasattr(self,"trees_"):
            raise ValueError("Fit the estimator first")
        if x is None:
            return self._x
        x = np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=self.n_features_in_ or not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid query matrix")
        return x

    def risk_curve(self,x=None):
        """Relative expected loss vs t=0 on grid_, estimated by OOF pilot paths."""
        features = self._query(x)
        if x is None:
            return self.train_risk_curve_.copy()
        return self.rule_.curve(_path(features,self.pilot_,self.k,self.initial_))

    def transition(self,x=None):
        return GRID[self.risk_curve(x).argmin(axis=1)]

    def paths(self,x=None,modes=None):
        query = self._query(x)
        if modes is None:
            modes = MODES if self.controls else ("local","plain","cv","post","hard","post_global")
        modes = tuple(modes)
        if any(m not in MODES or m in _FITTED and m not in self.trees_ for m in modes):
            raise ValueError("Unknown or disabled control")
        p = _path(query,self.pilot_,self.k,self.initial_)
        tau = self.train_transition_ if x is None else self.rule_.times(p)
        glob = np.full(len(query),self.global_transition_)
        result = {}
        for mode in modes:
            if mode=="plain":
                result[mode] = p
            elif mode in ("hard","cv","post","post_global"):
                result[mode] = _post(p,glob if mode in ("cv","post_global") else tau,
                                     0. if mode in ("hard","cv") else self.gain_)
            else:
                if x is None:
                    assigned = self._training[mode]
                elif mode=="fixed":
                    assigned = np.full(len(query),33)
                elif mode in ("global","matched"):
                    assigned = glob
                elif mode=="shuffle":
                    assigned = np.roll(tau,len(query)//2)
                else:
                    assigned = tau
                result[mode] = _path(query,self.trees_[mode],self.k,self.initial_,assigned,self.gain_)
        return result

    def path(self,x=None,mode="local"):
        return self.paths(x,(mode,))[mode]

    def predict_proba(self,x):
        if self.k==1:
            raise ValueError("Regression has no class probabilities")
        return softmax(self.path(x)[-1],axis=1)

    def predict(self,x):
        score = self.path(x)[-1]
        return score[:,0] if self.k==1 else score.argmax(1)
