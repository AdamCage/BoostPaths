"""A single-ensemble, prefix-only switch for prediction. Calibration is offline."""
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import KFold

from .local_phase import GRID, _fit_weighted, _losses, _path, _pilot
from .phase_model import STEPS


def _prefix_features(p):
    t = len(p)-1
    mid = (t+1)//2
    z = p-p[0]
    if z.shape[-1]>1:
        z = z-z.mean(axis=-1,keepdims=True)
    dist = np.linalg.norm(z[[mid,t]],axis=-1)
    steps = np.diff(z[1::4],axis=0)
    length = np.linalg.norm(steps,axis=-1).sum(axis=0)
    bend = np.linalg.norm(np.diff(steps,axis=0),axis=-1).sum(axis=0)
    rough = np.divide(bend,length,out=np.zeros_like(length),where=length>0)
    return np.column_stack((dist[0],dist[1],np.linalg.norm(z[t]-z[mid],axis=1),rough))


class _Detector:
    def __init__(self,p,y,prior):
        self.losses = _losses(p,y)
        self.base = self.losses.mean(axis=0)
        self.global_time = int(GRID[self.base.argmin()])
        self.reference = {}
        self.prior = prior
        for t in GRID[1:-1]:
            f = _prefix_features(p[:t+1])
            scale = f.std(axis=0)
            scale[scale<=1e-14] = 1.
            self.reference[int(t)] = (f,scale)

    def update(self,p,tau):
        """Mutate undecided entries only. p ends at the current decision step."""
        t = len(p)-1
        if t==0:
            if self.global_time==0:
                tau[:] = 0
            return
        if t not in self.reference or not np.any(tau==STEPS):
            return
        ids = np.flatnonzero(tau==STEPS)
        ref,scale = self.reference[t]
        for start in range(0,len(ids),512):
            group = ids[start:start+512]
            feat = _prefix_features(p[:,group])
            diff = (feat[:,None]-ref[None])/scale
            kernel = np.exp(-.5*np.square(diff).sum(axis=-1))
            # The omitted normalizer is positive and identical across candidate times.
            scores = np.einsum("ij,jt->it",kernel,self.losses)+self.prior*self.base
            decision = GRID[scores.argmin(axis=1)]<=t
            tau[group[decision]] = t

    def times(self,p):
        times = np.full(p.shape[1],STEPS)
        for t in GRID[:-1]:
            self.update(p[:t+1],times)
        return times


def _oof(x,y,k,seed):
    paths = np.empty((STEPS+1,len(y),k))
    for j,(train,val) in enumerate(KFold(3,shuffle=True,random_state=seed).split(x)):
        paths[:,val] = _pilot(x[train],y[train],x[val],k,seed+10000000*(j+1))[:,len(train):]
    return paths


class SequentialPhaseBoost:
    """Learn a cross-fitted phase rule and apply it to a new row without a second pilot.

    No self-label is used to assign a training time. At inference an announced
    transition never moves back. This is not online fitting of model parameters.
    """

    def __init__(self,k,seed=0,shrink=.15,prior=24.):
        self.k = k
        self.seed = seed
        self.shrink = shrink
        self.prior = prior

    def fit(self,x,y):
        x = np.asarray(x,dtype=np.float32)
        y = np.asarray(y,dtype=float)
        if x.ndim!=2 or len(x)<18 or not x.shape[1] or y.shape!=(len(x),):
            raise ValueError("Expected finite 2D x and 1D y with at least 18 rows")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite training data")
        if not isinstance(self.k,(int,np.integer)) or self.k<1:
            raise ValueError("Expected k=1 for regression or number of classes")
        if not isinstance(self.seed,(int,np.integer)) or not 0<=self.seed<=2**32-32000000:
            raise ValueError("Invalid random seed")
        if not (0<self.shrink<=1 and 0<self.prior<np.inf):
            raise ValueError("shrink in (0,1] and positive finite prior required")
        k,seed = int(self.k),int(self.seed)
        if k>1:
            if np.any((y<0)|(y>=k)|(np.floor(y)!=y)):
                raise ValueError("Expected labels from 0 to k-1")
            y = y.astype(int)
            self.classes_ = np.arange(k)
        self.n_features_in_ = x.shape[1]
        self.initial_ = 0. if k>1 else float(y.mean())
        self.gain_ = float(self.shrink)
        self.grid_ = GRID.copy()
        p = _oof(x,y,k,seed)
        self.detector_ = _Detector(p,y,self.prior)
        self.global_transition_ = self.detector_.global_time
        self.train_transition_ = np.empty(len(y),dtype=int)
        self.fold_ = np.empty(len(y),dtype=int)
        for j,(train,val) in enumerate(KFold(3,shuffle=True,random_state=seed).split(x)):
            q = _oof(x[train],y[train],k,seed+100000*(j+1))
            inner = _Detector(q,y[train],self.prior)
            self.train_transition_[val] = inner.times(p[:,val])
            self.fold_[val] = j
        self.trees_ = _fit_weighted(x,y,k,seed,self.train_transition_,self.gain_)
        self._x = x.copy()
        return self

    def path_and_transition(self,x=None):
        """Return (scores including round zero, last full-rate round for each object)."""
        if not hasattr(self,"trees_"):
            raise ValueError("Fit the estimator first")
        if x is None:
            return (_path(self._x,self.trees_,self.k,self.initial_,self.train_transition_,self.gain_),
                    self.train_transition_.copy())
        x = np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or not len(x) or x.shape[1]!=self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Invalid query matrix")
        path = np.empty((STEPS+1,len(x),self.k))
        path[0] = self.initial_
        tau = np.full(len(x),STEPS)
        self.detector_.update(path[:1],tau)
        for t,tree in enumerate(self.trees_,1):
            delta = tree.predict(x).reshape(-1,self.k)
            path[t] = path[t-1]+np.where(t>tau,self.gain_,1.)[:,None]*delta
            self.detector_.update(path[:t+1],tau)
        return path,tau

    def path(self,x=None):
        return self.path_and_transition(x)[0]

    def transition(self,x=None):
        return self.path_and_transition(x)[1]

    def predict_proba(self,x):
        if self.k==1:
            raise ValueError("Regression has no class probabilities")
        return softmax(self.path(x)[-1],axis=1)

    def predict(self,x):
        z = self.path(x)[-1]
        return z[:,0] if self.k==1 else z.argmax(1)
