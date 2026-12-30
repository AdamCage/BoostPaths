"""A common cut, partially shared jumps and priced node-level alternatives."""
import math
from numbers import Real, Integral

import numpy as np

from ..canopy_paths import CanopyBoost
from ..canopy_paths.model import _matrix, _labels, _encode, _cuts
from ..canopy_paths.kernel import advance, predict
from .kernel import grow

MODES = ("shared","pooled","axis","joint","rigid","delayed")


class PooledBoost(CanopyBoost):
    """Binary classification with a level-wide Newton jump and local exceptions.

    'shared' uses a level-wide cut with free node-specific jumps. 'pooled'
    couples those jumps around one fitted value. 'axis' also admits local
    thresholds. 'joint' adds charged corners and exclusive-or alternatives.
    'rigid' requires equality of the shared jumps. 'delayed' chooses the
    common cut by uncoupled scores before fitting the participating set.
    Each parent can also terminate. logit_l2 adds a per-row quadratic penalty
    toward the initial log odds with curvature logit_l2/sqrt(n). With an
    eval_set keep the first minimum of the unpenalized validation loss.
    """
    def __init__(self,n_estimators=1536,max_depth=8,learning_rate=.05,
                 min_leaf=8,l2=6.,max_bins=128,mode="joint",patience=50,
                 coupling=4.,exception=6.,interaction=1.,logit_l2=.05):
        self.logit_l2 = logit_l2
        self.coupling = coupling
        self.exception = exception
        self.interaction = interaction
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_leaf = min_leaf
        self.l2 = l2
        self.max_bins = max_bins
        self.mode = mode
        self.patience = patience

    def _check(self):
        for v in (self.n_estimators,self.max_depth,self.min_leaf,self.max_bins,self.patience):
            if isinstance(v,bool) or not isinstance(v,Integral) or v<1:
                raise ValueError("Expected positive integer settings")
        if self.max_depth>10 or not 2<=self.max_bins<=256 or self.mode not in MODES:
            raise ValueError("Unknown mode, depth over 10 or bin count outside [2,256]")
        for v in (self.l2,self.learning_rate):
            if not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) or v<=0.:
                raise ValueError("Regularization and learning rate must be finite and positive")
        for v in (self.coupling,self.exception,self.interaction,self.logit_l2):
            if not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) or v<0.:
                raise ValueError("Penalty scales must be finite and nonnegative")
        if self.learning_rate>1.:
            raise ValueError("Learning rate above one")

    def fit(self, X, y, *, eval_set=None):
        self._check()
        X = _matrix(X)
        n,p = X.shape
        y = _labels(y,n)
        labels = np.unique(y)
        if len(labels)!=2:
            raise ValueError("PooledBoost requires binary targets")
        y = (y==labels[1]).astype(np.float64)
        cuts = tuple(_cuts(X[:,j],self.max_bins) for j in range(p))
        x = _encode(X,cuts)
        sizes = np.array([len(c) for c in cuts],dtype=np.int32)
        d = int(self.max_depth)
        limit = (1<<d)-1
        rules = np.full((self.n_estimators,limit,5),-1,dtype=np.int32)
        values = np.zeros((self.n_estimators,2*limit+1))
        start = math.log(y.sum()/(n-y.sum()))
        raw = np.full(n,start)
        if eval_set is not None:
            v,z = eval_set
            v = _encode(_matrix(v,p),cuts)
            z = _labels(z,len(v))
            if not np.isin(z,labels).all():
                raise ValueError("Unknown validation class")
            z = (z==labels[1]).astype(np.float64)
            check = np.full(len(v),start)
        hist = np.empty((p,int(sizes.max())+1,3))
        m = max(1,min(1<<(d-1),n//(2*self.min_leaf)))
        length = p*hist.shape[1]
        workspace = (hist,np.empty_like(hist),np.empty(length,np.int32),np.empty(length),
                     *(np.empty((length,m)) for _ in range(3)),np.empty(2*m),np.empty((2*m,3)))
        levels = np.zeros((self.n_estimators,d,10))
        selected = np.zeros(rules.shape[:2],dtype=np.bool_)
        best,keep,curve = np.inf,int(self.n_estimators),[]
        rho = 0. if self.mode=="shared" else float(self.coupling*self.l2)
        if self.mode=="rigid":
            rho = -1.  # Internal sentinel for the infinite coupling limit.
        price = float(self.exception*2.*math.log(max(2,p)))
        fee = float(self.interaction*2.*math.log(5*max(1,p-1)))
        stabilizer = float(self.logit_l2/math.sqrt(n))
        for t in range(int(self.n_estimators)):
            grow(x,sizes,y,raw,rules[t],values[t],float(self.l2),int(self.min_leaf),
                 float(self.learning_rate),rho,price,fee,self.mode in ("joint","rigid","delayed"),
                 self.mode not in ("shared","pooled"),workspace,levels[t],selected[t],d,start,stabilizer,self.mode=="delayed")
            if eval_set is not None:
                change = predict(v,0.,rules[t:t+1],values[t:t+1])
                loss = advance(check,change,z)
                curve.append(loss)
                if loss<best:
                    best,keep = loss,t+1
                if t+1-keep>=self.patience:
                    break
        self.n_features_in_,self.classes_ = p,labels
        self.intercept_,self.thresholds_ = start,cuts
        self.rules_,self.values_ = rules[:keep].copy(),values[:keep].copy()
        self.n_estimators_,self.evaluated_ = keep,t+1
        self.validation_curve_ = np.asarray(curve)
        self.levels_ = levels[:keep].copy()
        self.shared_ = selected[:keep].copy()
        self.stabilizer_ = stabilizer
        self.rho_,self.price_,self.fee_ = (math.inf if rho<0. else rho),price,fee
        return self

    def predict(self,X):
        logits = self.decision_function(X)
        return self.classes_[(logits>0.).astype(int)]
