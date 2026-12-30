"""Shared axis or shared corner. Optional subsampling of rows and columns."""
import math
from numbers import Real, Integral

import numpy as np

from ..canopy_paths import CanopyBoost
from ..canopy_paths.model import _matrix, _labels, _encode, _cuts
from ..canopy_paths.kernel import advance, predict
from .kernel import grow

class CornerBoost(CanopyBoost):
    """Newton boosting with an axis anchor and a common quadrant test.

    Rows and columns can be subsampled without replacement per tree.
    At full sampling this is equivalent to TemplateBoost(mode='corners').
    The opening price retains the factor five for direct comparison.
    The columns of levels_ give parent count, anchor column and binned
    cut, partner column and cut, mask, axis and chosen scores, split
    and pair counts, and the reconstructed objective.
    """
    def __init__(self,n_estimators=1536,max_depth=8,learning_rate=.05,
                 min_leaf=8,l2=6.,max_bins=128,patience=50,interaction=1.,
                 logit_l2=.05,subsample=1.,colsample=1.,random_state=251011):
        self.subsample = subsample
        self.colsample = colsample
        self.random_state = random_state
        self.logit_l2 = logit_l2
        self.interaction = interaction
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_leaf = min_leaf
        self.l2 = l2
        self.max_bins = max_bins
        self.patience = patience

    def _check(self):
        for v in (self.n_estimators,self.max_depth,self.min_leaf,self.max_bins,self.patience):
            if isinstance(v,bool) or not isinstance(v,Integral) or v<1:
                raise ValueError("Expected positive integer settings")
        if self.max_depth>10 or not 2<=self.max_bins<=256:
            raise ValueError("Depth over 10 or bin count outside [2,256]")
        for v in (self.l2,self.learning_rate):
            if not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) or v<=0.:
                raise ValueError("Regularization and learning rate must be finite and positive")
        if not isinstance(self.random_state,Integral) or isinstance(self.random_state,bool) or self.random_state<0:
            raise ValueError("Invalid seed")
        for v in (self.subsample,self.colsample):
            if isinstance(v,bool) or not isinstance(v,Real) or not 0.<v<=1.:
                raise ValueError("Expected sampling fraction in (0,1]")
        for v in (self.interaction,self.logit_l2):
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
            raise ValueError("CornerBoost requires binary targets")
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
        m = max(1,min(1<<(d-1),n//(2*self.min_leaf)))
        bins = int(sizes.max())+1
        workspace = (np.empty((2,p,bins,3)),np.empty((p,bins)),
                     np.empty((p,bins,4)),np.empty((2,m,3),np.int64),np.empty((m,2)))
        levels = np.zeros((self.n_estimators,d,11))
        best,keep,curve = np.inf,int(self.n_estimators),[]
        fee = float(self.interaction*2.*math.log(5*max(1,p-1)))
        rng = np.random.default_rng(self.random_state)
        count = max(1,int(math.ceil(n*self.subsample)))
        cols = max(1,int(math.ceil(p*self.colsample)))
        stabilizer = float(self.logit_l2/math.sqrt(n))
        for t in range(int(self.n_estimators)):
            rows = np.arange(n,dtype=np.int64)
            if count<n:
                rows = np.sort(rng.choice(n,count,replace=False)).astype(np.int64)
            active = sizes
            if cols<p:
                active = sizes.copy()
                allowed = np.ones(p,dtype=bool)
                allowed[rng.choice(p,p-cols,replace=False)] = False
                active[~allowed] = 0
            default_axis = 0 if cols==p else int(np.argmax(allowed))
            work = raw if count==n else raw.copy()
            grow(x,active,y,work,rules[t],values[t],float(self.l2),int(self.min_leaf),
                 float(self.learning_rate),fee,default_axis,
                 workspace,levels[t],d,start,stabilizer,rows)
            if count<n:
                raw += predict(x,0.,rules[t:t+1],values[t:t+1])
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
        self.stabilizer_,self.fee_ = stabilizer,fee
        self.workspace_bytes_ = sum(z.nbytes for z in workspace)
        return self
