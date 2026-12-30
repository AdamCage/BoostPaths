"""TemplateBoost, level sharing with a price per local truth-table change."""
import math
from numbers import Real, Integral

import numpy as np

from ..canopy_paths import CanopyBoost
from ..canopy_paths.model import _matrix, _labels, _encode, _cuts
from ..canopy_paths.kernel import advance, predict
from .kernel import grow

MODES = ("template","corners","parity","common")


class TemplateBoost(CanopyBoost):
    """Two thresholds shared by a level with regularized local geometry.

    mode='template' selects a common corner or XOR template. A parent
    may take any nonconstant partition at edit_cost per changed cell,
    modulo branch reversal. edit_cost=0 makes the geometry free. Modes
    'corners', 'parity' and 'common' disable edits for ablation tests.

    levels_ contains active parents, anchor column and binned cut, partner
    column and cut, template mask (12 for axis only), axis and chosen
    scores, split and pair counts, reconstructed objective, number of
    modified parents, changed cells, partner-only cuts and changed pairs.
    All arrays refer to the validation-selected prefix when eval_set is used.
    """
    def __init__(self,n_estimators=1536,max_depth=8,learning_rate=.05,
                 min_leaf=8,l2=6.,max_bins=128,mode="template",patience=50,
                 interaction=1.,edit_cost=2.,logit_l2=.05):
        self.edit_cost = edit_cost
        self.logit_l2 = logit_l2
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
        for v in (self.edit_cost,self.interaction,self.logit_l2):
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
            raise ValueError("TemplateBoost requires binary targets")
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
                     np.empty((p,bins,5)),np.empty((2,m,3),np.int64),np.empty((m,2)))
        levels = np.zeros((self.n_estimators,d,15))
        best,keep,curve = np.inf,int(self.n_estimators),[]
        fee = float(self.interaction*2.*math.log(5*max(1,p-1)))
        mode = MODES.index(self.mode)
        price = float(self.edit_cost) if mode==0 else -1.
        stabilizer = float(self.logit_l2/math.sqrt(n))
        for t in range(int(self.n_estimators)):
            grow(x,sizes,y,raw,rules[t],values[t],float(self.l2),int(self.min_leaf),
                 float(self.learning_rate),mode,fee,price,
                 workspace,levels[t],d,start,stabilizer)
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
