"""Calibrate centered jumps at and below the first two-field decision.

Training a Flat path uses study 245. The disjoint pieces come from differences
of the scores stored at actual tree nodes, never from an attribution proxy.
"""
from copy import copy
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.utils.validation import check_is_fitted

from ..direction_kernel import njit
from ..angle_paths import AnglePath
from ..canopy_paths.kernel import predict
from ..canopy_paths.model import _matrix, _labels, _encode
from ..horizon_paths import AdaptiveCanopyBoost
from ..horizon_paths.model import _split

# depth, learning rate, jump penalty, minimum leaf size, bins
GRID = ((8,.09,2.,16,128), (6,.12,2.,16,128), (8,.05,6.,16,128),
        (4,.07,6.,16,128), (6,.07,2.,16,128), (8,.09,6.,16,128),
        (5,.09,1.,8,64), (7,.06,3.,8,128), (6,.05,12.,32,128),
        (8,.07,1.,8,64), (4,.13,1.,8,64), (7,.04,6.,16,256))
PRECISION = (16.,16.,64.,64.)


def settings(i, rounds=1536, mode="flat"):
    depth,rate,reg,leaf,bins = GRID[i]
    return dict(n_estimators=rounds,max_depth=depth,learning_rate=rate,l2=reg,
                min_leaf=leaf,max_bins=bins,mode=mode,patience=50)


@njit(cache=True)
def components(rules, values):
    """Two additional score tables for the SAME routes as the original.

    At node k, first[k] is the increment paid on crossing the first pair.
    tail[k] contains all increments strictly below it. The difference between
    values[k] and their sum includes the root score and all earlier jumps.
    """
    first = np.zeros_like(values)
    tail = np.zeros_like(values)
    seen = np.zeros(values.shape[1],dtype=np.bool_)
    for t in range(len(rules)):
        seen[0] = False
        for parent in range(rules.shape[1]):
            kind = rules[t,parent,4]
            if kind < 0:
                continue
            for child in (2*parent+1, 2*parent+2):
                change = values[t,child]-values[t,parent]
                seen[child] = seen[parent] or kind!=12
                if seen[parent]:
                    first[t,child] = first[t,parent]
                    tail[t,child] = tail[t,parent]+change
                elif kind!=12:
                    first[t,child] = change
    return first,tail


def basis(path, x, tables=None):
    """Return n by 3 contributions before, on and after the first pair."""
    check_is_fitted(path,"rules_")
    rows = _encode(_matrix(x,path.n_features_in_),path.thresholds_)
    if tables is None:
        tables = components(path.rules_, path.values_)
    total,first,tail = (predict(rows,0.,path.rules_,vals) for vals in (path.values_,*tables))
    return np.column_stack((total-first-tail,first,tail))


def design(raw, prior, parts=None):
    """Columns are constant, total change from training prior, first and tail."""
    u = np.asarray(raw,dtype=float)
    if u.ndim!=1 or not u.size or not np.isfinite(u).all() or not np.isfinite(prior):
        raise ValueError("Invalid raw prediction or offset")
    x = np.column_stack((np.ones(len(u)),u-prior))
    if parts is not None:
        p = _matrix(parts,3)
        if p.shape[0]!=len(u) or not np.allclose(p.sum(axis=1),x[:,1],rtol=1.e-10,atol=1.e-9):
            raise ValueError("Inconsistent component scores")
        x = np.column_stack((x,p[:,1:]))
    return x


def solve(raw, y, x):
    """Minimize summed logistic loss plus a diagonal ridge on corrections."""
    x = _matrix(x)
    n,k = x.shape
    y = _labels(y,n)
    raw = np.asarray(raw,dtype=float)
    if (k not in (2,4) or raw.shape!=(n,) or not np.isfinite(raw).all()
            or not np.isin(y,[0,1]).all()):
        raise ValueError("Expected finite scores and binary responses")
    ridge = np.asarray(PRECISION[:k])
    sign = 1.-2.*y
    theta = np.zeros(k)

    def cost(b):
        return np.logaddexp(0.,sign*(raw+x@b)).sum()+.5*np.dot(ridge,b*b)

    start = value = cost(theta)
    for it in range(80):
        z = raw+x@theta
        p = expit(z)
        g = x.T@(p-y)+ridge*theta
        h = x.T@((p*expit(-z))[:,None]*x)+np.diag(ridge)
        step = np.linalg.solve(h,g)
        if np.max(np.abs(g)/np.sqrt(ridge))<=1.e-7:
            break
        # The second branch handles sub-ulp improvements near the minimum.
        scale = 1.
        for _ in range(50):
            candidate = theta-scale*step
            q = cost(candidate)
            if q <= value-.0001*scale*(g@step)+2.e-15*max(1.,value):
                theta,value = candidate,q
                break
            scale *= .5
        else:
            raise ArithmeticError("No descent step")
    else:
        raise ArithmeticError("Calibration did not converge")
    return theta,dict(steps=it,prior=float(start),cost=float(value),
                      gap=float(.5*np.dot(g/ridge,g)))


def compile_path(path, theta, tables=None):
    """Reuse the routing and rewrite the score array. No extra inference path."""
    check_is_fitted(path,"values_")
    b = np.asarray(theta,dtype=float)
    if b.shape not in ((2,),(4,)) or not np.isfinite(b).all():
        raise ValueError("Expected two or four finite corrections")
    out = copy(path)
    out.intercept_ = path.intercept_+b[0]
    out.values_ = (1.+b[1])*path.values_
    if len(b)==4:
        first,tail = components(path.rules_,path.values_) if tables is None else tables
        out.values_ += b[2]*first+b[3]*tail
    out.correction_ = b.copy()
    return out


class RelayBoost(AdaptiveCanopyBoost):
    """A validation-selected Flat ensemble with optional path calibration.

    The retained model uses training rows only for the split search. Validation
    chooses a path length and hyperparameters, then estimates its correction.
    The held-out test is never an argument to fit(). Use validation_indices
    for grouped or ordered data. trials selects a prefix of the fixed grid.
    """
    def __init__(self,n_estimators=1536,*,trials=3,calibration="relay",
                 validation_fraction=.2,random_state=0):
        super().__init__(n_estimators=n_estimators,patience=50,
                         validation_fraction=validation_fraction,random_state=random_state)
        self.trials = trials
        self.calibration = calibration

    def fit(self,X,y,*,validation_indices=None):
        if (self.calibration not in ("raw","global","relay")
                or not isinstance(self.trials,Integral) or isinstance(self.trials,bool)
                or not 1<=self.trials<=len(GRID)):
            raise ValueError("Invalid calibration or trial count")
        X = _matrix(X)
        y = _labels(y,len(X))
        tr,va = _split(y,validation_indices,self.validation_fraction,self.random_state)
        a,b,v = X[tr],y[tr],X[va]
        curves = []
        best = np.inf
        for i in range(self.trials):
            path = AnglePath(**settings(i,self.n_estimators)).fit(a,b,eval_set=(v,y[va]))
            curves.append(path.validation_curve_.copy())
            score = curves[-1].min()
            if not np.isfinite(curves[-1]).all():
                raise ArithmeticError("Nonfinite validation loss")
            if score<best:
                winner,best,index = path,float(score),i
        parts = None
        fitted = winner
        theta,diagnosis = np.zeros(2),None
        if self.calibration!="raw":
            if self.calibration=="relay":
                parts = basis(winner,v)
            raw = winner.decision_function(v)
            x = design(raw,winner.intercept_,parts)
            theta,diagnosis = solve(raw,(y[va]==winner.classes_[1]).astype(int),x)
            fitted = compile_path(winner,theta)
        self.n_features_in_,self.classes_ = winner.n_features_in_,winner.classes_
        self.validation_curves_,self.validation_loss_ = tuple(curves),best
        self.choice_,self.n_estimators_ = index,winner.n_estimators_
        self.correction_,self.diagnostics_ = theta,diagnosis
        self.original_,self.model_ = winner,fitted
        return self

    def decompose(self,X):
        """Unadjusted (before, first pair, later) logits and their multipliers."""
        check_is_fitted(self,"original_")
        theta = self.correction_
        multipliers = np.full(3,1.+theta[1])
        if len(theta)==4:
            multipliers[1:] += theta[2:]
        return self.model_.intercept_,basis(self.original_,X),multipliers
