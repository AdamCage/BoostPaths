"""Reference six-proposal CornerBoost procedure, exposing a single logit predictor."""
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .model import CornerBoost
from .vote import integrate
from ..canopy_paths.model import _matrix, _labels


def proposals(cap=1536,seed=251011):
    grid = ((8,.05,6.,1.),(8,.09,2.,1.),(6,.12,2.,1.),
            (3,.07,3.,.9),(6,.07,3.,1.),(3,.10,1.,1.))
    return [CornerBoost(n_estimators=cap,max_depth=d,learning_rate=eta,l2=l2,
                        subsample=s,colsample=s,random_state=seed).get_params()
            for d,eta,l2,s in grid]


def combine(values,w):
    return sum(a*values[i] for i,a in enumerate(w) if a>0.)


class CornerVote(ClassifierMixin,BaseEstimator):
    """Average a validation winner over class-preserving changes in row weight.

    trials is a count of ordered, completed fits. For each proposal fix its
    stopping time at the earliest validation minimum. Transfer within class,
    integrate the resulting model choice, and combine raw logits. The original
    validation scores are not an independent estimate of generalization.
    """
    def __init__(self,trials=6,n_estimators=1536,scale=1.,random_state=251011):
        self.trials = trials
        self.n_estimators = n_estimators
        self.scale = scale
        self.random_state = random_state

    def fit(self,X,y,*,eval_set):
        if (isinstance(self.trials,bool) or not isinstance(self.trials,Integral)
                or not 1<=self.trials<=6):
            raise ValueError("Choose one through six trials")
        x = _matrix(X)
        y = _labels(y,len(x))
        v,z = eval_set
        v = _matrix(v,x.shape[1])
        z = _labels(z,len(v))
        labels = np.unique(y)
        if len(labels)!=2 or not np.array_equal(np.unique(z),labels):
            raise ValueError("Both classes are needed in both sets")
        models = [CornerBoost(**p).fit(x,y,eval_set=(v,z))
                  for p in proposals(self.n_estimators,self.random_state)[:self.trials]]
        f = np.column_stack([m.decision_function(v) for m in models])
        vote = integrate(f,z==labels[1],self.scale)
        self.classes_,self.n_features_in_ = labels,x.shape[1]
        self.models_,self.weights_ = models,vote.weights
        self.validation_losses_ = vote.losses
        self.regret_,self.bound_,self.switches_ = vote.regret,vote.bound,vote.switches
        self.n_estimators_ = sum(m.n_estimators_ for m,w in zip(models,self.weights_) if w>0)
        return self

    def decision_function(self,X):
        check_is_fitted(self,"weights_")
        return sum(w*m.decision_function(X) for w,m in zip(self.weights_,self.models_) if w>0.)

    def predict_proba(self,X):
        p = expit(self.decision_function(X))
        return np.column_stack((1.-p,p))

    def predict(self,X):
        return self.classes_[(self.decision_function(X)>0.).astype(int)]

    def explain(self,X,*,reference,groups=None):
        check_is_fitted(self,"weights_")
        items = [(w,m.explain(X,reference=reference,groups=groups))
                 for w,m in zip(self.weights_,self.models_) if w>0.]
        return sum(w*b for w,(b,_) in items),sum(w*phi for w,(_,phi) in items)
