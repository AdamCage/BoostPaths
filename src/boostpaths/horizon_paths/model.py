"""Choose one local-gate ensemble and keep its reference explanations."""
from numbers import Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from boostpaths.canopy_paths import CanopyBoost
from boostpaths.canopy_paths.model import _matrix, _labels
from .radius import ReferencePanel


SETTINGS = (("canopy",6,.12),("canopy",8,.09),("free",6,.12),("free",8,.09))


def choose(curves):
    """First smallest loss across trials, then first minimum within the winner."""
    if len(curves)!=len(SETTINGS):
        raise ValueError("Four validation paths are required")
    entries = []
    for i,curve in enumerate(curves):
        z = np.asarray(curve,dtype=float)
        if z.ndim!=1 or not z.size or not np.isfinite(z).all() or np.any(z<0.):
            raise ValueError("Expected finite nonnegative validation losses")
        step = int(z.argmin())
        entries.append((float(z[step]),i,step+1))
    return min(entries)


def _split(y,validation,fraction,seed):
    if validation is None:
        if isinstance(fraction,bool) or not isinstance(fraction,Real) or not 0.<fraction<1.:
            raise ValueError("validation_fraction must be between zero and one")
        tr,va = train_test_split(np.arange(len(y)),test_size=float(fraction),
                                 stratify=y,random_state=seed)
        return np.sort(tr),np.sort(va)
    va = np.asarray(validation)
    if (va.ndim!=1 or va.dtype.kind not in "iu" or not 0<len(va)<len(y)
            or np.min(va)<0 or np.max(va)>=len(y) or len(np.unique(va))!=len(va)):
        raise ValueError("Provide unique integer validation indices inside the training set")
    va = np.sort(va.astype(np.intp))
    return np.delete(np.arange(len(y)),va),va


class AdaptiveCanopyBoost(ClassifierMixin,BaseEstimator):
    """Binary classification on finite numeric features.

    Four single-model candidates differ in depth, rate and whether a charge is
    applied to two-feature conditions. One validation split chooses a candidate
    and a stopping time. The final ensemble is retrained on all rows of fit().
    Pass validation_indices for grouped or temporal validation. Test rows must
    remain outside fit(). Set random_state for reproducible stratified splits.
    """
    def __init__(self,n_estimators=1536,*,patience=50,validation_fraction=.2,random_state=0):
        self.n_estimators = n_estimators
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def _candidate(self,i,steps):
        mode,depth,rate = SETTINGS[i]
        return CanopyBoost(n_estimators=steps,patience=self.patience,
                           mode=mode,max_depth=depth,learning_rate=rate)

    def fit(self,X,y,*,validation_indices=None):
        X = _matrix(X)
        y = _labels(y,len(X))
        if np.unique(y).size!=2:
            raise ValueError("Expected two classes")
        tr,va = _split(y,validation_indices,self.validation_fraction,self.random_state)
        if np.unique(y[tr]).size!=2:
            raise ValueError("Both classes must be present in inner training")
        a,b,valid = X[tr],y[tr],(X[va],y[va])
        curves = []
        for i in range(len(SETTINGS)):
            estimator = self._candidate(i,self.n_estimators)
            estimator.fit(a,b,eval_set=valid)
            curves.append(estimator.validation_curve_.copy())
        loss,choice,rounds = choose(curves)
        model = self._candidate(choice,rounds).fit(X,y)
        self.n_features_in_,self.classes_ = model.n_features_in_,model.classes_
        self.validation_curves_,self.validation_loss_ = tuple(curves),loss
        self.choice_,self.n_estimators_ = choice,rounds
        self.mode_,self.max_depth_,self.learning_rate_ = SETTINGS[choice]
        self.model_ = model
        return self

    def decision_function(self,X):
        check_is_fitted(self,"model_")
        return self.model_.decision_function(X)

    def predict_proba(self,X):
        check_is_fitted(self,"model_")
        return self.model_.predict_proba(X)

    def predict(self,X):
        check_is_fitted(self,"model_")
        return self.model_.predict(X)

    def explain(self,X,*,reference,groups=None):
        """Return the raw-score baseline and exact single-reference Shapley values."""
        check_is_fitted(self,"model_")
        return self.model_.explain(X,reference=reference,groups=groups)

    def audit(self,X,*,references,m,k=3,fixed=True,groups=None,slack=0.):
        """Return (baseline, mean contributions, signed top-k boundaries).

        The baseline averages the first m rows. Remaining rows are reserves.
        Each boundary concerns a separate input, with baseline fixed by default.
        """
        check_is_fitted(self,"model_")
        refs = _matrix(references,self.n_features_in_)
        parts = [self.explain(X,reference=row,groups=groups) for row in refs]
        bases = np.array([b for b,_ in parts])
        panel = ReferencePanel(bases,m,fixed=fixed)
        values = np.stack([phi for _,phi in parts])
        boundaries = [panel.boundary(row,k=k,slack=slack) for row in values.transpose(1,0,2)]
        return float(bases[:m].mean()),values[:m].mean(axis=0),boundaries
