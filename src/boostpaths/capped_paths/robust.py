"""Reference and calibration sensitivity of explanations of an already fitted RelayBoost."""
from copy import copy
from dataclasses import dataclass

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ..canopy_paths.model import _matrix, _labels
from .model import components, basis, design
from .joint import joint_boundary


def attribution_basis(original,sample,references):
    """Return logit Shapley values for (total, first-pair, tail) by reference.

    A path occurrence is not a new player. Even the tail component is a
    function of all routing decisions, including earlier fields.
    """
    refs = _matrix(references,original.n_features_in_)
    def block(values):
        part = copy(original)
        part.intercept_ = 0.
        part.values_ = values
        return np.stack([part.explain(sample,reference=r)[1] for r in refs])
    first,tail = components(original.rules_,original.values_)
    return np.stack([block(z) for z in (original.values_,first,tail)],axis=-1)


@dataclass
class Profile:
    raw: np.ndarray
    labels: np.ndarray
    design: np.ndarray
    theta: np.ndarray
    nominal: np.ndarray
    phi: np.ndarray

    def audit(self, *, fraction=0., fixed=True, k=3, slack=1.e-10):
        """One result per input. Fixed conserves the original reference logit.

        The cap must not exceed the initial mass of one reference. The
        optimization changes the calibration, never the chosen tree shapes.
        """
        return [joint_boundary(self.raw,self.labels,self.design,self.theta,f,
                               fraction=fraction,baseline=self.nominal if fixed else None,
                               k=k,slack=slack) for f in self.phi.transpose(1,0,2,3)]

    def contributions(self):
        return self.phi@np.r_[1.+self.theta[1],self.theta[2:]]


def from_path(path,model,validation,labels,sample,references):
    """Profile a retained Flat path and its compiled four-coefficient version."""
    v = _matrix(validation,path.n_features_in_)
    y = _labels(labels,len(v))
    sample = _matrix(sample,path.n_features_in_)
    refs = _matrix(references,path.n_features_in_)
    if model.correction_.shape!=(4,) or len(refs)%2 or not np.isin(y,path.classes_).all():
        raise ValueError("Expected Relay calibration, paired references and known labels")
    raw = path.decision_function(v)
    x = design(raw,path.intercept_,basis(path,v))
    theta = model.correction_.copy()
    check = raw+x@theta
    if not np.allclose(check,model.decision_function(v),rtol=0.,atol=1.e-8):
        raise ValueError("Compiled model mismatch")
    phi = attribution_basis(path,sample,refs)
    return Profile(raw,(y==path.classes_[1]).astype(int),x,theta,model.decision_function(refs),phi)


def profile(estimator,validation,labels,sample,references):
    """Use exactly the validation rows that established the original correction.

    Supplying different data changes the optimization problem. This function
    checks stationarity but cannot prove row identity. The returned object
    contains validation labels and is intended for local use only.
    """
    check_is_fitted(estimator,"model_")
    if estimator.calibration!="relay" or estimator.diagnostics_ is None:
        raise ValueError("Expected a calibrated RelayBoost")
    from .model import solve
    p = from_path(estimator.original_,estimator.model_,validation,labels,sample,references)
    theta,d = solve(p.raw,p.labels,p.design)
    if not np.allclose(theta,p.theta,rtol=0.,atol=1.e-7) or abs(d["cost"]-estimator.diagnostics_["cost"])>1.e-6:
        raise ValueError("Different calibration problem")
    return p
