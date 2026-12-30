"""Order nominal levels by the current residuals inside multivariate route construction."""
from numbers import Integral
import numpy as np
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data,check_is_fitted

from ..aligned_routes import AlignedRouteBoost
from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields
from ..contrast_kernel import bin_columns
from ..fork_table import coordinates
from ..ladder_fork import settings
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..ratio_boost import RatioBoost
from ..regularized_subtree import stabilize
from ..route_profiles import SHARED
from .codec import blocks,contracted,encode
from .ranks import path


def ranked_fit(core,x,y,classes,tr,val,groups,nominal,policy):
    """Select horizons on tr, then rebuild all level orders and gates on the refit."""
    recipe = settings("ladder")
    def train(rows,lengths,tune):
        grid,cuts = bin_columns(x[rows],core.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        coords = coordinates(sizes)
        valid = (_encode(x[val],cuts),y[val]) if tune else None
        result = []
        for i,(params,n,r) in enumerate(zip(recipe,lengths,SHARED,strict=True)):
            opt = RatioBoost(strategy=r.strategy,prior=r.prior,scale=r.scale,second=r.second)
            bias,seq,curve,stats = path(grid,sizes,coords,y[rows],core.random_state+i,
                                         int(n),params,opt,valid,r,nominal,policy)
            result.append(curve if tune else ((bias,cuts,sizes,seq),stats))
        return result

    curves = train(tr,[core.n_estimators]*6,True)
    rounds,_ = path_weights(curves,len(val))
    fits = train(slice(None),rounds,False)
    core.n_features_in_ = x.shape[1]
    core.estimators_ = [item[0] for item in fits]
    core.pruning_stats_ = np.stack([item[1] for item in fits])
    core.rules_ = SHARED
    core.classes_,core.center_ = classes,x.mean(axis=0)
    core.rounds_,core.validation_curves_ = rounds,curves
    core.validation_loss_ = np.array([c[n-1] for c,n in zip(curves,rounds,strict=True)])
    return stabilize(core,x,len(val),groups,core.allowance,core.threshold)


class FieldRouteBoost(ClassifierMixin,BaseEstimator):
    """Grouped one-hot fields can enter a multivariate split as one ranked operand.

    The first-appearance order is the compact control. The pilot and separate
    policies derive a new order every step from either the split-discovery
    sample or a disjoint sample. All policies use full-data refits.
    """
    def __init__(self, *, n_estimators=768, random_state=0, policy="separate"):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.policy = policy

    def fit(self,X,y,*,validation_indices=None,groups=None):
        for name in ("n_estimators","random_state"):
            v = getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Integral) or v<int(name=="n_estimators"):
                raise ValueError("Invalid "+name)
        if self.policy not in ("compact","pilot","separate"):
            raise ValueError("Unknown nominal ordering policy")
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,ids = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Expected binary labels")
        g = _fields(groups,x.shape[1])
        tr,val = CompactBoostSix(random_state=self.random_state)._split(ids,validation_indices)
        bodies = blocks(x[tr],g)
        nominal = np.array([len(b)>1 for b in bodies])
        z = encode(x,bodies)
        reduced = contracted(bodies,g)
        core = AlignedRouteBoost(n_estimators=self.n_estimators,random_state=self.random_state)
        if self.policy=="compact" or not nominal.any():
            core.fit(z,y,groups=reduced,validation_indices=val)
        else:
            ranked_fit(core,z,ids,classes,tr,val,reduced,nominal,self.policy)
        self.classes_,self.core_ = classes,core
        self.bodies_,self.nominal_,self.groups_ = bodies,nominal,g.copy()
        self.reference_ = x[tr[0]].copy()
        self.rounds_,self.weights_ = core.rounds_,core.weights_
        return self

    def _raw(self,X):
        check_is_fitted(self,"core_")
        return validate_data(self,X,reset=False,dtype=np.float64,order="C")

    def decision_function(self,X):
        x = self._raw(X)
        # Multiple active bits can occur in an intervention on individual columns.
        return self.core_.decision_function(encode(x,self.bodies_,strict=False))

    def predict_proba(self,X):
        x = self._raw(X)
        return self.core_.predict_proba(encode(x,self.bodies_,strict=False))

    def predict(self,X):
        return self.classes_[(self.decision_function(X)>0).astype(int)]

    def explain(self,X,*,reference=None,groups=None):
        """Explain the reference logit difference for valid encoded rows and references.

        Use groups=self.groups_ for original field effects. Without groups
        the game allows separate changes to each indicator. Interventions with
        two hot bits count as the all-zero level of that block.
        """
        x = self._raw(X)
        r = self.reference_ if reference is None else np.asarray(reference,dtype=float)
        if r.shape!=self.reference_.shape or not np.isfinite(r).all():
            raise ValueError("Expected a finite reference row")
        g = _fields(groups,x.shape[1])
        reduced = contracted(self.bodies_,g)
        z = encode(x,self.bodies_)
        ref = encode(r[None,:],self.bodies_)[0]
        if reduced is not None:
            return self.core_.explain(z,reference=ref,groups=reduced)
        from .effects import explain_columns
        return explain_columns(self.core_,self.bodies_,x,r,g)
