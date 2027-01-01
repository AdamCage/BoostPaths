"""Public estimator. All fitting choices are made without query rows."""
from __future__ import annotations

import hashlib
from numbers import Integral, Real
import time as clock
import warnings

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from . import _archive, _model
from ._schema import Schema
from ._split import prepare


def _loss(y, f):
    if f.shape != y.shape or not np.isfinite(f).all():
        raise ValueError("Invalid binary prediction")
    return float(np.mean(np.logaddexp(0., f) - y*f))


def _limit(n, p):
    import math
    return math.ceil(12 + .0015*n + .000115*n*p + .07*p)


def _seed(seed):
    if not isinstance(seed, Integral) or isinstance(seed, (bool, np.bool_)) or not 0 <= seed < 2**31:
        raise ValueError("random_state must be an integer in [0, 2**31)")
    return int(seed)


class BoostPathsClassifier(ClassifierMixin, BaseEstimator):
    """Binary classification with automatic grouped validation and calibrated probabilities.

    random_state fixes the split and tree seeds. With profile=None, validation selects
    the best complete profile within the CPU budget. Pass the fitted profile_ to
    reproduce one configuration independently of the machine speed. Labels may be
    numbers or strings. The positive class is classes_[1].
    """

    procedure = _model.METHOD

    def __init__(self, *, random_state=42, profile=None, budget_seconds=None):
        self.random_state = random_state
        self.profile = profile
        self.budget_seconds = budget_seconds

    def __sklearn_tags__(self):
        tags=super().__sklearn_tags__()
        tags.classifier_tags.multi_class=False
        tags.input_tags.allow_nan=True
        tags.input_tags.categorical=True
        return tags

    @staticmethod
    def warmup():
        """Compile on a deterministic synthetic fixture once per process."""
        with threadpool_limits(1):
            _model.warmup()

    def fit(self, X, y, *, cat_features=None, groups=None, sample_weight=None, eval_set=None,
            eval_groups=None, eval_sample_weight=None, time=None, eval_time=None):
        """Fit one model.

        cat_features contains column positions or names. A DataFrame with string,
        categorical or boolean columns is recognized automatically. Use groups to
        keep related rows together. For explicit validation supply a single (X, y)
        pair and, if grouped, eval_groups. Temporal tasks require time and eval_time
        with two successive validation periods. Weights are bounded frequencies.
        """
        # Never retain an earlier fitted state when a refit on different data fails.
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self,key)
        seed=_seed(self.random_state)
        profile=self.profile
        if profile is not None and (isinstance(profile,bool) or not isinstance(profile,Integral)
                                    or not 0 <= profile < len(_model.PROFILES)):
            raise ValueError("profile must be an available fitted profile_ index")
        budget=self.budget_seconds
        if budget is not None and (not isinstance(budget,Real) or isinstance(budget,bool)
                                   or not np.isfinite(budget) or budget<=0 or profile is not None):
            raise ValueError("budget_seconds must be positive, finite and used without profile")
        self.warmup()
        with threadpool_limits(1):
            start=clock.process_time()
            wall=clock.perf_counter()
            schema,classes,train,val=prepare(X, y, seed, cat_features=cat_features, groups=groups,
                sample_weight=sample_weight, eval_set=eval_set, eval_groups=eval_groups,
                eval_sample_weight=eval_sample_weight, time=time, eval_time=eval_time)
            _model.validate(train,val,schema.cats)
            t=clock.process_time()
            mass=train["y"].sum()
            prior=float(np.log((mass+.5)/(len(train["y"])-mass+.5)))
            reserve=clock.process_time()-t
            limit=budget if budget is not None else _limit(len(train["y"]),schema.width)
            choices=list(enumerate(_model.PROFILES)) if profile is None else [(int(profile),_model.PROFILES[profile])]
            best=None
            risk=np.inf
            attempts=[]
            selected=None
            calibration=val["cal"]
            if _model.BIDIRECTIONAL and val["time"] is None:
                calibration=np.ones(len(val["y"]),bool)
            for k,setting in choices:
                item=dict(k=k,profile=list(setting),status="ok")
                t=clock.process_time()
                candidate=None
                if k and profile is None and t-start>limit:
                    item["status"]="not_started_over_budget"
                else:
                    try:
                        candidate=_model.train(train,val,schema.cats,seed,*setting)
                        f=np.asarray(candidate.decision_function(val["x"][calibration]),float)
                        loss=_loss(val["y"][calibration],f)
                        item.update(validation=loss, validation_hash=hashlib.sha256(f.tobytes()).hexdigest(),
                                    models=_model.count(candidate))
                    except (ArithmeticError, ValueError, RuntimeError, MemoryError, AssertionError) as exc:
                        if profile is not None:
                            raise
                        item.update(status="failed",error=type(exc).__name__)
                item.update(cpu=clock.process_time()-t,cumulative=clock.process_time()-start,
                            wall=clock.perf_counter()-wall)
                attempts.append(item)
                if (item["status"]=="ok" and (profile is not None or item["cumulative"]<=limit)
                        and item["validation"] < risk):
                    risk=item["validation"]
                    best=candidate
                    selected=k
            self.attempts_=attempts
            self.fallback_=best is None
            self.profile_=selected
            self.budget_=None if profile is not None else limit
            self.prior_=prior
            self.reserve_cpu_=reserve
            self.schema_=schema
            self.classes_=classes if not classes.dtype.hasobject else np.asarray(classes.tolist())
            self.n_features_in_=schema.width
            if schema.names and all(isinstance(s,str) for s in schema.names):
                self.feature_names_in_=np.array(schema.names)
            self.n_models_=_model.count(best) if best is not None else 0
            self.model_=best
            if best is None:
                self.status_="over_budget" if any(a["status"]=="ok" for a in attempts) else "failed"
                warnings.warn(f"No eligible model ({self.status_}). Returning the smoothed training frequency.",
                              RuntimeWarning,stacklevel=2)
            else:
                self.status_="ok"
        return self

    @property
    def structure_(self):
        check_is_fitted(self,"model_")
        if self.fallback_:
            return dict(trees=0,nodes=0,stored_trees=0)
        return _model.structure(self.model_)

    @property
    def lookup_bytes_(self):
        check_is_fitted(self,"model_")
        return _model.lookup_bytes(self.model_) if not self.fallback_ else 0

    def _raw(self,a):
        if self.fallback_:
            return np.full(len(a),self.prior_)
        f=np.asarray(self.model_.decision_function(a),float)
        if f.shape != (len(a),) or not np.isfinite(f).all():
            raise ArithmeticError("Invalid decision function")
        return f

    def decision_function(self,X):
        """Return one calibrated log-odds value per row."""
        check_is_fitted(self,"model_")
        return self._raw(self.schema_.transform(X))

    def predict_proba(self,X):
        p=expit(self.decision_function(X))
        return np.column_stack((1.-p,p))

    def predict(self,X):
        return self.classes_[(self.decision_function(X)>0).astype(int)]

    def staged_decision_function(self,X):
        """Emit successive prefixes including the final calibrated decision."""
        check_is_fitted(self,"model_")
        a=self.schema_.transform(X)
        if self.fallback_:
            yield self._raw(a)
        else:
            yield from _model.stages(self.model_,a)

    def shapley(self, X, *, reference):
        """Return a scalar baseline and raw-field Shapley values for explicit background rows.

        Absent fields are replaced jointly by each reference row. This is a
        reference substitution game, not a conditional distribution estimate.
        """
        check_is_fitted(self,"model_")
        x=self.schema_.transform(X)
        refs=self.schema_.transform(reference)
        if self.fallback_:
            return self.prior_,np.zeros_like(x)
        return self.model_.explain(x,reference=refs)

    def explain(self,X,*,reference=None):
        """Exact telescoping contributions in input order. Not Shapley values.

        Each step replaces one original field of a reference row by its value in X.
        The null reference uses the fitted missing-value codes. Supply a single-row
        table with the same schema to change it. Interactions depend on the order.
        Returns (baseline, effects) with shapes (n,) and (n, p).
        """
        check_is_fitted(self,"model_")
        values=self.schema_.transform(X)
        origin=self.schema_.fill[None] if reference is None else self.schema_.transform(reference)
        if len(origin)!=1:
            raise ValueError("reference must contain one row")
        a=np.repeat(origin,len(values),axis=0)
        baseline=last=self._raw(a)
        effects=np.empty_like(values)
        for j in range(values.shape[1]):
            a[:,j]=values[:,j]
            cur=self._raw(a)
            effects[:,j]=cur-last
            last=cur
        return baseline,effects

    @classmethod
    def _types(cls):
        return (cls,Schema,*_model.COMPONENTS)

    def save(self,path):
        """Write a versioned archive without the original feature or response matrices."""
        check_is_fitted(self,"model_")
        _archive.dump(path,self,self._types())

    @classmethod
    def load(cls,path):
        """Restore a model saved by this format and implementation."""
        model=_archive.load(path,cls._types())
        if type(model) is not cls or not isinstance(getattr(model,"schema_",None),Schema):
            raise ValueError("Wrong BoostPaths model type")
        return model
