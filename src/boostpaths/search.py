"""Local proposal budgets for logistic boosting on small numeric tables.

See research/budget/theory.md. Use the regularization environment for Numba.
"""
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from .direction import _data, _integer, _matrix, calibration_params
from .search_kernel import train
from .symmetric import Path, Profile, SELECTED, choose_profile, prepare, proposals, _folds, _margin


def _fit(x, y, seed, rounds, policy, scale, center, geometry):
    depth = choose_profile(x, SELECTED, True).depth
    profile = Profile(depth, 16, 1., rounds)
    prepared = prepare(x)
    draws = np.stack([proposals(prepared, profile, seed if m == 0 else [seed,48307,m])
                      for m in range(3)])
    init = float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
    schedule = np.zeros((3,rounds,depth), dtype=np.int32)
    if policy == "flat":
        # Derive the number of proposals strictly inside this training fold.
        attempts = train(*prepared,y,draws,schedule,scale,False,False,init)[-1]
        each, extra = divmod(max(schedule.size,int(attempts.sum())),schedule.size)
        schedule.fill(each)
        schedule.flat[:extra] = each+1
        np.random.default_rng([seed,71527]).shuffle(schedule.reshape(-1))
    elif policy == "profile":
        schedule.fill(12 if depth==7 else 3)
    elif policy != "adaptive":
        schedule.fill(policy)
    splits,cuts,values,stats,attempts = train(*prepared,y,draws,schedule,scale,
                                               center,geometry,init)
    paths = [Path(init,x.shape[1],splits[m],cuts[m],values[m],stats[m]) for m in range(3)]
    return paths, attempts


class SearchBoost:
    """Three symmetric paths, with optional OOF calibration on the same labels.

    policy='adaptive' computes a per-level budget. 'profile' fixes 3 or 12,
    'flat' redistributes the adaptive budget within the fit, an integer fixes K.
    center=True subtracts the permutation mean. geometry=True subtracts the
    between-path prediction dispersion. Numeric finite X, binary y, independent
    rows only. attempts_[path, round, level] is zero on unreached levels.
    """

    def __init__(self, *, policy="adaptive", scale=.25, center=False, geometry=False,
                 rounds=512, seed=0, calibrate=True):
        self.policy, self.scale = policy, scale
        self.center, self.geometry = center, geometry
        self.rounds, self.seed, self.calibrate = rounds, seed, calibrate

    def _run(self, x, y, seed):
        return _fit(x,y,seed,self.rounds,self.policy,float(self.scale),self.center,self.geometry)

    def fit(self, x, y, *, folds=None):
        x,y = _data(x,y,False)
        if not (_integer(self.rounds,1) and _integer(self.seed,0) and
                isinstance(self.scale,(int,float)) and np.isfinite(self.scale) and self.scale>0
                and all(isinstance(v,bool) for v in (self.center,self.geometry,self.calibrate))
                and (self.policy in ("adaptive","flat","profile") or
                     (_integer(self.policy,1) and self.policy<=16))):
            raise ValueError("Invalid search configuration")
        if len(y)<(9 if self.calibrate else 6):
            raise ValueError("Insufficient training rows")
        if folds is not None and not self.calibrate:
            raise ValueError("Calibration folds require calibrate=True")
        self.classes_ = np.arange(2)
        self.n_features_in_ = x.shape[1]
        self.depth_ = choose_profile(x, SELECTED, True).depth
        self.fallback_ = bool(min(y.sum(),len(y)-y.sum()) < (3 if self.calibrate else 1))
        self.coef_ = np.array([1.,0.])
        self.inner_trials_ = 0
        self.constant_logit_ = np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
        if self.fallback_:
            self.paths_ = []
            self.attempts_ = np.zeros((3,self.rounds,self.depth_),dtype=np.int32)
            return self
        if self.calibrate:
            if folds is None:
                cv = StratifiedKFold(3,shuffle=True,random_state=int(self.seed)%2**32)
                folds = cv.split(x,y)
            oof = np.empty(len(y))
            for k,(a,v) in enumerate(_folds(x,y,self.seed,folds)):
                if np.ptp(y[a])==0:
                    raise ValueError("Each calibration training split needs both classes")
                paths,attempts = self._run(x[a],y[a],int(self.seed)+8192*k)
                self.inner_trials_ += int(attempts.sum())
                oof[v] = _margin(paths,x[v])
            self.coef_ = calibration_params(oof,y)
        self.paths_,self.attempts_ = self._run(x,y,int(self.seed)+24576*self.calibrate)
        return self

    def raw_margin(self, x):
        if not hasattr(self,"paths_"):
            raise ValueError("Fit the estimator first")
        x = _matrix(x,self.n_features_in_)
        if self.fallback_:
            return np.full(len(x),self.constant_logit_)
        return _margin(self.paths_,x)

    def decision_function(self, x):
        a,b = self.coef_
        return a*self.raw_margin(x)+b

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack((1.-p,p))

    def predict(self, x):
        return (self.decision_function(x)>0.).astype(int)
