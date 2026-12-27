"""Symmetric-tree logistic boosting for small numeric tables.

The base path uses no pilot fits. A training-only direction factor and matched
step norms can be supplied for experiments. See research/strong/design.md.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from .direction import _integer, _matrix, _data, pilot_factor, pilot_blocks, calibration_params
from .symmetric_kernel import train_path, predict_path


@dataclass(frozen=True)
class Profile:
    depth: int = 5
    trials: int = 12
    beta: float = 3.
    rounds: int = 256
    rate: float = .04
    newton: bool = True

    def __post_init__(self):
        if not (_integer(self.depth,1) and self.depth<=10 and _integer(self.trials,1)
                and _integer(self.rounds,1) and 0<self.rate<=1
                and np.isfinite(self.beta) and self.beta>0 and isinstance(self.newton,bool)):
            raise ValueError("Invalid tree or path parameters")


def prepare(x):
    """Precompute sorted gaps only from the current training matrix."""
    xt = np.ascontiguousarray(x.T)
    cuts = np.zeros_like(xt)
    sizes = np.zeros(len(xt),np.int64)
    for j,col in enumerate(xt):
        a = np.unique(col)
        mid = a[:-1]*.5+a[1:]*.5
        sizes[j] = len(mid)
        cuts[j,:len(mid)] = np.where((mid>=a[1:]) | (mid<a[:-1]),a[:-1],mid)
    return xt,sizes,cuts


def proposals(prepared, profile, seed):
    xt, sizes, _ = prepared
    rng = np.random.default_rng(seed)
    active = np.flatnonzero(sizes)
    if not len(active):
        active = np.array([0])
    shape = (profile.rounds,profile.depth,profile.trials,2)
    draw = rng.integers(1<<30,size=shape,dtype=np.int64)
    draw[:,:,:,0] = active[(draw[:,:,:,0]*len(active))//(1<<30)]
    return draw


@dataclass
class Path:
    init: float
    n_features: int
    splits: np.ndarray
    cuts: np.ndarray
    values: np.ndarray
    stats: np.ndarray

    def margins(self,x,steps):
        x = _matrix(x,self.n_features)
        steps = tuple(steps)
        if (not steps or not all(_integer(i,1) and i<=len(self.values) for i in steps)
                or any(i>=j for i,j in zip(steps,steps[1:]))):
            raise ValueError("Expected strictly increasing positive prefix lengths")
        return predict_path(x,self.init,self.splits,self.cuts,self.values,np.asarray(steps,dtype=np.int64))


def fit_path(prepared,y,profile,draw,*,strength=0.,start=17,factor=None,target=None):
    """Internal, accepts validated training data and pre-generated split proposals."""
    xt,columns,thresholds = prepared
    n = len(y)
    if factor is None:
        factor = np.empty((n,0))
    if target is None:
        target = np.empty(0)
    if (draw.shape!=(profile.rounds,profile.depth,profile.trials,2)
            or xt.shape[1]!=n or factor.ndim!=2 or len(factor)!=n
            or target.shape not in ((0,), (profile.rounds,)) or not np.isfinite(target).all()
            or (target<0).any() or not np.isfinite(factor).all()):
        raise ValueError("Invalid path inputs")
    init = float(np.log((y.sum()+.5)/(n-y.sum()+.5)))
    if np.ptp(y)==0:
        splits = np.full((profile.rounds,profile.depth),-1,dtype=np.int32)
        stats = np.zeros((profile.rounds,5))
        stats[:,2] = np.logaddexp(0.,init)-y[0]*init
        stats[:,4] = 1.
        return Path(init,len(xt),splits,np.zeros(splits.shape),np.zeros((profile.rounds,1)),stats)
    params = train_path(xt,y,columns,thresholds,draw,int(start),float(profile.rate),
                        float(profile.beta),init,float(strength),np.ascontiguousarray(factor),
                        np.ascontiguousarray(target),profile.newton)
    return Path(init,len(xt),*params)


# Public estimators
MODES = ("base","penalty","matched","angle","shuffle")
SELECTED = Profile(3,3,1.,512)
BINARY = Profile(7,12,1.,512)


def choose_profile(x,profile,adaptive):
    """This rule depends only on the current training matrix, never on a test row."""
    if adaptive and all(np.unique(col).size<=2 for col in x.T):
        return BINARY
    return profile


def _variants(prepared,y,profile,draw,modes,start,strength,factor,shuffled):
    """Reuse the two reference trajectories within each member and training fold."""
    paths = {}
    if set(modes) & {"base","angle","shuffle"}:
        paths["base"] = fit_path(prepared,y,profile,draw)
    if set(modes) & {"penalty","matched"}:
        paths["penalty"] = fit_path(prepared,y,profile,draw,start=start,
                                    strength=strength,factor=factor)
    if "matched" in modes:
        paths["matched"] = fit_path(prepared,y,profile,draw,start=start,
                                    target=paths["penalty"].stats[:,0])
    for key in ("angle","shuffle"):
        if key in modes:
            paths[key] = fit_path(prepared,y,profile,draw,start=start,strength=strength,
                                  factor=factor if key=="angle" else shuffled,
                                  target=paths["base"].stats[:,0])
    return {key:paths[key] for key in modes}


def _fit_group(x,y,seed,profile,members,modes,start,strength):
    """Fit the selected modes. Inputs have already been validated."""
    prep = prepare(x)
    factor,shuffled = None,None
    if (set(modes)-{"base"} and strength>0 and start<=profile.rounds and np.ptp(y)>0):
        factor = pilot_factor(x,y,seed)
        if "shuffle" in modes:
            rng = np.random.default_rng([seed,7155])
            perm = np.arange(len(y))
            for val,_ in pilot_blocks(len(y),seed):
                perm[val] = rng.permutation(val)
            shuffled = factor[perm]
    fitted = {key:[] for key in modes}
    for i in range(members):
        draws = proposals(prep,profile,seed if i==0 else [seed,48307,i])
        variants = _variants(prep,y,profile,draws,modes,start,strength,factor,shuffled)
        for key,path in variants.items():
            fitted[key].append(path)
    return fitted


def _validate(profile,seed,members,mode,start,strength):
    if (not isinstance(profile,Profile) or not _integer(seed,0) or not _integer(members,1)
            or not _integer(start,1) or not np.isfinite(strength) or strength<0 or mode not in MODES):
        raise ValueError("Invalid boosting settings")


def _folds(x,y,seed,folds):
    if folds is None:
        folds=StratifiedKFold(3,shuffle=True,random_state=int(seed)%2**32).split(x,y)
    result=[]
    rows=np.arange(len(y))
    for a,v in folds:
        a,v=np.asarray(a),np.asarray(v)
        if (min(a.ndim,v.ndim)!=1 or max(a.ndim,v.ndim)!=1 or a.dtype.kind not in "iu"
                or v.dtype.kind not in "iu" or len(a)<6 or len(v)<1
                or not np.array_equal(np.sort(np.r_[a,v]),rows)):
            raise ValueError("Each split must partition the labelled sample")
        result.append((a,v))
    if len(result)!=3 or not np.array_equal(np.sort(np.concatenate([v for _,v in result])),rows):
        raise ValueError("Three folds must cover all labelled rows once")
    return result


def _margin(paths,x):
    return sum(p.margins(x,[len(p.values)])[:,0] for p in paths)/len(paths)


class SymmetricBoost:
    """Small-sample binary classifier. Numeric finite X, 0/1 y, exchangeable rows.

    With mode='base', no pilots are trained. Mode 'penalty' estimates all leaf
    values jointly. 'angle' retains the training RMS of an unpenalized path.
    Modes 'matched' and 'shuffle' are research controls. See research/strong/.
    """

    def __init__(self, *, profile=None, members=3, mode="base", seed=0, start=17, strength=1.,
                 adaptive=False):
        self.profile = profile if profile is not None else SELECTED
        self.adaptive = adaptive
        self.members,self.mode,self.seed = members,mode,seed
        self.start,self.strength = start,strength

    def _validate_xy(self,x,y,n):
        _validate(self.profile,self.seed,self.members,self.mode,self.start,self.strength)
        if not isinstance(self.adaptive,bool) or (self.adaptive and self.profile!=SELECTED):
            raise ValueError("Adaptive mode uses the locked numeric and binary profiles")
        x,y = _data(x,y,False)
        if len(y)<n:
            raise ValueError(f"Need at least {n} training rows")
        return x,y

    def fit(self,x,y):
        x,y = self._validate_xy(x,y,6)
        self.profile_ = choose_profile(x,self.profile,self.adaptive)
        fits = _fit_group(x,y,self.seed,self.profile_,self.members,[self.mode],self.start,self.strength)
        self.paths_ = fits[self.mode]
        self.classes_ = np.arange(2)
        self.n_features_in_ = x.shape[1]
        self.coef_ = np.array([1.,0.])
        self.fallback_ = False
        return self

    def decision_function(self,x):
        if not hasattr(self,"paths_"):
            raise ValueError("Fit the estimator first")
        x = _matrix(x,self.n_features_in_)
        if self.fallback_:
            return np.full(len(x),self.constant_logit_)
        a,b = self.coef_
        return a*_margin(self.paths_,x)+b

    def predict_proba(self,x):
        p = expit(self.decision_function(x))
        return np.column_stack((1-p,p))

    def predict(self,x):
        return (self.decision_function(x)>0).astype(int)


class CalibratedSymmetricBoost(SymmetricBoost):
    """Cross-fit, calibrate the averaged margin, and refit on all labelled rows."""

    def fit(self,x,y,*,folds=None):
        x,y = self._validate_xy(x,y,9)
        self.classes_ = np.arange(2)
        self.n_features_in_ = x.shape[1]
        self.fallback_ = min(y.sum(),len(y)-y.sum())<3
        self.profile_ = choose_profile(x,self.profile,self.adaptive)
        if self.fallback_:
            self.paths_ = []
            self.coef_ = np.array([1.,0.])
            self.constant_logit_ = np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
            return self
        oof = np.empty(len(y))
        for k,(a,v) in enumerate(_folds(x,y,self.seed,folds)):
            profile = choose_profile(x[a],self.profile,self.adaptive)
            fitted = _fit_group(x[a],y[a],self.seed+8192*k,profile,self.members,
                                [self.mode],self.start,self.strength)
            oof[v] = _margin(fitted[self.mode],x[v])
        ab = calibration_params(oof,y)
        full = _fit_group(x,y,self.seed+3*8192,self.profile_,self.members,
                          [self.mode],self.start,self.strength)
        self.paths_ = full[self.mode]
        self.coef_ = ab
        return self
