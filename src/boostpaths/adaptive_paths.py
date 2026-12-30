"""Adaptive geometry and paired perturbations of validation evidence."""
from numbers import Integral, Real

import numpy as np
from scipy.special import softmax
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data
from threadpoolctl import threadpool_limits

from .adaptive_split import AdaptiveSplitBoost
from .compact_six import CompactBoostSix
from .joint_six import project
from .paired import PairedTableBoost
from .retention import agreement, select_rows
from .tail import _prior, collapse
from .tail_tree import train_path


def perturbations(n, pairs, seed):
    """Antithetic balanced multipliers. Each draw keeps total mass n."""
    rng = np.random.default_rng(seed)
    signs = np.zeros((2*pairs,n))
    for k in range(pairs):
        indices = rng.permutation(n)
        signs[2*k,indices[:n//2]] = 1.
        signs[2*k,indices[n//2:2*(n//2)]] = -1.
        signs[2*k+1] = -signs[2*k]
    return signs


def evidence(curves, traces, vy, pairs, seed, temperature=1., coverage=.5, amplitude=1.):
    """Average normalized joint mass over paths and lengths before factorization.

    With coverage at most 0.5 the selected predictor uses one median per path.
    Larger coverage mixes all prefixes up to that quantile, merging later
    probability into the final retained step. Time grids may differ by path.
    """
    prior = _prior(curves)
    lengths = list(map(len,curves))
    logmass = np.log(prior)-len(vy)*np.concatenate(curves)/temperature
    if not np.isfinite(logmass).all() or len(vy)<1:
        raise ValueError("Invalid validation losses")
    if pairs and amplitude:
        n = len(vy)
        if not traces or any(f.shape!=(length,n) for f,length in zip(traces,lengths,strict=True)):
            raise ValueError("Expected one logit trace per validation row and prefix")
        signs = perturbations(n,pairs,seed)
        with threadpool_limits(limits=1,user_api="blas"):
            # Work path by path to avoid making a second full prefix matrix.
            blocks = []
            for f in traces:
                loss = np.logaddexp(0.,f)-vy*f
                blocks.append(signs@loss.T)
        scores = logmass-amplitude*np.concatenate(blocks,axis=1)/temperature
        posterior = softmax(scores,axis=1).mean(axis=0)
    else:
        posterior = softmax(logmass)
    masses = np.split(posterior,np.cumsum(lengths)[:-1])
    weights = np.array([s.sum() for s in masses])
    conditional = []
    for mass,w in zip(masses,weights,strict=True):
        if w==0.:
            conditional.append(np.ones(1))
            continue
        p = mass/w
        stop = min(len(p),1+int(np.searchsorted(p.cumsum(),coverage)))
        q = p[:stop].copy()
        if coverage==.5:
            q.fill(0.)
        q[-1] = max(0.,1.-q[:-1].sum())
        conditional.append(q)
    return weights/weights.sum(),conditional


def smooth_tables(paths,x,strength):
    """Fit the reliability projection of 116 on training rows only."""
    if not strength:
        return np.ones(x.shape[1])
    rows = select_rows(x)
    consistency,signal = agreement(paths,rows)
    baseline = max(1e-12,float(np.sqrt(signal.mean())))
    keep = 1./(1.+strength*(1.25-consistency)*baseline/np.maximum(np.sqrt(signal),.05*baseline))
    # Start coarsening with the empty subset even when a score rounds to one.
    keep = np.minimum(keep,np.nextafter(1.,0.))
    for path in paths:
        if isinstance(path,AdaptiveSplitBoost):
            continue
        for step in path.steps_:
            tree = step.tree
            tree.values = project(tree.values,tree.columns,tree.cuts,rows,keep)
    return keep


def finalize(paths,conditional,x,shrink):
    """Apply survival weights and project selected tree tables in place."""
    for path,probs in zip(paths,conditional,strict=True):
        if isinstance(path,AdaptiveSplitBoost):
            if len(path.estimators_)!=len(probs):
                raise ValueError("Wrong length for the adaptive path")
            scales = probs[::-1].cumsum()[::-1]
            scales[0] = 1.
            for tree,scale in zip(path.estimators_,scales,strict=True):
                tree.values *= scale
        else:
            collapse(path,probs)
    return smooth_tables(paths,x,shrink*min(1.,2000./len(x)))


class AdaptiveTableBase(PairedTableBoost):
    """Six-path binary classifier with adaptive geometry on path three.

    The paired validation perturbations reuse logits, not new model fits.
    The internal check set selects horizons and weights only. Paths are
    refitted on all supplied rows. The third path compares orthogonal
    refinements inside each tree. Other paths match the five fixed paths
    of PairedTableBoost. The explain method uses the same fixed-reference
    grouped logit game across all paths and retained prefixes.
    """

    focus = True

    def __init__(self, *, n_estimators=768, patience=50, random_state=0, mode="adaptive",
                 depth=4, shrink=.10, temperature=1., pairs=16, amplitude=1., coverage=.5,
                 detail_shrink=.65, penalty=.35):
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state
        self.mode = mode
        self.depth = depth
        self.shrink = shrink
        self.temperature = temperature
        self.pairs = pairs
        self.amplitude = amplitude
        self.coverage = coverage
        self.detail_shrink = detail_shrink
        self.penalty = penalty

    def _adaptive(self,length):
        return AdaptiveSplitBoost(n_estimators=length,patience=self.patience,
                                  random_state=self.random_state,depth=self.depth,
                                  mode=self.mode,shrink=self.detail_shrink,penalty=self.penalty)

    def _validate_options(self):
        self._adaptive(self.n_estimators)._check()
        if not isinstance(self.pairs,Integral) or isinstance(self.pairs,bool) or self.pairs<0:
            raise ValueError("Expected a nonnegative integer for pairs")
        for key,lo,hi in (("coverage",.5,1.),("amplitude",0.,1.),
                          ("temperature",.01,100.),("shrink",0.,1.)):
            value = getattr(self,key)
            if (isinstance(value,bool) or not isinstance(value,Real) or
                    not np.isfinite(value) or not lo<=value<=hi):
                raise ValueError(f"Invalid {key}")

    def _fit_curve(self,i,a,b,valid):
        if i==2:
            path = self._adaptive(self.n_estimators)
            center,scale,intercept,trees,curve = path._train(
                a,b.astype(float),self.n_estimators,path._check(),valid)
            z = np.ascontiguousarray((valid[0]-center)/scale)
            trace = np.empty((len(curve),len(z)))
            f = np.full(len(z),intercept)
            for k,tree in enumerate(trees):
                f += tree.predict_standardized(z)
                trace[k] = f
            return curve,trace
        path = CompactBoostSix(random_state=self.random_state)._path(i,self.n_estimators)
        if i==5 and len(a)>=2048:
            path.set_params(depth=8,l2=.3,learning_rate=.10)
        large = i==5 and len(a)>16384
        path,trace = train_path(path,a,b,valid,self.patience,large=large,
                                importance=.8 if large else 0.)
        return path.validation_loss_,trace

    def _refit(self,i,length,n_inner,x,y):
        if i==2:
            return self._adaptive(length).fit(x,y)
        return super()._path(i,length,n_inner,x,y)

    def select(self,curves,traces,vy):
        return evidence(curves,traces,vy,self.pairs,self.random_state,
                        self.temperature,self.coverage,self.amplitude)

    def fit(self,X,y,*,validation_indices=None):
        """Use an internal holdout for model selection and then refit."""
        self._validate_options()
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,target = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        train,val = CompactBoostSix(random_state=self.random_state)._split(target,validation_indices)
        a,b = x[train],target[train]
        valid = x[val],target[val]
        curves,traces = zip(*(self._fit_curve(i,a,b,valid) for i in range(6)))
        weights,conditional = self.select(curves,traces,valid[1])
        del traces
        rounds = np.array(list(map(len,conditional)))
        paths = [self._refit(i,int(n),len(train),x,target) for i,n in enumerate(rounds)]
        self.retention_ = finalize(paths,conditional,x,self.shrink)
        self.classes_ = classes
        self.estimators_,self.validation_curves_ = paths,curves
        self.rounds_,self.weights_,self.conditional_ = rounds,weights,conditional
        return self
