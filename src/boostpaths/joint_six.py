"""An explicitly regularized six-path classifier with paired-predicate search."""
from numbers import Integral, Real

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .direction_kernel import njit
from .geometry_six import GeometryBoostSix
from .joint import PairedPredicateBoost
from .pathcontrast import path_weights
from .retention import agreement, select_rows
from .tail_tree import train_path


@njit(cache=True)
def project(values, columns, cuts, rows, keep):
    """E_U[E[leaf | bits retained at U]], coarsening equal reliabilities together.

    Predictions on absent patterns back off to the most detailed observed
    ancestor in the nested sequence. With all bits retained preserve the
    original prediction, including unseen leaves. Uniform U is integrated out.
    """
    if len(columns)==0:
        return values.copy()
    frequency = np.zeros(len(values))
    for row in rows:
        index = 0
        for bit,col in enumerate(columns):
            if row[col]>cuts[bit]:
                index |= 1<<bit
        frequency[index] += 1.
    result = np.zeros_like(values)
    last = np.zeros_like(values)
    freq = np.empty_like(values)
    mass = np.empty_like(values)
    # Start with all bits hidden, then lower the reliability cutoff.
    upper = 1.
    while upper>0.:
        threshold, mask = 0., 0
        for bit,col in enumerate(columns):
            if keep[col]>=upper:
                mask |= 1<<bit
            else:
                threshold = max(threshold,keep[col])
        if mask == len(values)-1:
            result += upper*values
            break
        freq[:] = 0.
        mass[:] = 0.
        for i in range(len(values)):
            freq[i & mask] += frequency[i]
            mass[i & mask] += frequency[i]*values[i]
        for i in range(len(values)):
            k = i & mask
            if freq[k]>0:
                last[i] = mass[k]/freq[k]
            result[i] += (upper-threshold)*last[i]
        upper = threshold
    return result


def regularize(paths,x,shrink):
    """Learn a column score from centered training contributions across paths."""
    if not shrink:
        return np.ones(x.shape[1])
    rows = select_rows(x)
    consistency, signal = agreement(paths, rows)
    # The signal is scale-free. Protect columns with high shared activity.
    size = np.sqrt(signal)
    baseline = max(1e-12,float(np.sqrt(signal.mean())))
    keep = 1./(1.+shrink*(1.25-consistency)*baseline/np.maximum(size,.05*baseline))
    for path in paths:
        if isinstance(path,PairedPredicateBoost):
            continue
        for step in path.steps_:
            tree = step.tree
            tree.values = project(tree.values,tree.columns,tree.cuts,rows,keep)
    return keep


class PairedPredicateBoostSix(GeometryBoostSix):
    """Six validation-weighted paths, with a two-test lookahead path.

    The fourth path is a paired-predicate learner. Its 'axis' and 'greedy'
    controls respectively restrict the dictionary and require a best stump.
    'compact' restores the precursor's fourth path. temperature modifies
    evidence concentration. shrink controls conditional leaf projection.
    The public explanation uses an exact grouped reference game on logits.
    """

    def __init__(self, *, mode="joint", temperature=2., shrink=.10, focus=True,
                 n_estimators=768, patience=50, random_state=0):
        self.mode = mode
        self.temperature = temperature
        self.shrink = shrink
        self.focus = focus
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def _validate_options(self):
        for name in ("n_estimators","patience"):
            n = getattr(self,name)
            if isinstance(n,bool) or not isinstance(n,Integral) or n<1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("temperature","shrink"):
            a = getattr(self,name)
            if isinstance(a,bool) or not isinstance(a,Real) or not np.isfinite(a):
                raise ValueError(f"Invalid {name}")
        if not .01<=self.temperature<=100 or not 0<=self.shrink<=1:
            raise ValueError("Expected temperature in [.01,100] and shrink in [0,1]")
        if self.mode not in ("joint","axis","greedy","contrast","compact"):
            raise ValueError("Unknown search mode")
        if not isinstance(self.focus,(bool,np.bool_)):
            raise ValueError("focus must be boolean")

    def _path(self,i,length,n_inner,x,y,valid=None):
        if i==3 and self.mode!="compact":
            path = PairedPredicateBoost(n_estimators=length,patience=self.patience,
                       random_state=self.random_state,learning_rate=.12,l2=2.,
                       strategy="joint" if self.mode=="axis" else self.mode,
                       axis_only=self.mode=="axis")
            if valid is not None:
                return path._train(x,y.astype(float),length,path._check(),valid)[-1]
            return path.fit(x,y)
        base = CompactBoostSix(random_state=self.random_state)
        path = base._path(i,length)
        focus = self.focus and i==5 and n_inner>=2048
        if focus:
            path.set_params(depth=8,l2=.3,learning_rate=.10)
        if focus and n_inner>16384:
            path,_ = train_path(path,x,y,valid,self.patience,trace_rows=slice(0),
                                large=True,importance=.8)
        else:
            path.fit(x,y,eval_set=valid,patience=self.patience)
        return path.validation_loss_ if valid is not None else path

    def fit(self,X,y,*,validation_indices=None):
        self._validate_options()
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes, target = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        train,val = CompactBoostSix(random_state=self.random_state)._split(target,validation_indices)
        a,b = x[train],target[train]
        valid = x[val],target[val]
        curves = [self._path(i,self.n_estimators,len(train),a,b,valid) for i in range(6)]
        rounds,weights = path_weights(curves,len(val)/self.temperature)
        paths = [self._path(i,int(n),len(train),x,target) for i,n in enumerate(rounds)]
        self.retention_ = regularize(paths,x,self.shrink)
        self.classes_ = classes
        self.estimators_,self.validation_curves_ = paths,curves
        self.rounds_,self.weights_ = rounds,weights
        return self
