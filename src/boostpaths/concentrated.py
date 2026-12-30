"""Concentrate fitted tables on fields with reproducible grouped contributions."""
from numbers import Real

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .adaptive_kernel import mapped
from .adaptive_split import AdaptiveSplitBoost
from .adaptive_table import AdaptiveTableBoost
from .averaged import SplitAveragedBoost
from .joint_six import project
from .retention import select_rows


def concentration(models,rows,groups,threshold):
    """Relative RMS of consensus-centered field effects, normalized across fields."""
    effects = []
    for model in models:
        _,phi = model.explain(rows,reference=model.estimators_[0].center_,groups=groups)
        phi -= phi.mean(axis=0)
        effects.append(phi)
    signal = np.sqrt(np.mean(np.mean(effects,axis=0)**2,axis=0))
    scale = np.sqrt(np.mean(signal**2))
    if threshold==0. or scale<=1e-14:
        return np.ones(len(signal))
    return np.minimum(signal/scale,threshold)/threshold


def concentrate(paths,rows,retention):
    """Coarsen each table in place. Adaptive tables encode their last split in bit 0."""
    if np.all(retention>=1.):
        return
    keep = np.minimum(retention,np.nextafter(1.,0.))
    for path in paths:
        if isinstance(path,AdaptiveSplitBoost):
            z = np.ascontiguousarray((rows-path.center_)/path.scale_)
            for tree in path.estimators_:
                n = len(tree.kind)
                if not n:
                    continue
                features = mapped(z,tree.kind,tree.arity,tree.columns,tree.weights)
                gates = np.array([min(keep[c[:k]]) for c,k in zip(tree.columns,tree.arity,strict=True)])
                tree.values = project(tree.values,np.arange(n-1,-1,-1),tree.cuts[::-1].copy(),features,gates)
        else:
            for step in path.steps_:
                tree = step.tree
                tree.values = project(tree.values,tree.columns,tree.cuts,rows,keep)


class ConcentratedTableBoost(SplitAveragedBoost):
    """Repeat AdaptiveTableBoost and suppress weak field effects inside tree tables.

    Feature groups are supplied during fitting, e.g. one group for each source
    field before one-hot encoding. Predictions require no groups. Pass groups
    explicitly to explain() to obtain attributions in the corresponding game.
    The threshold is relative to the RMS of the fitted consensus amplitudes.
    Set threshold=0 for pure averaging.
    """
    def __init__(self, *, repeats=3, threshold=.65, n_estimators=768, patience=50, random_state=0):
        self.repeats = repeats
        self.threshold = threshold
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def fit(self,X,y,*,validation_splits=None,groups=None):
        """Refit each component on X after selecting its lengths on an inner split."""
        seeds = self.seeds()
        if (not isinstance(self.threshold,Real) or isinstance(self.threshold,bool)
                or not np.isfinite(self.threshold) or self.threshold<0):
            raise ValueError("Expected finite nonnegative threshold")
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        g = np.arange(x.shape[1]) if groups is None else np.asarray(groups)
        if (g.shape!=(x.shape[1],) or g.dtype.kind not in "iu" or
                not np.array_equal(np.unique(g),np.arange(len(np.unique(g))))):
            raise ValueError("Expected consecutive integer group IDs from zero")
        splits = [None]*len(seeds) if validation_splits is None else list(validation_splits)
        if len(splits)!=len(seeds):
            raise ValueError("Provide one validation index array per repetition")
        components = [AdaptiveTableBoost(n_estimators=self.n_estimators,patience=self.patience,
                       random_state=s).fit(x,y,validation_indices=v) for s,v in zip(seeds,splits,strict=True)]
        return self._combine(components,x,classes,g.astype(np.int64))

    def _combine(self,components,x,classes,g):
        rows = select_rows(x)
        self.groups_ = g.copy()
        self.classes_ = classes
        self.n_features_in_ = x.shape[1]
        self.components_ = components
        self.estimators_ = [path for model in components for path in model.estimators_]
        self.rounds_ = np.concatenate([m.rounds_ for m in components])
        self.weights_ = np.concatenate([m.weights_ for m in components])/len(components)
        self.field_retention_ = concentration(components,rows,g,self.threshold)
        concentrate(self.estimators_,rows,self.field_retention_[g])
        return self
