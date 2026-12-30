"""PairedTableBoost, six validation-weighted paths for binary tables."""
import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .joint_six import PairedPredicateBoostSix, regularize
from .pathcontrast import path_weights


class PairedTableBoost(PairedPredicateBoostSix):
    """Combine joint search over two predicates with five complementary paths.

    At index 2 (one-based path three), mode='joint' chooses one or two tests
    together. 'axis' restricts the available predicates to single columns,
    'greedy' requires the best single test, 'contrast' uses an interaction
    score, and 'compact' restores the old third trajectory. The original
    fourth path always remains available. focus enables sharper deep trees
    above the internal training threshold. shrink controls conditional
    averaging of symmetric tree leaves, decreasing with training size.

    Input is a finite numeric matrix and a binary response. The optional
    validation_indices select the internal holdout, reused for the final fit.
    explain(X, reference=..., groups=...) returns a baseline logit and exact
    grouped Shapley contributions to the logit difference for classes_[1].
    """

    def __init__(self, *, mode="joint", temperature=1., shrink=.10, focus=True,
                 n_estimators=768, patience=50, random_state=0):
        super().__init__(mode=mode,temperature=temperature,shrink=shrink,focus=focus,
                         n_estimators=n_estimators,patience=patience,random_state=random_state)

    def _path(self,i,length,n_inner,x,y,valid=None):
        if i==2 and self.mode!="compact":
            return super()._path(3,length,n_inner,x,y,valid)
        if i==3:
            path = CompactBoostSix(random_state=self.random_state)._path(3,length)
            path.fit(x,y,eval_set=valid,patience=self.patience)
            return path.validation_loss_ if valid is not None else path
        return super()._path(i,length,n_inner,x,y,valid)

    def fit(self,X,y,*,validation_indices=None):
        """Tune six paths on a common split and refit the selected prefixes."""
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
        strength = self.shrink*min(1.,2000./len(x))
        self.retention_ = regularize(paths,x,strength)
        self.classes_ = classes
        self.estimators_,self.validation_curves_ = paths,curves
        self.rounds_,self.weights_ = rounds,weights
        return self
