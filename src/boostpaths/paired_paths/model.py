"""TuplePathBoost uses small ensembles to choose the weights of six paths."""
from time import perf_counter_ns

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields, _project
from ..context_paths.model import restore_masks
from ..hinge_paths.model import HingePathBoost, PAIRING
from ..regularized_subtree import tuning
from ..route_profiles import SHARED
from ..scale_paths.ensemble import Fitter
from .margins import build_paths
from .weights import select


RULES = ("single", "pair", "four", "tight", "matched", "stack", "uniform")
MODES = {("axis" if r=="single" else r) if b=="axis" else
         ("hinge" if r=="single" else "hinge_"+r): (b,r)
         for b in ("axis","hinge") for r in RULES}


class TuplePathBoost(HingePathBoost):
    """Use uniform ordered tuples as the prior on small validation ensembles.

    'four' and 'pair' maintain the empirical loss ceiling of 'axis'. 'tight'
    places the same allowance above the best four-tuple. 'matched', 'stack'
    and 'uniform' are entropy-matched, KL-stacked and equal-weight controls.
    'hinge' and the 'hinge_' prefix change only the second path generator.
    The guarantee is for the original validation logits, before full refit
    and group projection. Neither the validation rows nor logits are retained.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="four"):
        super().__init__(n_estimators=n_estimators, random_state=random_state, mode=mode)

    def _weight(self, bank, paths):
        _, rule = MODES[self.mode]
        z = np.column_stack([p.margin for p in paths])
        losses = np.array([p.curve[p.rounds-1] for p in paths])
        self.slack_, self.threshold_ = tuning(len(bank.x),len(bank.va),
                                              self.slack,self.allowance,self.threshold)
        self.validation_loss_ = losses
        (self.weights_, self.initial_weights_, self.certificate_,
         self.tuple_losses_, self.stack_gradient_) = select(z,bank.y[bank.va],losses,self.slack_,rule)

    def _finish_weighted(self, bank, paths, groups, classes, specs, pieces, copy=False):
        second, fourth = PAIRING[MODES[self.mode][0]]
        paths = list(paths)
        paths[1], a = pieces[second]
        paths[3], b = pieces[fourth]
        self.refinement_ = dict(route=a,lattice=b)
        self.path_variants_ = ("context",second,"slot2",fourth,"smooth","slot5")
        before = perf_counter_ns()
        self._weight(bank,paths)
        self.weight_seconds_ = (perf_counter_ns()-before)/1e9
        self.n_features_in_ = bank.x.shape[1]
        self.classes_,self.center_ = classes,bank.x.mean(axis=0)
        self.estimators_ = [p.snapshot() if copy else p.fit for p in paths]
        self.pruning_stats_ = np.stack([p.gates for p in paths])
        self.aligned_counts_ = np.array([p.count for p in paths])
        self.rounds_ = np.array([p.rounds for p in paths])
        self.validation_curves_ = [p.curve for p in paths]
        self.recipes_ = tuple(specs)
        self.rules_ = tuple(SHARED[r.slot] for r in specs)
        _project(self,bank.x,groups,0.,self.threshold_)
        restore_masks(self.estimators_[0][3])
        return self

    def fit(self, X, y, *, validation_indices=None, groups=None):
        if not isinstance(self.mode,str) or self.mode not in MODES:
            raise ValueError("Invalid tuple mode")
        specs = self._specs()
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        bank = Fitter(x,y,tr,va,self.random_state,self.n_estimators)
        second = PAIRING[MODES[self.mode][0]][0]
        paths,self.context_,self.start_,pieces = build_paths(bank,specs,(second,))
        return self._finish_weighted(bank,paths,groups,classes,specs,pieces)
