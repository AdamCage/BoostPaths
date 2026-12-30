"""Training and assembly of independently fitted paths on one common bin grid."""
from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..aligned_routes import AlignedRouteBoost
from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields, _project
from ..regularized_subtree import tuning
from ..route_profiles import SHARED
from ..stable_duo import entropy_weights
from .trajectory import Recipe, prepare, select, train
from .weights import mix


@dataclass
class Path:
    curve: np.ndarray
    rounds: int
    margin: np.ndarray | None
    fit: tuple
    gates: np.ndarray
    count: int

    def snapshot(self):
        # The group correction mutates only leaf responses. A second assembly
        # on these same fits must start from the original values.
        b, cuts, sizes, trees = self.fit
        return b, cuts, sizes, [replace(t,values=t.values.copy()) for t in trees]


class Fitter:
    """A fixed split. Encoded arrays are shared across path ablations during fitting."""
    def __init__(self, x, y, tr, va, seed, length, bins=96):
        self.x, self.y, self.tr, self.va = x, y, tr, va
        self.seed, self.length = seed, length
        self.bins = bins
        self.inner = prepare(x[tr],bins)
        self.full = prepare(x,bins)

    def path(self, spec, position, margin=True):
        if spec.bins!=self.bins:
            raise ValueError("Different path grids")
        seed = self.seed+position
        curve,n,raw = select(self.inner,self.y[self.tr],self.x[self.va],self.y[self.va],
                             seed,self.length,spec,return_margin=margin)
        fit,gates,count = train(self.full,self.y,seed,n,spec)
        return Path(curve,n,raw,fit,gates,count)

    def assemble(self, model, paths, groups, classes, recipes, copy=False):
        if len(paths)!=6 or len(recipes)!=6:
            raise ValueError("Six paths required")
        losses = np.array([p.curve[p.rounds-1] for p in paths])
        slack,threshold = tuning(len(self.x),len(self.va),model.slack,model.allowance,model.threshold)
        prior = entropy_weights(losses,slack)
        weights = prior
        if model.strength is not None:
            z = np.column_stack([p.margin for p in paths])
            weights = mix(z,self.y[self.va],prior,model.strength)
        model.n_features_in_ = self.x.shape[1]
        model.classes_,model.center_ = classes,self.x.mean(axis=0)
        model.estimators_ = [p.snapshot() if copy else p.fit for p in paths]
        model.pruning_stats_ = np.stack([p.gates for p in paths])
        model.aligned_counts_ = np.array([p.count for p in paths])
        model.rounds_ = np.array([p.rounds for p in paths])
        model.validation_curves_ = [p.curve for p in paths]
        model.validation_loss_,model.initial_weights_ = losses,prior.copy()
        model.weights_,model.slack_,model.threshold_ = weights,slack,threshold
        model.recipes_ = tuple(recipes)
        model.rules_ = tuple(SHARED[r.slot] for r in recipes)
        _project(model,self.x,groups,0.,threshold)
        return model


class ScalePathBoost(AlignedRouteBoost):
    """Logistic routing tables with local scales and optional joint validation weighting.

    Each entry in recipes identifies a table generator. Path seeds are assigned by
    position. With strength=None, the entropy rule uses individual validation losses.
    With a positive strength, validation logits enter a regularized convex fit.
    """
    def __init__(self, *, n_estimators=768, random_state=0, recipes=None, strength=None):
        super().__init__(n_estimators=n_estimators,random_state=random_state,alignment="refine")
        self.recipes = recipes
        self.strength = strength

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _specs(self):
        for v,lo in ((self.n_estimators,1),(self.random_state,0)):
            if not isinstance(v,Integral) or isinstance(v,bool) or v<lo:
                raise ValueError("Invalid seed or path length")
        def valid(v):
            return isinstance(v,Real) and not isinstance(v,bool) and np.isfinite(v)
        if self.strength is not None and (not valid(self.strength) or self.strength<=0.):
            raise ValueError("Invalid strength")
        recipes = self.recipes
        if recipes is None:
            recipes = tuple(Recipe(i,scale=i in (1,5)) for i in range(6))
        if not isinstance(recipes,(tuple,list)) or len(recipes)!=6:
            raise ValueError("Expected six path recipes")
        for r in recipes:
            if (not isinstance(r,Recipe)
                or not isinstance(r.slot,Integral) or isinstance(r.slot,bool) or not 0<=r.slot<6
                or not valid(r.power) or not 0<r.power<=1
                or not isinstance(r.bins,Integral) or not 2<=r.bins<=256 or r.bins!=recipes[0].bins
                or type(r.scale) is not bool or type(r.nested) is not bool
                or not valid(r.draws) or not .5<=r.draws<=1.
                or r.prior is not None and (not valid(r.prior) or not 0<r.prior<1)
                or r.rate is not None and (not valid(r.rate) or not 0<r.rate<=1.)
                or r.penalty is not None and (not valid(r.penalty) or r.penalty<0)
                or r.slot==2 and (r.scale or not r.nested)):
                raise ValueError("Invalid path recipe")
        return tuple(recipes)

    def fit(self,X,y,*,validation_indices=None,groups=None):
        specs = self._specs()
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        fitter = Fitter(x,y,tr,va,self.random_state,self.n_estimators,specs[0].bins)
        paths = [fitter.path(r,i,self.strength is not None) for i,r in enumerate(specs)]
        return fitter.assemble(self,paths,groups,classes,specs)
