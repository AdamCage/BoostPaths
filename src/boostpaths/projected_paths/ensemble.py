"""An estimator sharing latent effects across parent-specific branch maps."""
from numbers import Integral

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..scale_paths.ensemble import ScalePathBoost, Fitter, Path, CompactBoostSix, _fields
from ..scale_paths.trajectory import _encode, Recipe
from .path import Projected, train


class ProjectedFitter(Fitter):
    """Reuse the original fits for any paths that keep local effects."""
    def path(self,spec,position,margin=True):
        if not isinstance(spec,Projected):
            return super().path(spec,position,margin)
        if spec.bins!=self.bins:
            raise ValueError("Different path grids")
        seed = self.seed+position
        val = _encode(self.x[self.va],self.inner[1]),self.y[self.va]
        curve,n,raw = train(self.inner,self.y[self.tr],seed,self.length,spec,val,return_margin=margin)
        fit,gates,count,common = train(self.full,self.y,seed,n,spec)
        path = Path(curve,n,raw,fit,gates,count)
        path.common = common
        return path

    def assemble(self,model,paths,groups,classes,recipes,copy=False):
        super().assemble(model,paths,groups,classes,recipes,copy)
        model.common_probabilities_ = np.stack([getattr(p,"common",np.zeros(4)) for p in paths])
        return model


class ProjectedRouteBoost(ScalePathBoost):
    """Local pruning and projected, shared effects in selected paths.

    share selects one or both multivariate path indices from (1, 5).
    An empty tuple recovers the default ScalePathBoost. The ordinal labels
    comparator is diagnostic. Its predictions can depend on branch numbering.
    """
    def __init__(self, *, n_estimators=768, random_state=0, share=(1,), basis="prototype",
                 free=True, strength=None):
        super().__init__(n_estimators=n_estimators,random_state=random_state,strength=strength)
        self.share,self.basis,self.free = share,basis,free

    def _specs(self):
        super()._specs()
        if (type(self.free) is not bool or not isinstance(self.basis,str)
            or self.basis not in ("code","prototype","labels")
            or not isinstance(self.share,(tuple,list))
            or any(not isinstance(i,Integral) or isinstance(i,bool) or i not in (1,5) for i in self.share)
            or len(set(self.share))!=len(self.share)):
            raise ValueError("Invalid shared path selection")
        return tuple(Projected(i,basis=self.basis,free=self.free) if i in self.share
                     else Recipe(i,scale=i in (1,5)) for i in range(6))

    def fit(self,X,y,*,validation_indices=None,groups=None):
        specs = self._specs()
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        fitter = ProjectedFitter(x,y,tr,va,self.random_state,self.n_estimators)
        paths = [fitter.path(r,i,self.strength is not None) for i,r in enumerate(specs)]
        return fitter.assemble(self,paths,groups,classes,specs)
