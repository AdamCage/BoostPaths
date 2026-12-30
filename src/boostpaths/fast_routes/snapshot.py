"""Share coordinate maps within an ensemble without splitting the reference game.

A virtual column identifies (physical input, codebook). It always copies the bin
and group ID of the physical input. The original, deduplicated decision kernel
can then be used on distinct grids without changing the table values.
"""
from copy import copy
from dataclasses import replace
import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted,validate_data

from ..compiled_duo import _copy
from ..compiled_fork import CompiledFork,_pack,_score,_terms
from ..consensus_fork import _fields
from ..fork_table import ARITY,ForkTableBoost,coordinates
from ..partition_table import _encode


def _virtualize(model):
    """Reuse the fixed-grid structural validator, then reindex actual coordinate maps."""
    canonical = coordinates(model.estimators_[0][2])
    shadow = copy(model)
    shadow.estimators_ = [(b,c,n,[replace(t,coords=canonical) for t in trees])
                          for b,c,n,trees in model.estimators_]
    cuts,p = _pack(shadow)
    d = len(cuts)
    sizes = np.array([len(row)+1 for row in cuts])
    origins = list(range(d))
    maps = list(canonical)
    lookup = {(j,canonical[j,:n].tobytes()):j for j,n in enumerate(sizes)}
    desc = p.tests[p.nodes[:,0]].copy()
    fields = p.fields.copy()
    trees = (tr for _,_,_,seq in model.estimators_ for tr in seq)
    for i,tree in enumerate(trees):
        grid = tree.coords
        if grid.shape!=canonical.shape or grid.dtype.kind not in "iu":
            raise ValueError("Invalid tree coordinate dimensions")
        start,end = p.parent[p.levels[i]],p.parent[p.levels[i+1]]
        local = desc[start:end]
        for j in range(p.field_offsets[i],p.field_offsets[i+1]):
            col = p.fields[j]
            n = sizes[col]
            levels = grid[col,:n]
            if ((levels<0).any() or (levels>15).any() or (levels[1:]<levels[:-1]).any()):
                raise ValueError("Invalid coordinate codes")
            if np.array_equal(levels,canonical[col,:n]):
                continue
            row = levels.astype(np.int32,copy=False)
            k = col,row.tobytes()
            if k not in lookup:
                lookup[k] = len(origins)
                origins.append(col)
                z = np.zeros(canonical.shape[1],dtype=np.int32)
                z[:n] = row
                maps.append(z)
            virtual = lookup[k]
            # Change every occurrence in this tree, including axis occurrences.
            # Unused padding zeros still refer to physical column zero.
            active = np.arange(4)[None,:]<np.take(ARITY,local[:,0])[:,None]
            local[:,1:][active & (local[:,1:]==col)] = virtual
            fields[j] = virtual
    _,first,which = np.unique(desc.view("V20").ravel(),return_index=True,return_inverse=True)
    links = p.nodes.copy()
    links[:,0] = which.ravel()
    packed = p._replace(nodes=_copy(links),fields=_copy(fields),tests=_copy(desc[first]),
                        coords=_copy(maps,np.int32))
    return cuts,packed,_copy(origins,np.int64)


class CompiledAligned(CompiledFork):
    """Frozen numeric snapshot for decision_function, predict, predict_proba and explain.

    Capture after the last fit. Reference rows and group IDs are specified in
    the physical input coordinates. Capture is independent of future changes
    to the estimator. Tree weights and accumulation order are preserved.
    """
    def capture(self,model):
        if not isinstance(model,ForkTableBoost):
            raise TypeError("Expected a fitted routing ensemble")
        check_is_fitted(model,"estimators_")
        cuts,p,origin = _virtualize(model)
        self.n_features_in_ = model.n_features_in_
        self.classes_,self.center_ = _copy(model.classes_),_copy(model.center_)
        if hasattr(model,"feature_names_in_"):
            self.feature_names_in_ = _copy(model.feature_names_in_)
        else:
            self.__dict__.pop("feature_names_in_",None)
        self._cuts,self._packed,self.origins_ = cuts,p,origin
        self.nbytes_ = sum(z.nbytes for z in (*cuts,*p,self.classes_,self.center_,origin))
        return self

    def _chunks(self,x):
        if not hasattr(self,"_packed"):
            raise NotFittedError("Call capture on a fitted routing ensemble first")
        x = validate_data(self,x,dtype=float,reset=False,order="C")
        batch = max(1,(16*1024**2)//(len(self.origins_)+len(self._cuts)))
        for start in range(0,len(x),batch):
            bins = _encode(x[start:start+batch],self._cuts)
            if len(self.origins_)>self.n_features_in_:
                bins = bins[self.origins_]
            yield bins

    def decision_function(self,X):
        return np.concatenate([_score(self._packed,z) for z in self._chunks(X)])

    def explain(self,X,*,reference=None,groups=None):
        if not hasattr(self,"_packed"):
            raise NotFittedError("Call capture on a fitted routing ensemble first")
        ref = self.center_ if reference is None else np.asarray(reference,dtype=float)
        if ref.shape!=self.center_.shape or not np.isfinite(ref).all():
            raise ValueError("Expected a finite reference row")
        g = _fields(groups,self.n_features_in_)[self.origins_]
        r = _encode(ref[None,:],self._cuts)[self.origins_]
        base = _score(self._packed,r)[0]
        effects = [_terms(self._packed,z,r[:,0],g) for z in self._chunks(X)]
        return base,np.concatenate(effects)
