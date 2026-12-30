"""A single conditional screen after removing a dominant univariate score."""
from dataclasses import asdict

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..scale_paths.ensemble import CompactBoostSix, Fitter, ScalePathBoost, _fields
from ..step_switch.model import combine, competing_path
from ..switch_paths.screen import pair, search


PROFILES = ("residual", "exclude", "original")


def strength(sign, grid, sizes, y, rows):
    """Recover the centered sign gain used by the original pair search."""
    col, slot = sign.column, sign.cut-1
    v = grid[col,rows]
    target = y[rows]-y[rows].mean()
    count = np.bincount(v,minlength=sizes[col]).cumsum()[slot]
    grad = np.bincount(v,weights=target,minlength=sizes[col]).cumsum()[slot]
    return float((-2.*grad)**2/(4.*count*(1.-count/len(rows))+4.))


def propose(encoded, y, groups, seed, screen):
    """One product search. Zero or one extra marginal pass, no validation labels.

    Only the auxiliary response is residualized. The ordinary path can
    still split on a removed field, and all Newton steps use the true y.
    """
    if not isinstance(screen,str) or screen not in PROFILES:
        raise ValueError("Invalid screen")
    info = dict(top=None,runner=None,first=0.,second=0.,removed=None,means=None)
    if len(y)<128:
        return None,info
    grid,cuts,sizes,coords = encoded
    rows = np.random.default_rng([seed,221]).permutation(len(y))[:24576]
    first = pair(grid,sizes,y,groups,rows)
    if first is None:
        return None,info
    a,b = first
    ga,gb = (strength(s,grid,sizes,y,rows) for s in first)
    info.update(top=asdict(a),runner=asdict(b),first=ga,second=gb)
    eligible = (sizes>=2)&(groups!=groups[a.column])
    if screen=="original" or ga<=4.*gb or len(np.unique(groups[eligible]))<3:
        return search(encoded,y,groups,seed),info
    # Mask all aliases, but retain the original column numbering and cuts.
    allowed = sizes.copy()
    allowed[~eligible] = 1
    info["removed"] = a.column
    target = y
    if screen=="residual":
        r = 2.*y-1.
        high = a.apply(grid)>0
        means = [float(r[rows[high[rows]==v]].mean()) for v in (False,True)]
        info["means"] = means
        target = .5*(1.+r-np.where(high,means[1],means[0]))
    return search((grid,cuts,allowed,coords),target,groups,seed),info


class ResidualRouteBoost(ScalePathBoost):
    """A six-path binary booster with one residualized expert search.

    When the largest regularized sign gain exceeds four times the runner-up
    from another group, screen the remaining groups for the switch. In
    'residual' subtract the fitted sign's conditional mean in this search.
    'exclude' uses unmodified training labels. 'original' recovers the
    original CompetingRouteBoost path. Each profile searches one dictionary.
    """
    def __init__(self, *, n_estimators=768, random_state=0, screen="residual"):
        super().__init__(n_estimators=n_estimators, random_state=random_state)
        self.screen = screen
        self.max_fields = 6

    def fit(self,X,y,*,validation_indices=None,groups=None):
        specs = self._specs()
        if not isinstance(self.screen,str) or self.screen not in PROFILES:
            raise ValueError("Invalid screen")
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        bank = Fitter(x,y,tr,va,self.random_state,self.n_estimators)
        rule,self.screening_ = propose(bank.inner,y[tr],groups,bank.seed,self.screen)
        changed,trace = competing_path(bank,specs[1],rule,"all")
        paths = [changed if i==1 else bank.path(spec,i,False) for i,spec in enumerate(specs)]
        return combine(self,bank,paths,groups,classes,specs,trace)
