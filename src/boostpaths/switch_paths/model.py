"""A conditional two-expert tree competing with six boosted paths."""
from dataclasses import asdict
from numbers import Real
import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..scale_paths.ensemble import Fitter, Path, ScalePathBoost, CompactBoostSix, _fields
from ..scale_paths.trajectory import _encode, predict
from .screen import search, confirm, build


def challenge(bank,groups,mode,alpha):
    """Select exactly one candidate before evaluating any validation outcome."""
    y = bank.y
    rule = search(bank.inner,y[bank.tr],groups,bank.seed,mode)
    if rule is None:
        return None,dict(proposal=None,passed=False,selected=False)
    path = build(rule,bank.inner,y[bank.tr])
    valid = _encode(bank.x[bank.va],bank.inner[1])
    check = confirm(rule,valid,y[bank.va],alpha)
    f = predict(path,valid)
    loss = float(np.mean(np.logaddexp(0.,f)-y[bank.va]*f))
    info = dict(proposal=asdict(rule),loss=loss,selected=False,**check)
    if not check["passed"]:
        return None,info
    final = rule.transfer(bank.inner[1],bank.full[1])
    fit = build(final,bank.full,y)
    info["refit"] = asdict(final)
    return Path(np.array([loss]),1,f,fit,np.zeros(4),1),info


def assemble(bank,paths,model,groups,classes,recipes,candidate,info,copy=False):
    """One optional replacement. All six original paths remain eligible."""
    paths = list(paths)
    losses = [float(p.curve[p.rounds-1]) for p in paths]
    model.original_loss_ = np.asarray(losses)
    model.switch_ = dict(info)
    model.switch_index_ = None
    if candidate is not None and info["loss"]+1./len(bank.va)<min(losses):
        index = int(np.argmax(losses))
        paths[index] = candidate
        model.switch_index_ = index
        model.switch_["selected"] = True
    bank.assemble(model,paths,groups,classes,recipes,copy=copy)
    # recipes_ and rules_ describe only gradient paths. A direct switch tree
    # has its own structure and neither a pruning sequence nor a path recipe.
    if model.switch_index_ is not None:
        for name in ("rules_","recipes_"):
            seq = list(getattr(model,name))
            seq[model.switch_index_] = None
            setattr(model,name,tuple(seq))
    return model


class SwitchRouteBoost(ScalePathBoost):
    """Binary classification with a holdout-checked expert switch.

    Learn two signs and a selector from training rows alone. Compare the
    signed disagreement tree with all six ScalePathBoost paths on validation
    rows. Require an oriented holdout contrast and improvement by one nat in
    total validation loss over the best path. With no replacement the fitted
    model is identical to ScalePathBoost. The extra search has a CPU cost.
    """
    def __init__(self, *, n_estimators=768, random_state=0, screen="switch", alpha=.01):
        super().__init__(n_estimators=n_estimators,random_state=random_state)
        self.max_fields = 6
        self.screen,self.alpha = screen,alpha

    def fit(self,X,y,*,validation_indices=None,groups=None):
        specs = self._specs()
        if (not isinstance(self.screen,str) or self.screen not in ("axis","marginal","switch")
                or not isinstance(self.alpha,Real) or isinstance(self.alpha,bool) or not 0.<self.alpha<1.):
            raise ValueError("Invalid screen or conditional test level")
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        bank = Fitter(x,y,tr,va,self.random_state,self.n_estimators)
        candidate,info = challenge(bank,groups,self.screen,self.alpha)
        paths = [bank.path(spec,i,False) for i,spec in enumerate(specs)]
        return assemble(bank,paths,self,groups,classes,specs,candidate,info)
