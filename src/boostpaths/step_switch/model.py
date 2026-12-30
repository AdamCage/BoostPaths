"""Adaptive competition between a regular tree and three Newton candidates."""
from dataclasses import asdict

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..scale_paths.ensemble import CompactBoostSix, Fitter, Path, ScalePathBoost, _fields
from ..scale_paths.trajectory import _encode, _step, align, path_weights, settings, SHARED
from ..switch_paths.screen import search
from .candidates import alternatives, cells
from .table import make_table


MODES = {"plain":(), "pair":("pair",), "switch":("switch",),
         "all":("pair","switch","contrast")}


def objective(f,y):
    return float(np.mean(np.logaddexp(0.,f)-y*f))


def train(encoded,y,seed,length,spec,switch,mode,valid=None):
    """The validation part is scored after each update, then used only to stop the path."""
    grid,cuts,sizes,coords = encoded
    if mode not in MODES or spec.slot!=1:
        raise ValueError("Expected the second path and a known mode")
    rule = SHARED[spec.slot]
    sequence = []
    if switch is not None and mode!="plain":
        signs = (switch.left.apply(grid),switch.right.apply(grid),switch.regime(grid))
        address = cells(*signs)
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y),bias)
    if valid is not None:
        z,target = valid
        vf = np.full(len(target),bias)
    active = np.flatnonzero(sizes>1)
    width = min(24,max(min(6,len(active)),int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed,189])
    rows = np.arange(len(y))
    size = min(24576,int(spec.draws*len(y)))
    losses,trees,best = [],[],0
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        a = draw.permutation(len(y))[:size]
        fraction = rule.fraction if t%rule.period==0 else 0.
        adapted = align(grid,sizes,coords,cols,a,g,h,settings("ladder")[spec.slot][1],"refine") if fraction else coords
        table,ids,part = _step(grid,sizes,adapted,f,y,g,h,cols,a,rows,[seed,t,165],spec,fraction)
        name = "next"
        update = table.values[ids]
        if switch is not None and mode!="plain":
            options = alternatives(g,h,*signs)
            loss = objective(f+update,y)
            for candidate in MODES[mode]:
                delta = options[candidate][address]
                value = objective(f+delta,y)
                if value<loss:
                    loss,name,update = value,candidate,delta
            if name!="next":
                table = make_table(switch,encoded,name,options[name])
        if name=="next":
            stats += part
        sequence.append(name)
        f += update
        if valid is None:
            trees.append(table)
        if valid is not None:
            vf += table.predict(z,sizes)
            losses.append(np.mean(np.logaddexp(0.,vf)-target*vf))
            if losses[-1]<losses[best]:
                best = t
            if t-best>=50:
                break
    if valid is None:
        return (bias,cuts,sizes,trees),stats,sum(t.coords is not coords for t in trees),sequence
    curve = np.asarray(losses)
    n = int(path_weights([curve],len(target))[0][0])
    return curve,n,sequence


def competing_path(bank,spec,rule,mode):
    """Early stopping uses the ordinary path clock. Refit the chosen length."""
    y,seed = bank.y,bank.seed+1
    val = _encode(bank.x[bank.va],bank.inner[1]),y[bank.va]
    curve,n,inner = train(bank.inner,y[bank.tr],seed,bank.length,spec,rule,mode,val)
    final = rule.transfer(bank.inner[1],bank.full[1]) if rule is not None else None
    fit,gates,count,seq = train(bank.full,y,seed,n,spec,final,mode)
    describe = lambda r: None if r is None else asdict(r)
    log = dict(rule=describe(rule),refit=describe(final),inner=inner,sequence=seq)
    return Path(curve,n,None,fit,gates,count),log


def combine(model,bank,paths,groups,classes,specs,trace,copy=False):
    bank.assemble(model,paths,groups,classes,specs,copy=copy)
    model.competition_ = trace
    return model


class CompetingRouteBoost(ScalePathBoost):
    """On the second of six paths, let candidates compete at every round.

    The auxiliary experts and selector are found once on inner training
    rows. Each round recomputes Hessian-weighted Newton updates from the
    current margins and admits only strict improvements over the standard
    update on the training objective. All other paths remain unchanged.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="all"):
        super().__init__(n_estimators=n_estimators,random_state=random_state)
        self.mode = mode
        self.max_fields = 6

    def fit(self,X,y,*,validation_indices=None,groups=None):
        specs = self._specs()
        if not isinstance(self.mode,str) or self.mode not in MODES:
            raise ValueError("Unknown competition mode")
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        bank = Fitter(x,y,tr,va,self.random_state,self.n_estimators)
        rule = None if self.mode=="plain" else search(bank.inner,y[tr],groups,bank.seed)
        changed,trace = competing_path(bank,specs[1],rule,self.mode)
        paths = [changed if i==1 else bank.path(spec,i,False) for i,spec in enumerate(specs)]
        return combine(self,bank,paths,groups,classes,specs,trace)
