"""Propose a signed threshold interaction and let it branch inside one path."""
import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..consensus_fork import _fields
from ..compact_six import CompactBoostSix
from ..main_effects import MainEffectBoost, started_path
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..scale_paths.ensemble import Fitter, Path
from ..lattice_paths.integral import _integral, topology
from ..lattice_paths.model import RIDGE, POWER, PRIOR, RATE
from ..lattice_paths.search import accumulate
from ..lattice_paths.table import pack
from .branch import grow, collapse, expand
from .screen import discover


MODES = ("pure","local","inject","raw","fold")


def _train(encoded,y,seed,length,mode,valid=None):
    grid,cuts,sizes,coords = encoded
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y),bias)
    if valid is not None:
        z,target = valid
        vf = np.full(len(target),bias)
    active = np.flatnonzero(sizes>1)
    width = min(24,max(min(6,len(active)),int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed,189])
    wins = np.zeros(5, np.int64)
    size = min(24576,len(y)//2)
    losses,trees,best = [],[],0
    stats = np.zeros(7)
    bits = proposals = mapped = 0
    if mode=="pure":
        candidate = thresholds = np.empty(0,np.int64)
        screen = None
    else:
        candidate,thresholds,screen = discover(grid,sizes,y,seed,local=mode=="local")
    invite = candidate
    if mode=="inject":
        candidate = thresholds = np.empty(0,np.int64)
    fold = mode in ("local","fold")
    k = len(candidate)
    used = after = 0
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        rows = draw.permutation(len(y))[:size]
        if mode=="inject" and len(invite):
            cols = np.r_[invite,cols[~np.isin(cols,invite)]][:width]
        fields,levels,depth = grow(grid,sizes,cols,rows,g[rows],h[rows],RIDGE,candidate,thresholds,fold)
        d = len(fields)
        if depth>=0:
            wins[depth] += 1
            proposals += 1
            after += int(d>depth+k)
        used += int(bool(len(invite)) and np.isin(invite,fields).all())
        ids,grad,mass = accumulate(grid,fields,levels,g,h)
        if fold and depth>=0:
            grad,mass = collapse(grad,mass,d,depth,k)
            step,part = _integral(grad,mass,*topology(d-k+1),RIDGE,POWER,PRIOR,2)
            step = expand(step,d,depth,k)
        else:
            step,part = _integral(grad,mass,*topology(d),RIDGE,POWER,PRIOR,2)
        step *= RATE*min(1.,4./max(4.,abs(step.min()),abs(step.max())))
        table = pack(fields,levels,step,sizes,coords)
        f += step[ids]
        bits += len(fields)
        mapped += int(table.coords is not coords)
        stats += part
        if valid is None:
            trees.append(table)
        else:
            vf += table.predict(z,sizes)
            losses.append(np.mean(np.logaddexp(0.,vf)-target*vf))
            if losses[-1]<losses[best]:
                best = t
            if t-best>=50:
                break
    trace = dict(n=t+1,bits=bits,wins=wins.tolist(),selected=proposals,covered=used,
                 after=after,screen=screen,splits=stats[1],pairs=stats[4],
                 root=stats[5],root_pair=stats[6],evidence=stats[3],mapped=mapped)
    if valid is None:
        return (bias,cuts,sizes,trees), stats[:4].copy(), trace
    curve = np.asarray(losses)
    n = int(path_weights([curve],len(target))[0][0])
    return curve,n,trace


def collision_path(bank,mode):
    if not isinstance(mode,str) or mode not in MODES:
        raise ValueError("Invalid collision mode")
    seed = bank.seed+3
    valid = _encode(bank.x[bank.va],bank.inner[1]),bank.y[bank.va]
    curve,n,inner = _train(bank.inner,bank.y[bank.tr],seed,bank.length,mode,valid)
    fit,gates,full = _train(bank.full,bank.y,seed,n,mode)
    return Path(curve,n,None,fit,gates,full["mapped"]),dict(inner=inner,full=full)


class CollisionPathBoost(MainEffectBoost):
    """Binary classification with one confirmed threshold product.

    'pure' is the unmodified greedy control from study 232. 'local' screens
    only 24 columns. 'inject' invites all confirmed columns as separate
    candidates. 'raw' retains separate bits after a winning joint test.
    'fold' pools the two parity outcomes before fitting continuations.
    Only the last three modes can screen up to 192 columns.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="fold"):
        super().__init__(n_estimators=n_estimators,random_state=random_state,mode=mode)
        self.max_fields = 6

    def fit(self,X,y,*,validation_indices=None,groups=None):
        specs = self._specs()
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        bank = Fitter(x,y,tr,va,self.random_state,self.n_estimators)
        lattice,self.collision_ = collision_path(bank,self.mode)
        start,self.start_ = started_path(bank,specs[4],"smooth")
        paths = [lattice if i==3 else start if i==4 else bank.path(spec,i,False)
                 for i,spec in enumerate(specs)]
        return bank.assemble(self,paths,groups,classes,specs)
