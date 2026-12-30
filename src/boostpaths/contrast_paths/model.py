"""Competing subspaces for four-child updates in locally ordered trees."""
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
from .integral import _integral, topology, MODES
from ..lattice_paths.model import lattice_path, RIDGE, POWER, PRIOR, RATE
from ..lattice_paths.search import accumulate, grow
from ..lattice_paths.table import pack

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
    q = np.full((3,8),.5)
    size = min(24576,len(y)//2)
    losses,trees,best = [],[],0
    stats = np.zeros(7)
    bits = proposals = mapped = 0
    variant = MODES.index(mode)
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        rows = draw.permutation(len(y))[:size]
        fields,levels,accepted = grow(grid,sizes,cols,rows,g[rows],h[rows],RIDGE,q,False)
        ids,grad,mass = accumulate(grid,fields,levels,g,h)
        step,part = _integral(grad,mass,*topology(len(fields)),RIDGE,POWER,PRIOR,variant)
        step *= RATE*min(1.,4./max(4.,abs(step.min()),abs(step.max())))
        table = pack(fields,levels,step,sizes,coords)
        f += step[ids]
        bits += len(fields)
        proposals += accepted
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
    trace = dict(n=t+1,bits=bits,proposals=proposals,splits=stats[1],pairs=stats[4],
                 root=stats[5],root_pair=stats[6],evidence=stats[3],mapped=mapped)
    if valid is None:
        return (bias,cuts,sizes,trees), stats[:4].copy(), trace
    curve = np.asarray(losses)
    n = int(path_weights([curve],len(target))[0][0])
    return curve,n,trace


def subspace_path(bank,mode):
    if not isinstance(mode,str) or mode not in MODES:
        raise ValueError("Invalid hierarchy")
    if mode=="pure":
        return lattice_path(bank,mode)
    seed = bank.seed+3
    valid = _encode(bank.x[bank.va],bank.inner[1]),bank.y[bank.va]
    curve,n,inner = _train(bank.inner,bank.y[bank.tr],seed,bank.length,mode,valid)
    fit,gates,full = _train(bank.full,bank.y,seed,n,mode)
    return Path(curve,n,None,fit,gates,full["mapped"]),dict(inner=inner,full=full)


class SubspacePathBoost(MainEffectBoost):
    """Compare local updates on a shared family of four-child branches.

    'pure' reproduces the one-dimensional pure interaction in LatticePathBoost.
    'bridge' keeps only the descendants. 'main' averages row or column effects,
    'full' fits the whole centered space and 'blend' averages pure and full
    separately at each joint split.
    """
    def __init__(self, *, n_estimators=768, random_state=0, mode="pure"):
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
        lattice,self.lattice_ = subspace_path(bank,self.mode)
        start,self.start_ = started_path(bank,specs[4],"smooth")
        paths = [lattice if i==3 else start if i==4 else bank.path(spec,i,False)
                 for i,spec in enumerate(specs)]
        return bank.assemble(self,paths,groups,classes,specs)
