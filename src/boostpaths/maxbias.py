"""Study 061. Joint permutation shrinkage for the maximum FB score."""
import numpy as np

from .direction import _integer
from .maxbias_kernel import train
from .search import SearchBoost
from .symmetric import Path, Profile, SELECTED, choose_profile, prepare, proposals

MODES = ("fb", "gate", "max", "shuffle")


class MaxBiasBoost(SearchBoost):
    """Binary logistic boosting. Numeric independent rows, 0/1 labels.

    mode='max': shrink the Newton correction toward shorter prefixes using
    a shared permutation estimate of search optimism. 'fb', 'gate' and
    'shuffle' are research controls. trace_[path,tree,level] contains
    [centered maximum, bias estimate, weight, valid candidates, MC SE].
    A zero valid count marks an unselected level. Only 'max' estimates bias.
    The main protocol uses eight permutations and three paths of 512 trees.
    """

    def __init__(self, *, mode="max", permutations=8, fixed3=False,
                 rounds=512, seed=0, calibrate=True):
        super().__init__(policy="profile",center=True,rounds=rounds,seed=seed,
                         calibrate=calibrate)
        self.mode = mode
        self.permutations = permutations
        self.fixed3 = fixed3

    def _run(self,x,y,seed):
        p = choose_profile(x,SELECTED,not self.fixed3)
        profile = Profile(p.depth,16,1.,self.rounds)
        prep = prepare(x)
        init = float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        paths, attempts, traces = [], [], []
        for m in range(3):
            draws = proposals(prep,profile,seed if m==0 else [seed,48307,m])
            draws = np.ascontiguousarray(draws[:,:,:p.trials])
            rng = np.random.default_rng([seed,61201,m])
            weights = np.zeros((self.rounds,p.depth))
            mode = MODES.index(self.mode)
            if mode==3:
                ref = train(*prep,y,draws,init,2,self.permutations,rng,weights)
                shuffle = np.random.default_rng([seed,61202,m])
                for d in range(p.depth):
                    weights[:,d] = shuffle.permutation(ref[-1][:,d,2])
            result = train(*prep,y,draws,init,mode,self.permutations,rng,weights)
            paths.append(Path(init,x.shape[1],*result[:4]))
            attempts.append(result[4])
            traces.append(result[5])
        self.trace_ = np.stack(traces)
        return paths, np.stack(attempts)

    def fit(self,x,y,*,folds=None):
        if (self.mode not in MODES or not _integer(self.permutations,2)
                or not isinstance(self.fixed3,bool)):
            raise ValueError("Invalid maximum correction settings")
        super().fit(x,y,folds=folds)
        if self.fixed3:
            self.depth_ = 3
        if self.fallback_:
            self.attempts_ = np.zeros((3,self.rounds,self.depth_),dtype=np.int32)
            self.trace_ = np.zeros((*self.attempts_.shape,5))
        return self
