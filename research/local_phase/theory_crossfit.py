"""Supplementary known-strata calculation; not the main adaptive CART experiment.

Four equal assessment folds, four cells of size eight in each fold. A fixed
base learner sees only the leaf sign. The controller also sees stratum G.
All decisions use training observations only. Run with python -B.
"""
from itertools import combinations
import numpy as np
from scipy.special import softmax, logsumexp

from theory import TARGETS, ETA, GRID, T, C, write

FOLDS = np.arange(4)
REPS = 1024
BATCH = 128
SEED = 2107145


def sample(k, rng, reps, homogeneous=False):
    # Axes: independent experiment, CV fold, fixed leaf, group A/B, output.
    p = TARGETS[k]
    if homogeneous:
        p = np.full(2, p.mean())
    if k == 1:
        target = np.stack((p, -p))[:, :, None]
        y = target + rng.standard_normal((reps, 4, 2, 2, 1))/np.sqrt(8)
    else:
        target = np.broadcast_to((1-p[None, :, None])/(k-1), (2, 2, k)).copy()
        y = np.zeros((reps, 4, 2, 2, k))
        for leaf in range(2):
            target[leaf, :, leaf] = p
            for group in range(2):
                y[:, :, leaf, group] = rng.multinomial(8, target[leaf, group], size=(reps,4))/8
    return y, target


def grad(z, y, k):
    return ETA*k*(y-(softmax(z,axis=-1) if k>1 else z))


def scores(z, y, k):
    if k == 1:
        # Constants in the validation squared loss are immaterial for argmin.
        return np.square(z[..., 0]-y[..., 0])
    return logsumexp(z, axis=-1)-(z*y).sum(-1)


def start(y, k):
    if k == 1:
        return np.broadcast_to(y.mean(axis=(-2,-3),keepdims=True), y.shape).copy()
    return np.zeros_like(y)


def pilot_grid(k, y):
    """10 ordinary pilots, fitted on each distinct pair and triple of folds."""
    splits = list(combinations(FOLDS,2))+list(combinations(FOLDS,3))
    yy = np.stack([y[:, sub].mean(axis=1) for sub in splits],axis=1)
    z = start(yy,k)
    path = [z.copy()]
    for t in range(1,T+1):
        z += grad(z, yy, k).mean(axis=-2,keepdims=True)
        if t in GRID:
            path.append(z.copy())
    return np.stack(path, axis=1), splits


def choose(y, k):
    path, splits = pilot_grid(k, y)
    def validate(include):
        loss = 0.
        for j in include:
            sub = tuple(x for x in include if x!=j)
            pred = path[:, :, splits.index(sub)]
            # Held-out losses computed for groups, averaging over both leaves.
            loss = loss + scores(pred, y[:,j,None], k).mean(axis=-2)
        return GRID[loss.argmin(1)], GRID[loss.mean(-1).argmin(1)][:,None]
    local, matched = zip(*(validate(FOLDS[FOLDS!=r]) for r in FOLDS), strict=True)
    loc, glob = validate(FOLDS)
    return np.stack(local,axis=1), np.stack(matched,axis=1), loc, glob


def richer_choice(y, k):
    """Controls with a separate leaf for each known G, tuned on the same folds."""
    yy = (4*y.mean(axis=1,keepdims=True)-y)/3
    z = start(yy,k)
    pooled = z.copy()
    path = [z.copy()]
    pooled_path = [pooled.copy()]
    for t in range(1,T+1):
        z += grad(z,yy,k)
        pooled += grad(pooled,yy,k).mean(axis=-2,keepdims=True)
        if t in GRID:
            path.append(z.copy())
            pooled_path.append(pooled.copy())
    z1 = np.stack(path,axis=1)
    z0 = np.stack(pooled_path,axis=1)
    loss = scores(z1, y[:,None], k).mean(axis=(2,3))
    per_group = GRID[loss.argmin(1)]
    common = GRID[loss.mean(-1).argmin(1)][:,None]
    alpha = np.linspace(0,1,11)
    mixture = np.stack([scores(z0+a*(z1-z0), y[:,None], k).mean(axis=(2,3,4))
                        for a in alpha], axis=2)
    pos = mixture.reshape(len(y),-1).argmin(1)
    return common, per_group, GRID[pos//len(alpha)], alpha[pos%len(alpha)]


def run(k, y, p):
    train_l, train_m, loc, glob = choose(y,k)
    rich_glob, rich_loc, mix_time, mix_alpha = richer_choice(y,k)
    all65 = np.full_like(train_l, T)
    tg = np.broadcast_to(glob[:,None], all65.shape)
    tr = np.stack((train_l, np.broadcast_to(train_m, all65.shape), tg, all65),axis=1)
    te = np.stack((loc, tg[:,0], tg[:,0], all65[:,0]),axis=1)
    # y can be replaced by means of eight responses since the step and routing
    # are identical within each fold, leaf and stratum.
    z = start(y.mean(axis=1), k)
    train = np.broadcast_to(z[:,None,None], (len(y),4,4,2,2,k)).copy()
    test = np.broadcast_to(z[:,None], (len(y),4,2,2,k)).copy()
    rich, hard, cv = z.copy(), z.copy(), z.copy()
    rich_cv, rich_hard = z.copy(), z.copy()
    mixture = z.copy()
    for t in range(1, T+1):
        g = np.where(t<=tr[:,:,:,None,:,None],1.,C)
        gt = np.where(t<=te[:,:,None,:,None],1.,C)
        w = grad(train,y[:,None],k)
        delta = (w*g).sum(axis=(2,4),keepdims=True)/g.sum(axis=(2,4),keepdims=True)
        train += g*delta
        test += gt*delta[:,:,0]
        rich += grad(rich,y.mean(axis=1),k)
        rich_cv = np.where(t<=rich_glob[:,None,:,None], rich, rich_cv)
        rich_hard = np.where(t<=rich_loc[:,None,:,None], rich, rich_hard)
        mix = test[:,3]+mix_alpha[:,None,None,None]*(rich-test[:,3])
        mixture = np.where(t<=mix_time[:,None,None,None],mix,mixture)
        hard = np.where(t<=loc[:,None,:,None], test[:,3], hard)
        cv = np.where(t<=glob[:,None,:,None], test[:,3], cv)
    plain = test[:,3]
    designs = dict(local=test[:,0], matched=test[:,1],global_cv=test[:,2],plain=plain,
                   separate=rich,hard=hard,cv=cv,post=C*plain+(1-C)*hard,
                   separate_cv=rich_cv,separate_hard=rich_hard,mixture=mixture)
    val = {name: scores(pred,p,k).mean(axis=(1,2))+(k==1) for name,pred in designs.items()}
    val["earlier_A"] = (loc[:,0] < loc[:,1]).astype(float)
    val["earlier_B"] = (loc[:,0] > loc[:,1]).astype(float)
    val["train_test_disagree"] = (train_l != loc[:,None]).mean(axis=(1,2))
    return val


def verify_honesty(k):
    rng = np.random.default_rng([SEED, k, 1])
    y, _ = sample(k,rng,4)
    other, _ = sample(k,rng,4)
    before = choose(y,k)
    for j in FOLDS:
        changed = y.copy()
        changed[:,j] = other[:,j]
        after = choose(changed,k)
        for column in (0,1):
            np.testing.assert_array_equal(before[column][:,j], after[column][:,j])


def evaluate(k, homogeneous):
    verify_honesty(k)
    rng = np.random.default_rng([SEED, k, 2+int(homogeneous)])
    batches = [run(k,*sample(k,rng,BATCH,homogeneous)) for _ in range(REPS//BATCH)]
    vals = {name:np.concatenate([b[name] for b in batches]) for name in batches[0]}
    for name in ("global_cv","matched","plain","separate","hard","cv","post",
                 "separate_cv","separate_hard","mixture"):
        vals["local_minus_"+name] = vals["local"]-vals[name]
    return [dict(K=k,homogeneous=int(homogeneous),metric=m,reps=REPS,estimate=a.mean(),
                 mcse=a.std(ddof=1)/np.sqrt(REPS))
            for m,a in vals.items()]


if __name__ == "__main__":
    result = []
    for k in TARGETS:
        for homogeneous in (False, True):
            result.extend(evaluate(k, homogeneous))
    write("crossfit",result)
    print("Synthetic fixed groups",len(result),"rows")
