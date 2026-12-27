"""Reproduce the first history of each condition with a separate calibration solver."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from regression import (OUT, PART, WORLDS, MODELS, DIABETES, N, direction, catboost, np, pd,
                        KFold, threadpool_limits)
from scipy.optimize import lsq_linear


def build(world):
    if world == "diabetes":
        X, y = DIABETES
        ids = np.random.default_rng([72432, 0]).permutation(len(y))
        y = y[ids]
        return X[ids], y[:N], y[N:], 0., np.var(y[:N], ddof=1)
    z = np.random.default_rng([72431, 0]).standard_normal((N+512, 17))
    high = z[:, 4] > 0
    scale = .1 + 1.7*high
    ratio = np.array([1., .6]) / np.sqrt(1.36)
    s = np.sign(z[:, :2]) @ ratio
    if world == "equal":
        nuisance = np.sign(z[:, 12:14]) @ ratio
        noise = np.where(high, .1, 1.8)
    elif world == "null":
        nuisance = np.where(high, np.sign(z[:, 12:14]) @ ratio, np.sign(z[:, 14:16]) @ ratio)
        noise = scale.copy()
        scale[:] = 0.
    else:
        noise, nuisance = np.zeros(len(z)), 0.
    mu = s * scale
    target = mu + nuisance * noise + z[:, 16]
    return z[:, :12], target[:N], mu[N:], 1.+noise[N:]**2, 4.25 if world=="equal" else 2.625


def single(world):
    # Use the exact same floating-point inputs after independently checking their values.
    from regression import data
    X, y, target, floor, variance = build(world)
    x, observed, xt, mu, sigma2, denom = data(world, 0)
    for lhs, rhs in ((X, np.vstack([x,xt])), (y,observed), (target,mu), (floor,sigma2), (variance,denom)):
        np.testing.assert_allclose(lhs,rhs,rtol=0.,atol=1.e-12)
    results = {}
    with threadpool_limits(limits=1):
        y = observed
        for kind in MODELS:
            folds = list(KFold(3,shuffle=True,random_state=72432000).split(y))
            prediction = np.empty(len(X))
            for k, (a, v) in enumerate(folds + [(np.arange(N),np.arange(N,len(X)))]):
                seed = 72431000+8192*k
                if kind=="cat":
                    m = catboost.CatBoostRegressor(thread_count=1, random_seed=seed, verbose=False,
                                                   allow_writing_files=False)
                    prediction[v] = m.fit(X[a], y[a]).predict(X[v], thread_count=1)
                else:
                    m = direction.DirectionBoost(strength=int(kind=="direction"), regression=True,
                                                 seed=seed).fit(X[a],y[a])
                    prediction[v] = m.predict_prefixes(X[v], [64])[:, 0]
            avg, std = np.mean(y), np.std(y, ddof=1)
            # Augment the two-coefficient least squares design with two penalty rows.
            h = np.column_stack(((prediction[:N]-avg)/std, np.ones(N)))
            fit = lsq_linear(np.vstack([h, 2*np.eye(2)]),np.r_[(y-avg)/std,2.,0.],
                             bounds=([0.,-np.inf],[np.inf,np.inf]),method="bvls",tol=1.e-12)
            assert fit.success
            a,b = fit.x
            results["slope_"+kind],results["shift_"+kind] = a,b
            raw = prediction[N:]
            cal = avg + std*(a*((raw-avg)/std)+b)
            for name, vec in ((kind,raw),("cal_"+kind,cal)):
                error = np.mean((target-vec)**2) + np.mean(floor)
                results[name] = error/variance
                results["raw_"+name] = error
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--jobs",type=int,choices=range(1,5),default=3)
    args = parser.parse_args()
    frame = pd.read_csv(PART if args.partial else OUT, keep_default_na=False)
    with ProcessPoolExecutor(args.jobs) as pool:
        for world, replay in zip(WORLDS,pool.map(single,WORLDS),strict=True):
            expected = frame.query("world == @world and r==0").iloc[0]
            errs = {k:abs(v-expected[k]) for k,v in replay.items()}
            assert max(errs.values()) < 1.e-9, errs
            print(world,"max absolute errors, all and normalized scores",
                  max(errs.values()),max(errs[k] for k in (*MODELS, *["cal_"+m for m in MODELS])))
