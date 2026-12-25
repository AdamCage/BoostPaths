"""043–046. Separate mature data, future covariates and outcomes."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import temporal_core as c

WORLDS = c.WORLDS
PROFILES = ("free", "conservative")
FUTURES = ("h0", "near", "far", "noise", "dependence", "concept", "joint")
LENGTHS = (20, 40, 60, 80)
SCALES = ("raw", "offset", "slope")
PAST = ("train", "within", "tune", "cal", "validation")


def seed_for(panel, world, rep):
    if panel not in range(4) or rep not in range(900):
        raise ValueError("Invalid panel or replicate")
    return 100000000 + 1000000*panel + 100000*WORLDS.index(world) + 100*rep


def past(world, seed):
    return {period: c.draw(world, n, seed+j)
            for j, (period, n) in enumerate(zip(PAST, (1600, 800, 1200, 1200, 1200),
                                                strict=True), 1)}


def _inputs(n, seed):
    a = np.random.default_rng(seed).normal(size=(n, 12))
    income = a[:, 2]
    debt = .88*a[:, 0] - .30*income
    return np.column_stack((debt, .35*debt+.84*a[:, 1], income, a[:, 3]+.28*debt>1.28,
                            .34*income+a[:, 4], a[:, 5], .5*income+.85*a[:, 6],
                            a[:, 7]>.4, .95*debt+.32*a[:, 8], a[:, 9:]))


def new_x(seed, *, blind=False):
    """No outcomes, probabilities or world parameter in this data view."""
    off = 20 if blind else 0
    x = _inputs(2400, seed+off+7)
    out = {"test": _inputs(2000, seed+off+6), **{k: x.copy() for k in FUTURES}}
    out["near"][:, 0] += .625
    for name in ("far", "joint"):
        out[name][:, 0] += 1.25
    out["noise"][:, 9] += 1.25
    out["dependence"][np.argsort(x[:, 2]), 0] = np.sort(x[:, 0])
    return out


def probability(world, X, concept):
    debt, use, income, late, reserve, tenure, amount, channel = X.T[:8]
    if world == "consumer":
        z = -2.52 + .74*debt + .41*use - .32*income + .91*late - .30*reserve + .24*amount
    elif world == "business":
        z = (-2.72 + .26*debt - .30*tenure + 1.12*late + .88*(use > .6)
             + 1.36*((amount > .4) & (reserve < -.3)) + .66*channel*(debt > .4))
    elif world == "proxy":
        z = (-2.67 + 1.04*debt - .39*reserve + .95*late + .58*channel
             + .70*(debt > .7)*(amount > .35))
    else:
        raise ValueError("Invalid world")
    if concept:
        z += .66*channel - .70*debt + .62*amount
    return expit(z)


def futures(world, seed, *, blind=False):
    data = new_x(seed, blind=blind)
    uniforms = {}
    for period, j in (("test", 6), ("h0", 7)):
        rng = np.random.default_rng(seed+j+(20 if blind else 0))
        rng.normal(size=data[period].shape)
        uniforms[period] = rng.random(len(data[period]))
    result = {}
    for period, X in data.items():
        p = probability(world, X, period in ("concept", "joint"))
        y = uniforms["test" if period=="test" else "h0"] < p
        result[period] = c.Cohort(X, y.astype(np.int8), p)
    return result


def calibrate(z, y, slope):
    z, y = np.asarray(z, float), np.asarray(y, float)

    def loss(x):
        a, b = x
        u = a + b*z
        e = expit(u)-y
        value = (np.logaddexp(0., u)-y*u).mean()+.5e-6*(b-1)**2
        return value, np.array([e.mean(), e@z/len(y)+1e-6*(b-1)])

    bounds = [(-30., 30.), (.05, 10.) if slope else (1., 1.)]
    x = minimize(loss, [0., 1.], method="L-BFGS-B", jac=True, bounds=bounds,
                 options={"ftol": 1e-14, "gtol": 1e-10, "maxls": 60}).x
    projected = x - np.clip(x-loss(x)[1], *np.array(bounds).T)
    if not np.isfinite(x).all() or np.max(np.abs(projected)) > 1e-6:
        raise ArithmeticError("Calibration did not converge")
    return tuple(map(float, x))


def binary_loss(y, z):
    return float(np.logaddexp(0., np.where(y>0, -z, z)).mean())


@dataclass
class Candidate:
    model: lgb.Booster
    start: int
    trees: int
    val: float
    losses: tuple
    params: dict

    def z(self, X, scale="slope"):
        a, b = self.params[scale]
        return a+b*c.predict(self.model, X, self.trees)

    def fingerprint(self):
        # Exclude machine-specific parameter metadata. Include the complete tree structures.
        info = self.model.dump_model(num_iteration=self.trees)
        return sha256(c.encode({"trees": info["tree_info"], "params": self.params,
                                "length": self.trees, "start": self.start})).hexdigest()


def candidate(blocks, profile, seed, start):
    careful = profile == "conservative"
    rng = seed+10+start
    params = dict(objective="binary", boost_from_average=True, learning_rate=.07,
                  num_leaves=8 if careful else 16, min_data_in_leaf=20 if careful else 5,
                  max_depth=-1, max_bin=63, lambda_l2=8. if careful else 3.,
                  min_sum_hessian_in_leaf=1., feature_fraction=.85,
                  bagging_fraction=.8, bagging_freq=1, seed=rng,
                  feature_fraction_seed=rng, bagging_seed=rng, deterministic=True,
                  num_threads=1, force_col_wise=True, verbosity=-1)
    train, tune, cal = (blocks[k] for k in ("train", "tune", "cal"))
    model = lgb.train(params, lgb.Dataset(train.X, train.y), num_boost_round=max(LENGTHS),
                      keep_training_booster=True).free_dataset()
    losses = tuple(binary_loss(tune.y, c.predict(model, tune.X, n)) for n in LENGTHS)
    i = int(np.argmin(losses))
    trees = min(LENGTHS[i], model.num_trees())
    z = c.predict(model, cal.X, trees)
    calibration = {"raw": (0., 1.), "offset": calibrate(z, cal.y, False),
                   "slope": calibrate(z, cal.y, True)}
    return Candidate(model, start, trees, losses[i], losses, calibration)


def fit(blocks, seed):
    return {p: [candidate(blocks, p, seed, j) for j in range(8)] for p in PROFILES}


def chosen(fits):
    return {p: min(rows, key=lambda a: a.val) for p, rows in fits.items()}


def validation(fits):
    for profile, items in fits.items():
        for item in items:
            for i, n in enumerate(LENGTHS):
                yield dict(profile=profile, start=item.start, length=n,
                           actual=min(n, item.model.num_trees()), loss=item.losses[i],
                           chosen_length=int(i==int(np.argmin(item.losses))),
                           chosen_start=int(item is min(items, key=lambda a: a.val)))


def gap(scores, horizon):
    s = scores
    return dict(train=s["train"]["loss"], validation=s["validation"]["loss"],
                test=s["test"]["loss"], holdout=s[horizon]["loss"],
                **c.differences(scores, horizon),
                harm=max(s[horizon]["loss"]-s["test"]["loss"], 0.),
                auc_loss=max(s["test"]["auc"]-s[horizon]["auc"], 0.),
                auc_holdout=s[horizon]["auc"], auc_train=s["train"]["auc"],
                auc_test=s["test"]["auc"], collapsed=int(s["train"]["slope"]==0.
                    and s["train"]["auc"]==.5))


def evaluate(z, blocks):
    scores = {k: c.score(v.y, z[k], v.p) for k, v in blocks.items()}
    horizons = [k for k in blocks if k not in (*PAST, "test")]
    gaps = {}
    for h in horizons:
        g = gap(scores, h)
        g.update(collapsed=int(np.ptp(z["train"]) <= 1e-12),
                 same_time=scores["within"]["loss"]-scores["train"]["loss"],
                 auc_same_time=scores["train"]["auc"]-scores["within"]["auc"],
                 auc_gap=scores["train"]["auc"]-scores[h]["auc"],
                 auc_spread=np.std([scores[k]["auc"] for k in (*c.PERIODS, h)]),
                 abs_bias=abs(scores[h]["calibration"]), brier=scores[h]["brier"])
        if "h0" in blocks:
            g.update(excess_shift=scores[h]["excess"]-scores["h0"]["excess"],
                     ideal_shift=scores[h]["ideal"]-scores["h0"]["ideal"],
                     risk_shift=scores[h]["risk"]-scores["h0"]["risk"])
        gaps[h] = g
    return scores, gaps


def pilot(job):
    world, rep = job
    seed = seed_for(0, world, rep)
    fits = fit(past(world, seed), seed)
    future = futures(world, seed)
    test, far = future["test"], future["far"]
    outcome = dict(world=world, rep=rep)
    risk_deltas, reserves = [], []
    for profile, items in fits.items():
        lead = chosen(fits)[profile]
        z, t = lead.z(far.X), lead.z(test.X)
        delta = c.score(far.y, z, far.p)["risk"] - c.score(test.y, t, test.p)["risk"]
        reserve = binary_loss(far.y, z)-min(binary_loss(far.y, a.z(far.X)) for a in items)
        outcome[profile+"_reserve"] = reserve
        outcome[profile+"_risk_change"] = delta
        risk_deltas.append(delta)
        reserves.append(reserve)
    outcome.update(R=risk_deltas[0]-risk_deltas[1], reserve=np.mean(reserves))
    return outcome


def pilot_rule(rows):
    if len(rows) != 18:
        raise ValueError("Incomplete pilot")
    sd = float(np.std([float(r["R"]) for r in rows], ddof=1))
    mean = float(np.mean([float(r["reserve"]) for r in rows]))
    n = min(64, max(32, math.ceil((1.96*sd/.0015)**2/3)))
    return dict(sd=sd, reserve=mean, reps=n, histories=n*3, continue44=mean >= .00025)


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    cli = argparse.ArgumentParser(description="Independent design pilot")
    cli.add_argument("--out", type=Path, default=Path("results/043"))
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(pilot, [(w, i) for w in WORLDS for i in range(6)]))
    info = pilot_rule(rows)
    for name, data in [("pilot.csv", c.csv_bytes(rows)), ("pilot.json", c.encode(info))]:
        file = args.out / name
        if not args.check:
            file.write_bytes(data)
        if file.read_bytes()!=data:
            raise ValueError(name)
    print(info)
