"""Known-direction experiment for study 265. Regenerate the locked table with --check."""
import argparse
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from boostpaths.canopy_paths.kernel import predict
from boostpaths.canopy_paths.model import _encode
from boostpaths.profile_paths.model import ProfilePath, MODES
from research.energy255.tables import to_csv
from research.profile265.ledger import OUT, require, save

PLAN = Path(__file__).with_suffix(".md")
PLAN_SHA = "18fc2c2cd53037d68ac417daff363a16d05b9ea77f1d08775d47b66d6c8c3de7"
CSV = OUT/"simulation.csv"
RHO = (0., .6, .9, .98)
SCENARIOS = ("null", "direct", "hidden", "mixed")
REPEATS = 256
ROUNDS = (1, 4, 24)


def plan():
    first, _ = PLAN.read_text(encoding="utf-8").split("## Observations")
    require(sha256(first.encode()).hexdigest() == PLAN_SHA, "Modified simulation design")


def design(case, rho):
    x = np.array(list(product((-1., 1.), repeat=3)))
    first, second, noise = x.T
    scale = sqrt(1.-rho**2)
    b = rho*second+scale*noise
    r = scale*second-rho*noise
    f = {"null": np.zeros_like(first), "direct": .65*first+1.1*b,
         "hidden": .65*first+1.1*r, "mixed": .65*first+1.1*(r+b)}[case]
    return np.ascontiguousarray(x[:, :2]), b, rho*second, f


def risk(f, p):
    return (np.logaddexp(0., f)-p*f).mean(axis=-1)


def path(x, b, weaker, y, mode):
    if y.min() == y.max():
        return -1, np.zeros((2, len(ROUNDS), len(x)))
    m = ProfilePath(n_estimators=max(ROUNDS), max_depth=1, learning_rate=.25, l2=1.,
                    min_leaf=3, strength=0., feature_fraction=1., logit_l2=0., ridge=4.,
                    strategy=mode)
    m.fit(np.repeat(x, 64, axis=0), y, offsets=(np.repeat(b, 64), None))
    ids = _encode(x, m.thresholds_)
    trees = np.array([predict(ids, m.intercept_, m.rules_[:t], m.values_[:t]) for t in ROUNDS])
    beta = m.steps_.cumsum()[np.array(ROUNDS)-1]
    result = trees[None]+np.stack([b, weaker])[:, None, :]*beta[None, :, None]
    require(np.max(np.abs(result[0, -1]-m.decision_function(x)-m.slope_*b)) < 1.e-10,
            "Incorrect slope accumulation")
    return int(m.rules_[0, 0, 0]), result


def estimate(row, key, values):
    row[key] = float(values.mean())
    row["se_"+key] = float(values.std(ddof=1)/sqrt(len(values)))


def panel(i, j, repeats):
    case, rho = SCENARIOS[i], RHO[j]
    x, b, weaker, truth = design(case, rho)
    p = expit(truth)
    rng = np.random.default_rng([265011, i, j])
    losses = np.empty((len(MODES), 2, len(ROUNDS), repeats))
    first = np.empty((len(MODES), repeats), dtype=int)
    degenerate = 0
    for trial in range(repeats):
        y = 1.*(rng.random(len(x)*64) < np.repeat(p, 64))
        degenerate += int(y.min() == y.max())
        for m, mode in enumerate(MODES):
            idx, fitted = path(x, b, weaker, y, mode)
            losses[m, :, :, trial] = risk(fitted, p)
            first[m, trial] = idx
    for channel, name in enumerate(("full", "weaker")):
        for index, count in enumerate(ROUNDS):
            values = losses[:, channel, index]
            row = dict(case=case, rho=rho, channel=name, rounds=count, repeats=repeats,
                       degenerate=degenerate, optimal=float(risk(truth, p)))
            for m, mode in enumerate(MODES):
                estimate(row, mode, values[m])
                row["excess_"+mode] = row[mode]-row["optimal"]
                row["second_"+mode] = float((first[m] == 1).mean())
                if mode != "profile":
                    diff = values[-1]-values[m]
                    estimate(row, "vs_"+mode, diff)
                    row["wins_"+mode] = int((diff < -1.e-12).sum())
                    row["losses_"+mode] = int((diff > 1.e-12).sum())
            yield {k: (f"{v:.12f}" if isinstance(v, float) else v)
                   for k, v in dict(**row, plan_sha256=PLAN_SHA).items()}


def run(check):
    plan()
    with threadpool_limits(limits=1):
        rows = [r for i in range(len(SCENARIOS)) for j in range(len(RHO))
                for r in panel(i, j, REPEATS)]
    payload = to_csv(rows)
    plan()
    if check:
        require(CSV.read_bytes() == payload, "Simulation differs")
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        save(CSV, payload)
    print(len(rows), "rows", sha256(payload).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
