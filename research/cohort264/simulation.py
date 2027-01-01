"""Study 264. A fixed-cut enumeration and paired predictions on fresh synthetic units."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from boostpaths.cohort_paths import CohortPath
from boostpaths.cohort_paths.kernel import chosen
from research.capped246.ledger import ROOT, require, save


OUT = ROOT / "results/264"
PLAN = Path(__file__).with_suffix(".md")
PLAN_SHA = "548bd17e5468203944daa50ad57b50fbbbb3cc49769f09dc8c474d5d6f7b7d62"
SCENARIOS = ("null", "stable", "visit")
METHODS = ("local", "global", "none")
REPEATS = 128


def check_plan():
    parts = PLAN.read_text(encoding="utf-8").split("## Results")
    require(len(parts) == 2 and sha256(parts[0].encode()).hexdigest() == PLAN_SHA,
            "Changed simulation plan")


def fixed_cuts():
    """Exhaust the fair binary outcomes, including a misspecified dependence model."""
    units = np.repeat(np.arange(8), 8)
    for k in range(5):
        hits = np.where(units < 4, k, 8-k)
        right = np.arange(len(units)) % 8 < hits
        rows = np.argsort(right, kind="stable")
        t = right-.5
        v = float(.25*(t @ t))
        proxy = float(.25*np.square(np.bincount(units, weights=t)).sum())
        require(v == 4. and proxy == 2.*(4-k)**2, "Cut geometry")
        for scenario in (("shared", "two_blocks") if k == 4 else ("shared",)):
            ids = units if scenario == "shared" else 2*units+right
            coefficients = np.bincount(ids, weights=t)
            n = len(coefficients)
            bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
            z = (bits-.5) @ coefficients
            variance = float(z.var())
            require(z.mean() == 0. and variance == (proxy if scenario == "shared" else 16.),
                    "Enumerated variance")
            for name, flag in zip(METHODS, (-1., 1./8., 1.), strict=True):
                alpha = chosen(rows, 0, 32, 64, .5, units, np.full(64, .5), np.empty(8), v, flag)
                expected = (1. if proxy <= v else v/proxy) if flag < 0. else flag
                require(abs(alpha-expected) < 1.e-14, "Split information factor")
                adjusted = alpha*z
                curvature = alpha*v
                yield dict(scenario=scenario, k=k, adjustment=name, assignments=len(z),
                           proxy=proxy, raw_variance=variance, alpha=alpha,
                           variance=float(adjusted.var()), curvature=curvature,
                           ratio=float(adjusted.var()/curvature),
                           mean_score=float(np.mean(adjusted**2/(6.+curvature))))


def _design(rng, count):
    sizes = 4+8*(np.arange(count) % 2)
    units = np.repeat(np.arange(count), sizes)
    stable = rng.standard_normal((count, 4))
    visit = rng.standard_normal((len(units), 4))
    return np.column_stack((stable[units], visit)), units


def _truth(x):
    return np.array([np.zeros(len(x)), 1.5*x[:, 0]-x[:, 1], 1.5*x[:, 4]-x[:, 5]])


def _loss(f, probability, units):
    """Integrate labels analytically and average per-unit means with equal mass."""
    row = np.logaddexp(0., f)-probability*f
    return float(np.mean(np.bincount(units, weights=row)/np.bincount(units)))


def trial(index):
    rng = np.random.Generator(np.random.PCG64([264041, index]))
    x, units = _design(rng, 96)
    test, fresh = _design(rng, 384)
    uniform = rng.random(96)[units]
    for scenario, train_logit, truth in zip(SCENARIOS, _truth(x), _truth(test), strict=True):
        y = (uniform < expit(train_logit)).astype(np.int64)
        probability = expit(truth)
        bayes = _loss(truth, probability, fresh)
        for method in METHODS:
            model = CohortPath(n_estimators=24, max_depth=4, learning_rate=.1, min_leaf=3,
                               l2=6., max_bins=16, feature_fraction=1., random_state=264023,
                               strength=.2, logit_l2=.05, kappa=0., defer=True,
                               adjustment=method, balance=True).fit(x, y, units=units)
            risk = _loss(model.decision_function(test), probability, fresh)
            intercept = _loss(model.intercept_, probability, fresh)
            splits = int(model.levels_[..., 0].sum())
            require(splits > 0 and bayes <= risk+1.e-13 and np.isfinite(risk), "Invalid fit or risk")
            yield (scenario, method), (risk, bayes, intercept, splits, model.levels_[..., 14].sum()/splits)


def predictions(repeats):
    results = {(s, m): [] for s in SCENARIOS for m in METHODS}
    for i in range(repeats):
        for key, values in trial(i):
            results[key].append(values)

    def measure(row, name, values):
        row[name] = values.mean()
        row["se_"+name] = values.std(ddof=1)/np.sqrt(repeats)

    for (scenario, method), values in results.items():
        loss, bayes, intercept, splits, factor = np.asarray(values).T
        row = dict(scenario=scenario, adjustment=method, repeats=repeats, bayes=bayes.mean(),
                   intercept=intercept.mean(), splits=splits.mean(), mean_alpha=factor.mean())
        measure(row, "loss", loss)
        measure(row, "excess", loss-bayes)
        for comparator in ("global", "none"):
            delta = loss-np.asarray(results[scenario, comparator])[:, 0]
            measure(row, "delta_"+comparator, delta)
            row["wins_"+comparator] = int(np.sum(delta < 0.))
        yield row


def _csv(records):
    rows = list(records)
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=[*rows[0], "plan_sha256"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        values = {k: f"{v:.12f}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
        writer.writerow(dict(values, plan_sha256=PLAN_SHA))
    return stream.getvalue().encode("ascii")


def run():
    """Recreate the registered files in memory, without reading any study outcomes."""
    check_plan()
    with threadpool_limits(limits=1):
        cuts = _csv(fixed_cuts())
        scores = _csv(predictions(REPEATS))
    check_plan()
    return {"simulation.csv": scores, "simulation_cut.csv": cuts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the bytes without saving results")
    args = parser.parse_args()
    for name, blob in run().items():
        if args.check:
            require((OUT/name).read_bytes() == blob, f"Changed results in {name}")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            save(OUT/name, blob)
        print(name, sha256(blob).hexdigest())
