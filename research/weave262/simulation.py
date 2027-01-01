"""Fixed-cut Bernoulli check for WeaveBoost. Run with --check to verify the CSV."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from math import log, sqrt
from pathlib import Path

import numpy as np

from boostpaths.energy_paths.kernel import profile
from boostpaths.weave_paths.kernel import contrast


PLAN = Path(__file__).with_suffix(".md")
PLAN_SHA = "fc27b4a78cf3b9fbc49ffa3a72afe80c28bce9eb0a76ae1280169db10c0520d9"
CSV = PLAN.parents[2] / "results/262/simulation.csv"
REPEATS = 16_384
TAU = .2*sqrt(2.*log(16.))
ENERGY = 4.*TAU**2


def check_plan():
    text = PLAN.read_text(encoding="utf-8").split("## Интерпретация результатов")
    if len(text) != 2 or sha256(text[0].encode()).hexdigest() != PLAN_SHA:
        raise ValueError("Simulation plan changed")


def field_scale(value):
    a = np.sqrt(value)
    low, high = np.zeros_like(a), a.copy()
    for _ in range(50):
        r = (low+high)*.5
        left = r*(1.+TAU/np.sqrt(ENERGY+r*r)) < a
        low, high = np.where(left, r, low), np.where(left, high, r)
    return np.divide(.5*(low+high), a, out=np.ones_like(a), where=a > 0.)


def check_kernel(diff, kappa, fitted):
    # Compare against the actual scalar functions, including the field profile.
    m = diff.shape[1]
    for row, expected in zip(diff[:8], fitted[:8], strict=True):
        z = row*.5
        value, mu, factor, _, _ = getattr(contrast, "py_func", contrast)(
            z @ z/10., z.sum(), 10.*m, 4.*m, .4*m, kappa)
        _, scale = getattr(profile, "py_func", profile)(value, ENERGY, TAU)
        actual = scale*sqrt(10.)*(mu+factor*(z/10.-mu))
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-12)


def statistics(row, name, values, truth=None, bound=None):
    avg, se = values.mean(), values.std(ddof=1)/sqrt(REPEATS)
    if not np.isfinite(avg+se):
        raise ArithmeticError(name)
    if truth is not None and abs(avg-truth) > 6*se+1.e-10:
        raise ArithmeticError(f"{name} inconsistent with known expectation")
    if bound is not None and avg > bound+6*se+1.e-10:
        raise ArithmeticError(f"{name} above theoretical bound")
    row[name], row["se_"+name] = avg, se


def panel(index, scenario, m):
    delta = np.full(m, 0. if scenario == "null" else .125)
    if scenario == "opposite":
        delta[1::2] *= -1.
    rng = np.random.Generator(np.random.PCG64([262011, index, m]))
    left = rng.binomial(32, .5-delta, (REPEATS, m))
    diff = rng.binomial(32, .5+delta, (REPEATS, m))-left
    target = 32.*delta/sqrt(10.)
    signal = np.sum((target-target.mean())**2)
    nu = .4*(m-1)
    expected = signal+(m-1)*16.*(.25-delta[0]**2)/10.
    # Exact numerator avoids floating point ties for equal fitted jumps.
    total = diff.sum(axis=1)
    numerator = m*np.square(diff).sum(axis=1)-total**2
    raw = numerator/(40.*m)
    common = total/(2.*sqrt(10.)*m)
    residual = diff/(2.*sqrt(10.))-common[:, None]
    for kappa in (0., .45, 1., 1.5):
        live = 400*numerator > round(20*kappa)**2*16*m*(m-1)
        radius = np.sqrt(raw)
        length = np.where(live, radius-kappa*sqrt(nu), 0.)
        factor = np.divide(length, radius, out=np.zeros_like(length), where=live)
        scale = field_scale(m*common**2+length**2)
        fitted = scale[:, None]*(common[:, None]+factor[:, None]*residual)
        check_kernel(diff, kappa, fitted)
        energy = np.square(fitted-fitted.mean(axis=1, keepdims=True)).sum(axis=1)
        error = np.square(fitted-target).sum(axis=1)
        if kappa == 0.:
            baseline = error
        const = (2.+1./6.)/4.
        contrast_limit = risk_limit = None
        if kappa >= 1.:
            limit = const/(kappa+sqrt(kappa**2-1.))**2
            risk_limit = (sqrt((sqrt(.4)+TAU)**2+limit)+sqrt(signal))**2
        else:
            limit = ((1.-kappa)*sqrt(nu)+sqrt(const))**2
        if scenario != "opposite":
            contrast_limit = limit
        row = dict(scenario=scenario, parents=m, kappa=kappa, repeats=REPEATS,
                   noise=nu, expected_raw=expected, active=live.mean(),
                   bound_contrast=contrast_limit, bound_risk=risk_limit)
        statistics(row, "raw", raw, truth=expected)
        statistics(row, "contrast", energy, bound=contrast_limit)
        statistics(row, "risk", error, bound=risk_limit)
        statistics(row, "delta_risk", error-baseline)
        yield row


def run(check=False):
    check_plan()
    rows = [r for i, name in enumerate(("null", "common", "opposite"))
            for m in (2, 8, 32, 128) for r in panel(i, name, m)]
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=[*rows[0], "plan_sha256"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        values = {k: f"{v:.12f}" if isinstance(v, (float, np.floating)) else v
                  for k, v in row.items()}
        writer.writerow(dict(values, plan_sha256=PLAN_SHA))
    blob = stream.getvalue().encode("ascii")
    check_plan()
    if check:
        if CSV.read_bytes() != blob:
            raise ValueError("Simulation CSV differs")
    else:
        CSV.parent.mkdir(exist_ok=True, parents=True)
        CSV.write_bytes(blob)
    print(len(rows), "rows", sha256(blob).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Repeat the draws and compare CSV bytes")
    run(**vars(parser.parse_args()))
