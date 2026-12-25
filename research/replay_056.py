"""Read-only replay of repeat 0 for each world in protocol 056.

Run from the repository root with PYTHONPATH=src in env/regularization:
python research/replay_056.py outputs/risk056

The first pass uses the production runner. The second shares only the model
implementations, independently constructing samples, bins, queries and losses.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from boostpaths import noise_tree, risk_controls, risk_run, risk_worlds


WORLDS = ("null", "linear", "interaction", "additive", "rare", "proxy")
SIZES, DIMS, STEPS = (128, 512, 2048), (10, 100), (5, 20, 40, 80)
TEST = 16384
MODES = ("plain", "shared", "independent", "uniform", "extra", "quadratic", "delete", "delete_half")
METHODS = (*MODES, "constant", "lgb", "lgb_extra", "cat_random", "xgb", "logit", "spline")


def probability(world, rows):
    a, b, c = rows[:, :3].T
    if world == "rare":
        return np.where(a > 1.2815515655446004, .41, .01)
    if world == "null":
        return np.full(len(rows), .5)
    if world == "linear":
        z = 1.2*a - .9*b + .6*c
    elif world == "interaction":
        z = 1.8*np.sign(a*b) + .7*np.sign(c)
    elif world == "additive":
        z = 1.35*np.sin(1.6*a) + .9*np.tanh(2*b) + .65*(np.clip(c**2, 0, 6) - 1)
    elif world == "proxy":
        z = 1.5*np.sign(a) + .7*np.sign(b)
    else:
        raise ValueError(world)
    return 1. / (1. + np.exp(-z))


def reconstruct(world):
    rng = np.random.Generator(np.random.PCG64(56_000_000 + 100*WORLDS.index(world)))
    train = rng.standard_normal((2048, 100))
    test = rng.standard_normal((TEST, 100))
    p = probability(world, train)
    y = (rng.uniform(size=2048) < p).astype(np.int32)
    prob = probability(world, test)
    drift = None
    if world == "proxy":
        drift = test.copy()
        for rows in (train, test):
            rows[:, 2:10] *= np.sqrt(1 - .97**2)
            rows[:, 2:10] += .97*rows[:, :1]
        np.testing.assert_array_equal(probability(world, test), prob)

    sample = risk_worlds.draw(world, 0)
    np.testing.assert_array_equal(sample.x, train)
    np.testing.assert_array_equal(sample.y, y)
    np.testing.assert_array_equal(sample.query, test)
    np.testing.assert_allclose(sample.prob, prob, rtol=0, atol=3e-16)
    np.testing.assert_array_equal(sample.drift, drift)
    return train, y, p, test, prob, drift


def refit(x, y, query, seed):
    # Explicit order statistics and counts of strictly smaller boundaries.
    # The continuous predictors in repeat 0 have no tied order statistics.
    edges = np.sort(x, axis=0)[np.arange(1, 16)*(len(x)-1)//16]
    if not (np.diff(edges, axis=0) > 0).all():
        raise ValueError("Unexpected tied bin edges")
    bins = np.empty(query.shape, dtype=np.uint8)
    for j in range(x.shape[1]):
        bins[:, j] = np.count_nonzero(query[:, j, None] > edges[:, j], axis=1)
    data = noise_tree.Prepared(np.asfortranarray(bins[:len(x)]), bins, tuple(edges.T), 16)
    for mode in MODES:
        result = noise_tree.fit(data, y, mode, seed, STEPS, epsilon=.1, tau=.25,
                                depth=3, leaves=6, min_data=10, min_hessian=1, l2=3, eta=.07)
        yield mode, result.logits
    margin = np.log((y.sum() + .5)/(len(y) - y.sum() + .5))
    yield "constant", np.full((len(query), len(STEPS)), margin)
    yield from risk_controls.controls(x, y, query, seed, STEPS)


def conditional(p, z):
    return p*np.logaddexp(0., -z) + (1.-p)*np.logaddexp(0., z)


def compare(row, y, p, logits, errors):
    train, test, drift = np.split(logits, [len(y), len(y) + TEST])
    model_p = np.exp(-np.logaddexp(0., -test))
    # Empirical Bernoulli loss on Train. Expected loss, KL divergence and
    # Brier loss minus the irreducible Bernoulli variance on unseen rows.
    values = dict(
        train=np.mean(np.logaddexp(0., np.where(y, -train, train))),
        loss=conditional(p, test).mean(),
        excess=np.mean(p*(np.log(p) + np.logaddexp(0., -test))
                       + (1.-p)*(np.log1p(-p) + np.logaddexp(0., test))),
        excess_brier=np.mean(p*(1.-model_p)**2 + (1.-p)*model_p**2 - p*(1.-p)),
        mean_prediction=model_p.mean(),
        constant=int(np.all(test == test[0])),
    )
    if drift.size:
        values["drift"] = conditional(p, drift).mean()
    elif row["drift"] is not None:
        raise AssertionError("Unexpected drift loss")
    for key, value in values.items():
        error = abs(row[key] - value)
        if not error <= 1e-12:
            raise AssertionError((row, key, value))
        errors[key] = max(error, errors[key])


def single_class():
    sample = risk_worlds.draw("proxy", 0)
    for label in (0, 1):
        fixed = replace(sample, y=np.full_like(sample.y, label))
        rows, warnings = risk_run.one_cell(fixed, "proxy", 0, 128, 10)
        if warnings or len(rows) != len(METHODS)*len(STEPS):
            raise AssertionError("Single-class cell incomplete")
        prob = (128*label + .5)/129
        z = np.full(128 + 2*TEST, np.log(prob) - np.log1p(-prob))
        for row in rows:
            if row["events"] != 128*label or any(row.get(k, 0) for k in risk_run.KEYS):
                raise AssertionError(row)
            compare(row, fixed.y[:128], fixed.prob, z, defaultdict(float))
    print("Both one-class fixtures passed on all 15 methods and 4 prefixes")


def verify(folder):
    risk_run.check_config()
    if risk_run.literal(risk_run.metadata()) != (folder / "run.json").read_bytes():
        raise AssertionError("Different metadata")
    errors = defaultdict(float)
    for world in WORLDS:
        blob = (folder / f"{world}-0.json").read_bytes()
        if risk_run.literal(risk_run.history((world, 0))) != blob:
            raise AssertionError(f"Different checkpoint for {world}")
        block = json.loads(blob)
        rows = {(r["n"], r["d"], r["method"], r["step"]): r for r in block["rows"]}
        if len(rows) != len(block["rows"]):
            raise AssertionError("Duplicate key")
        x, y, p, test, prob, drift = reconstruct(world)
        seed = 56_010_000 + 100*WORLDS.index(world)
        distinct = 0
        for n in SIZES:
            for d in DIMS:
                # The test rows always start after all 2048 Train rows.
                parts = [x[:n, :d], test[:, :d]]
                if drift is not None:
                    parts.append(drift[:, :d])
                query = np.concatenate(parts)
                fits = refit(x[:n, :d], y[:n], query, seed)
                for expected, (method, margins) in zip(METHODS, fits, strict=True):
                    if method != expected or margins.shape != (len(query), len(STEPS)):
                        raise AssertionError(method)
                    for step, logits in zip(STEPS, margins.T, strict=True):
                        row = rows.pop((n, d, method, step))
                        if (row["world"], row["repeat"], row["seed"], row["events"]) != (
                                world, 0, seed, y[:n].sum()):
                            raise AssertionError(row)
                        compare(row, y[:n], prob, logits, errors)
                        alternative = conditional(p[:n], logits[:n]).mean()
                        distinct += int(abs(row["train"] - alternative) > 1e-12)
        if rows:
            raise AssertionError("Unexpected extra rows")
        print(world, "byte-exact", len(blob), "bytes,", len(block["rows"]), "rows,",
              len(block["warnings"]), "warnings, events", [int(y[:n].sum()) for n in SIZES],
              "Train loss differs from conditional on", distinct, "rows", flush=True)
    print("Maximum absolute errors", {k: float(v) for k, v in errors.items()})
    single_class()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
