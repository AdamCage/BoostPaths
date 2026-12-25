"""Replay the adaptive arms of 057 at repeat zero without the adaptive wrapper.

The generator and the tree engine are shared with the study. Bin assignments,
mode settings and logit-based metrics are computed independently.
Run with PYTHONPATH=src in env/regularization:
python research/replay_057.py outputs/risk057
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from boostpaths import noise_tree, risk_worlds


WORLDS = ("null", "linear", "interaction", "additive", "rare", "proxy")
SIZES, DIMS = (128, 512), (10, 100)
STEPS = (5, 20, 40, 80)
SIGNAL = {"null": 0, "linear": 3, "interaction": 3, "additive": 3, "rare": 1, "proxy": 2}
COUNTERS = ("trees", "leaves", "splits", "changed", "queue_changed", "q_best", "q_selected",
            "queue_q_best", "admitted", "candidates", "scanned", "rejected")
RISKS = {"train", "loss", "excess", "excess_brier", "mean_prediction", "loss_in", "loss_out",
         "drift"}
KERNEL = {
    "adaptive": "shared",
    "adaptive_independent": "independent",
    "adaptive_uniform": "uniform",
    "adaptive_quadratic": "quadratic",
    "fixed_wide": "shared",
    "fixed_mid": "shared",
}


def settings(mode, y):
    # 1 - (p_1 - p_0)^2 = 4 p_1 p_0. Both sizes are powers of two.
    imbalance = np.mean(np.where(y, 1., -1.))
    u = {"fixed_wide": 1., "fixed_mid": .5}.get(mode, 1. - imbalance**2)
    return KERNEL[mode], .10 + .75*u**2, .25 + .75*u


def prepare(x, query):
    # Compute the fifteen lower order statistics only on the training prefix.
    edges = np.sort(x, axis=0)[np.arange(1, 16)*(len(x)-1)//16]
    if not (np.diff(edges, axis=0) > 0).all():
        raise ValueError("Unexpected tied bin edges")
    bins = np.empty(query.shape, dtype=np.uint8)
    for j in range(x.shape[1]):
        bins[:, j] = np.count_nonzero(query[:, j, None] > edges[:, j], axis=1)
    return noise_tree.Prepared(np.asfortranarray(bins[:len(x)]), bins, tuple(edges.T), 16)


def conditional(p, z):
    return np.mean(p*np.logaddexp(0., -z) + (1.-p)*np.logaddexp(0., z))


def measures(y, p, margins, inside):
    train, test, drift = np.split(margins, [len(y), len(y)+len(p)])
    pred = np.exp(-np.logaddexp(0., -test))
    return dict(
        train=np.mean(np.logaddexp(0., np.where(y, -train, train))),
        loss=conditional(p, test),
        excess=np.mean(p*(np.log(p) + np.logaddexp(0., -test))
                       + (1.-p)*(np.log1p(-p) + np.logaddexp(0., test))),
        excess_brier=np.mean(p*(1.-pred)**2 + (1.-p)*pred**2 - p*(1.-p)),
        mean_prediction=pred.mean(),
        constant=int(np.all(test == test[0])),
        drift=conditional(p, drift) if drift.size else None,
        loss_in=conditional(p[inside], test[inside]) if inside is not None else None,
        loss_out=conditional(p[~inside], test[~inside]) if inside is not None else None,
    )


def refit(world):
    sample = risk_worlds.draw(world, 0, series=100)
    if sample.prob.shape != (16384,) or (sample.drift is not None) != (world == "proxy"):
        raise ValueError("Unexpected test set")
    inside = sample.query[:, 0] > 1.2815515655446004 if world == "rare" else None
    seed = 57_010_000 + 100*WORLDS.index(world)
    for n in SIZES:
        y = sample.y[:n]
        for d in DIMS:
            x = sample.x[:n, :d]
            blocks = [x, sample.query[:, :d]]
            if sample.drift is not None:
                blocks.append(sample.drift[:, :d])
            data = prepare(x, np.concatenate(blocks))
            for mode in KERNEL:
                kernel, eps, tau = settings(mode, y)
                run = noise_tree.fit(data, y, kernel, seed, STEPS, epsilon=eps, tau=tau,
                                     depth=3, leaves=6, min_data=10, min_hessian=1, l2=3, eta=.07)
                tol = 1e-12*np.maximum(1., run.queue_q_best)
                if not ((run.q_selected + tol >= (1.-eps)*run.queue_q_best)
                        & (run.q_selected <= run.q_best + tol)
                        & (run.q_best <= run.queue_q_best + tol)).all():
                    raise AssertionError((world, n, d, mode, "gain"))
                for j, t in enumerate(STEPS):
                    scores = measures(y, sample.prob, run.logits[:, j], inside)
                    scores.update(events=int(y.sum()), seed=seed, epsilon=eps,
                                  tau=None if kernel == "uniform" else tau)
                    scores.update({field: getattr(run, field)[j].item() for field in COUNTERS})
                    counts = run.feature_counts[j]
                    scores.update(first=int(counts[0]), signal=int(sum(counts[:SIGNAL[world]])),
                                  proxies=int(sum(counts[2:10])) if world == "proxy" else None)
                    yield (world, n, d, mode, t), scores


def histories(source):
    if source.is_dir():
        for world in WORLDS:
            yield json.loads((source / f"{world}-0.json").read_bytes())
    else:
        with gzip.open(source, "rb") as stream:
            for line in stream:
                block = json.loads(line)
                if block["repeat"] == 0:
                    yield block


def verify(source):
    rows = {}
    seen = set()
    for block in histories(source):
        world = block["world"]
        if world not in WORLDS or world in seen or block["repeat"] != 0:
            raise AssertionError((world, "unexpected block"))
        seen.add(world)
        for row in block["rows"]:
            if row["world"] != world or row["repeat"] != 0:
                raise AssertionError("Mismatched history")
            if row["n"] not in SIZES or row["method"] not in KERNEL:
                continue
            key = (world, row["n"], row["d"], row["method"], row["step"])
            if key in rows:
                raise AssertionError((key, "duplicate"))
            rows[key] = row
    expected = len(WORLDS)*len(SIZES)*len(DIMS)*len(KERNEL)*len(STEPS)
    if seen != set(WORLDS) or len(rows) != expected:
        raise AssertionError((seen, len(rows), expected))

    errors = defaultdict(float)
    for world in WORLDS:
        events = {}
        for key, scores in refit(world):
            row = rows.pop(key)
            for name, value in scores.items():
                observed = row[name]
                if value is None or name not in RISKS:
                    if value != observed:
                        raise AssertionError((key, name, observed, value))
                else:
                    error = abs(observed - value)
                    if not error <= 1e-12:
                        raise AssertionError((key, name, observed, value))
                    errors[name] = max(error, errors[name])
            events[key[1]] = scores["events"]
        print(world, "events", events, flush=True)
    if rows:
        raise AssertionError("Unmatched saved rows")
    print(expected, "rows checked, maximum absolute errors",
          {name: float(value) for name, value in errors.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Checkpoint folder or compressed histories JSONL")
    verify(parser.parse_args().source)
