"""Exploratory paired replay of the 512 existing sequential development histories."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH.parent / "src"), str(RESEARCH / "local_phase")]
from assessment import SERIES, conditional, draw, panel, weight
from boostpaths.local_phase import _path, _pilot
from boostpaths.sequential_phase import SequentialPhaseBoost

SERIES["prefix"] = 60104


def replay(key):
    k, world, r = key
    test = panel("prefix", k, world)
    x, y, seed = draw("prefix", k, world, r, 128)
    seq = SequentialPhaseBoost(k=k, seed=seed).fit(x, y)
    p = _pilot(x, y, test.x, k, seed)[:, len(y):]
    tau = seq.detector_.times(p)
    hard = p[tau, np.arange(len(tau))]
    soft = hard + seq.gain_ * (p[-1] - hard)
    cv = p[seq.global_transition_]
    soft_cv = cv + seq.gain_ * (p[-1] - cv)
    fixed = _path(test.x, seq.trees_, k, seq.initial_, tau, seq.gain_)[-1]
    path, actual = seq.path_and_transition(test.x)
    np.testing.assert_array_equal(actual, seq.detector_.times(path))
    np.testing.assert_allclose(
        _path(test.x, seq.trees_, k, seq.initial_, actual, seq.gain_)[-1],
        path[-1], atol=1e-12, rtol=0,
    )
    predictions = dict(cv=cv, soft_cv=soft_cv, hard=hard, soft=soft,
                       fixed=fixed, sequential=path[-1])
    w = weight(y, k)
    row = {name: conditional(z, test).mean() * w for name, z in predictions.items()}
    return dict(k=k, world=world, r=r, change=np.mean(tau != actual), weight=w, **row)


def main(workers):
    keys = list(product((1, 2, 3, 8), ("additive", "contrast"), range(64)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(replay, keys, chunksize=2), 1):
            rows.append(row)
            if i % 64 == 0:
                print(i, "histories replayed", flush=True)
    index = ["k", "world", "r"]
    df = pd.DataFrame(rows).set_index(index).sort_index()
    ref = pd.read_csv(RESEARCH / "local_phase" / "sequential_draws.csv.gz")
    methods = ref.pivot(index=index, columns="mode", values="risk").sort_index()
    aux = ref[ref["mode"] == "sequential"].set_index(index).sort_index()
    assert df.index.equals(methods.index) and df.index.equals(aux.index)
    for field, expected in (("cv", methods.cv), ("sequential", methods.sequential),
                            ("change", aux.change), ("hard", aux.hard_loss)):
        print(field, "maximum absolute error", (df[field] - expected).abs().max())
        np.testing.assert_allclose(df[field], expected, atol=1e-9, rtol=0)
    df["global"] = methods["global"]
    df["random"] = aux.hard_loss - aux.hard_adv
    df["local"] = methods.local
    df.to_csv(HERE / "phase_replay.csv", float_format="%.13g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
