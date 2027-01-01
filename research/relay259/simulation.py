"""Synthetic one-block illustration of the simultaneous SieveBoost bound."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from io import StringIO
from math import fsum, log, sqrt
import os
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from boostpaths.sieve_paths.bounds import penalties
from boostpaths.sieve_paths.gate import solve
from research.relay259.common import OUT, hash_file, require, save


PLAN = Path(__file__).with_suffix(".md")
PLAN_SHA = "9566ca15fd5f8db9869a200b14e75b3754022eeb8b9d74f76a660ddfc2d7222a"
CSV = OUT / "simulation.csv"
REPEATS, SEED, ALPHA, TOL = 640, 259037, .05, 1.e-10
BLOCKS, GROUPS, ROWS = 24, 768, 8448
SIZE = ROWS // BLOCKS
SCENARIOS = ("null", "alternative")
METHODS = ("sieve", "hoeffding", "rows", "loose")
EVENTS = ("active", "harm", "missed", "overclaim")


def draws():
    return np.random.Generator(np.random.PCG64(SEED)).random((REPEATS, GROUPS))


class Design:
    """Five adjacent blocks per window, with unequal exact copies in each block."""
    def __init__(self, scenario):
        require(scenario in SCENARIOS, "Unknown scenario")
        self.group = np.repeat(np.arange(GROUPS), np.tile([4, 8, 12, 20], GROUPS//4))
        k = np.arange(BLOCKS)
        mask = (k[:, None] - k[None, :]) % BLOCKS < 5
        self.base = np.full(BLOCKS, logit(.02))
        self.matrix = (logit(.12)-logit(.02))*mask
        self.truth = np.where(mask[:, 0] & (scenario == "alternative"), .12, .02)
        self.prob = np.repeat(self.truth, GROUPS//BLOCKS)
        self.row_base = np.repeat(self.base, SIZE)
        self.row_matrix = np.repeat(self.matrix, SIZE, axis=0)
        self.row_ids = np.arange(ROWS)
        self.init = np.logaddexp(0., self.base)
        self.oracle = self.gain(logit(self.truth)-self.base)
        # Standalone Hoeffding uses the full budget. All 24 directions are nonnegative.
        widths = np.add.reduceat(self.row_matrix, np.unique(self.group, return_index=True)[1], axis=0)
        self.range_charge = sqrt(.5*log(BLOCKS/ALPHA))*np.linalg.norm(widths, axis=0)

    def gain(self, delta):
        return SIZE*float((self.init - np.logaddexp(0., self.base+delta) + self.truth*delta).sum())

    def charges(self, y):
        args = self.row_base, self.row_matrix, y
        grouped = penalties(*args, self.group, ALPHA)[0]
        rows = penalties(*args, self.row_ids, ALPHA)[0]
        return dict(sieve=grouped, hoeffding=self.range_charge, rows=rows, loose=np.zeros(BLOCKS))

    def evaluate(self, uniforms):
        y = (uniforms < self.prob)[self.group]
        # The 352 logits and direction rows are identical within each block.
        # Scaling the objective and its penalty by 1/352 preserves its optimum.
        means = y.reshape(BLOCKS, SIZE).mean(1)
        errors = SIZE*(self.matrix.T @ (means-self.truth))
        results = {}
        for method, charge in self.charges(y).items():
            beta, lower, _ = solve(self.base, self.matrix, means, charge/SIZE)
            gain = self.gain(self.matrix @ beta)
            require(np.isfinite(gain) and gain <= self.oracle+1.e-8, "Above known optimum")
            missed = bool(np.any(errors-charge > TOL))
            overclaim = bool(lower*SIZE > gain + TOL)
            harm = gain < -TOL
            require(not harm or overclaim, "Nonnegative estimated lower bound expected")
            results[method] = dict(active=bool(np.any(beta > 0.)), harm=harm, missed=missed,
                                   overclaim=overclaim, gain=gain)
        return results


def _scenario(scenario):
    with threadpool_limits(limits=1):
        design = Design(scenario)
        runs = [design.evaluate(u) for u in draws()]
        rows = []
        for method in METHODS:
            row = dict(scenario=scenario, method=method, repeats=len(runs))
            for event in EVENTS:
                count = sum(r[method][event] for r in runs)
                row[event], row[event+"_rate"] = count, count/len(runs)
            mean = fsum(r[method]["gain"] for r in runs)/len(runs)
            rows.append(dict(**row, mean_gain=f"{mean:.12f}", gain_per_row=f"{mean/ROWS:.12f}",
                             oracle_per_row=f"{design.oracle/ROWS:.12f}", plan_sha256=PLAN_SHA))
        return rows


def run(check=False):
    require(hash_file(PLAN) == PLAN_SHA, "Changed simulation plan")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [r for scenario in pool.map(_scenario, SCENARIOS) for r in scenario]
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    blob = stream.getvalue().encode("ascii")
    require(hash_file(PLAN) == PLAN_SHA, "Changed simulation plan")
    if check:
        require(CSV.read_bytes() == blob, "Changed simulation output")
    else:
        save(CSV, blob)
    print(stream.getvalue(), end="")
    print("SHA-256", hash_file(CSV))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Repeat all synthetic draws and compare CSV bytes")
    run(**vars(parser.parse_args()))
