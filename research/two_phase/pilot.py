"""Sample size from paired training draws on development seeds only."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import math
import csv
import numpy as np
from boostpaths.phase_model import fit_path
from laws import TASKS, WORLDS, conditional, evaluation, draw, weight

HERE = Path(__file__).parent


def run(key):
    k, world = key
    te = evaluation("pilot", k, world)
    diffs = []
    for r in range(32):
        x, y, seed = draw("pilot", k, world, 128, r)
        a,b = [fit_path(x,y,te.x,k,m,seed)[-1,len(x):].copy() for m in ("late","shrink")]
        diffs.append(weight(y,k)*np.mean(conditional(a,te)-conditional(b,te)))
    return k, world, np.std(diffs, ddof=1)


def choose(sd):
    return max(128,min(320,32*math.ceil((1.96*sd/.002)**2/32)))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run,product(TASKS,WORLDS)))
    reps = choose(max(t[-1] for t in results))
    with (HERE/"pilot.csv").open("w",encoding="utf-8",newline="") as file:
        w = csv.writer(file,lineterminator="\n")
        w.writerow(["k","world","sd","selected_R"])
        for row in results:
            w.writerow([*row,reps])
    print(results, reps)
