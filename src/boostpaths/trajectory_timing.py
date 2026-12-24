"""Descriptive fit-time comparison for identical tree settings, after compilation."""
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from .cli import dump, sha
from .cycle3 import read
from .intervention import fit, load_panel
from .trajectory import MODES


def measure():
    cfg = read(Path("experiments/011.json"))
    trial, repeats = 1, 15
    data = load_panel(cfg, ("credit", 0, 9))
    rng = np.random.default_rng(901112)
    times = {key: [] for key in MODES}
    order = []
    with threadpool_limits(limits=1):
        for i in range(repeats+2):
            round_order = rng.permutation(MODES).tolist()
            if i >= 2:
                order.append(round_order)
            for name in round_order:
                tic = perf_counter_ns()
                model = fit(cfg, name, trial, data.X, data.y, data.high, data.seed)
                elapsed = (perf_counter_ns()-tic)/1.e6
                if i >= 2:
                    times[name].append(elapsed)
                del model
    methods = {}
    for key, observations in times.items():
        low, med, high = np.quantile(observations, [.25, .5, .75])
        ratio = np.array(observations)/np.array(times["standard"])
        methods[key] = dict(samples_ms=observations, q1_ms=low, median_ms=med, q3_ms=high,
                            median_paired_ratio=float(np.median(ratio)))
    return dict(cpu=platform.processor(), os=platform.platform(), python=platform.python_version(),
                versions={k: version(k) for k in ("numpy", "numba", "llvmlite")},
                protocol_sha256=read(Path("results/011/manifest.json"))["protocol_sha256"],
                code=sha(Path(__file__)), experiment="011", replicate=0, n_high=9, trial=trial,
                repeats=repeats, warmups=2, threads=1, order=order, methods=methods)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    target = parser.parse_args().out
    if target.exists():
        raise ValueError("Choose a new timing file")
    target.parent.mkdir(parents=True, exist_ok=True)
    record = measure()
    dump(target, record)
    for name, result in record["methods"].items():
        print(name, round(result["median_ms"], 3), round(result["median_paired_ratio"], 4))
