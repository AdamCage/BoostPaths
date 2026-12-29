"""063 bridge to 062. Paired local contributions on new synthetic histories."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
from study063 import HERE, save, synthetic, synthetic_jobs

from boostpaths.maxbias import MaxBiasBoost

sys.path.insert(0, str(HERE.parent / "gate062"))
from local_steps import inspect_steps


def job(args):
    common, x, y, test, truth, _, seed = synthetic(*args)
    fitted = MaxBiasBoost(mode="gate")._run(x, y, seed + 24576)[0]
    steps = inspect_steps(
        x, y, test, truth, SimpleNamespace(paths_=fitted), {"seed": seed}
    )
    out = []
    for label, idx in (
        ("all", range(1, 513)),
        ("first", range(1, 129)),
        ("last", range(385, 513)),
    ):
        rows = [s for s in steps if s["tree"] in idx]
        assert len(rows) == (96 if label == "all" else 24)
        rec = [v for v in rows if v["gate_depth"] > v["early_depth"]]
        pair = [v for v in rec if v["gate_pair"]]
        other = [v for v in rec if not v["gate_pair"]]
        result = dict(
            **common, window=label, count=len(rows), recover=len(rec), pair=len(pair)
        )
        for key, sub in (("all", rows), ("pair", pair), ("other", other)):
            result[key + "_loss"] = sum(
                v["gate_risk"] - v["early_risk"] for v in sub
            ) / len(rows)
            result[key + "_match"] = sum(v["early_match"] for v in sub) / len(rows)
        for tag in ("loss", "match"):
            assert np.isclose(
                result["all_" + tag],
                result["pair_" + tag] + result["other_" + tag],
                atol=1.0e-14,
            )
        out.append(result)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    jobs = list(synthetic_jobs())
    results = job(jobs[0])
    with ProcessPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(pool.map(job, jobs[1:]), 2):
            results.extend(batch)
            if i % 384 == 0:
                print(i, len(jobs), flush=True)
    save("gate_steps", pd.DataFrame(results), args.check)
