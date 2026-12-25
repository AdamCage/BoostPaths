"""Post-hoc sensitivity to a single-leaf first LightGBM tree in 037 and 038."""
from pathlib import Path
import argparse
import json

import numpy as np

from . import temporal_inference as inference, temporal_core as c
from .temporal_meta import prediction


def analyze(stage):
    folder = Path(f"results/{stage:03d}")
    records = inference.panel(stage, folder)
    # Large training energy flags models for a direct, deterministic dump check.
    flags = [(w,r,m,j) for (w,r,h), groups in records.items() if h == "h0"
             for m, rows in groups.items() for j,v in enumerate(rows) if v["energy"] > .8]
    diagnostics = []
    for w,r,m,j in flags:
        data = c.simulation(stage,w,r)["train"]
        model = c.lightgbm(data.X,data.y,m,c.seed_for(stage,w,r)+10+j)
        v,_ = c.trace(model,data.X)
        assert np.ptp(v[:,0]) == 0. and model.dump_model()["tree_info"][0]["num_leaves"] == 1
        np.testing.assert_allclose(c.complexity(v)["C"],records[w,r,"h0"][m][j]["C"])
        rate = data.y.mean()
        np.testing.assert_allclose(v[0,0], np.log(rate/(1-rate)), atol=1e-10)
        chosen = min(range(8), key=lambda k:records[w,r,"h0"][m][k]["validation"])
        diagnostics.append(dict(world=w, rep=r, profile=m, start=j, chosen=chosen==j,
                                rate=rate, first=v[0,0], **c.complexity(v)))
        for h in c.OUTCOMES[stage]:
            records[w,r,h][m].pop(j)
    summary, _ = inference.matched(stage,records) if stage == 37 else prediction(stage,records)
    results = dict(flags=diagnostics, primary=summary["primary"])
    if stage == 38:
        results["rmse"] = {m:summary["contrasts"]["x15"][m]["rmse"]
                           for m in ("base","C","A","both","relative","Cpi")}
    else:
        results["pairs"] = summary["pairs"]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    file = Path("results/038/sensitivity.json")
    data = c.encode({str(stage):analyze(stage) for stage in (37,38)})
    if args.write:
        file.write_bytes(data)
    if json.loads(file.read_bytes()) != json.loads(data):
        raise ValueError("Sensitivity mismatch")
    print(data.decode())


if __name__ == "__main__":
    main()
