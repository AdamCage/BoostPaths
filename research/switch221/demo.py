"""Fit one archived model, then evaluate its entire six-variable binary cube."""
import argparse
import json
from pathlib import Path

import numpy as np

from boostpaths.fast_routes import CompiledAligned
from boostpaths.partition_table import _encode
from boostpaths.switch_paths import SwitchRouteBoost
from research.conditional219 import run as generator

TARGET = Path("results/221/demo.json")


def evaluate():
    seed = 222011
    (x, y, test, _, _, val, groups), cols, _ = generator.sample("silent", seed)
    model = SwitchRouteBoost(n_estimators=128, random_state=seed)
    model.fit(x, y, validation_indices=val, groups=groups)
    archive = json.loads(Path("results/222/runs.jsonl").read_bytes().splitlines()[0])
    snapshot = CompiledAligned().capture(model)
    if generator.source.digest(snapshot.decision_function(test)) != archive["pred"]:
        raise ValueError("Example no longer matches study 222")
    i = model.switch_index_
    rule = model.switch_["refit"]
    _, cuts, _, trees = model.estimators_[i]
    tree, = trees
    order = [*rule["columns"], rule["left"]["column"], rule["right"]["column"]]
    if set(order) != set(cols):
        raise ValueError("Bad support")
    cut = [*rule["cuts"], rule["left"]["cut"], rule["right"]["cut"]]
    grid = np.zeros((64, x.shape[1]))
    grid[:, order] = np.where(np.arange(64)[:, None] & (1 << np.arange(6)), 1., -1.)
    leaf = tree.indices(_encode(grid, cuts))
    raw = snapshot.decision_function(grid)
    prob = snapshot.predict_proba(grid)[:, 1]
    base, phi = snapshot.explain(grid, reference=grid[0])
    base2, phi2 = model.explain(grid, reference=grid[0])
    np.testing.assert_array_equal(phi, phi2)
    np.testing.assert_array_equal(base, base2)
    np.testing.assert_array_equal(raw, model.decision_function(grid))
    np.testing.assert_allclose(base+phi.sum(1), raw, rtol=0., atol=1e-12)
    np.testing.assert_allclose(phi[:, sorted(set(range(x.shape[1]))-set(order))], 0., atol=1e-12)
    def row(j):
        return dict(leaf=int(leaf[j]), raw=float(raw[j]), prob=float(prob[j]),
                    phi=phi[j, order].tolist())
    out = dict(seed=seed, pred=archive["pred"], columns=order, truth=cols.tolist(),
               thresholds=[float(cuts[j][k-1]) for j,k in zip(order,cut,strict=True)],
               orientation=rule["orientation"], direction=[rule[k]["direction"] for k in ("left","right")],
               tree=tree.values.tolist(), weight=float(model.weights_[i]), index=i,
               rows=[row(j) for j in range(len(grid))])
    print("Selected rule", rule)
    print("Physical thresholds", out["thresholds"])
    print("Ensemble weight", out["weight"], "Example mask 16", row(16))
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(evaluate(), sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if args.build:
        with TARGET.open("xb") as file:
            file.write(data)
    if data != TARGET.read_bytes():
        raise ValueError("Demo changed")
    print("All 64 predictions and attributions reproduced.")
