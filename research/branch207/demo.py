"""Replay a fitted hybrid model and audit a prediction offline, including its branch rules."""
import json
from unittest.mock import patch

import numpy as np

from boostpaths.fast_routes import CompiledAligned
from boostpaths.grown_routes import GrowingRouteBoost
from boostpaths.route_rules import regions
from boostpaths.subtree_trace import trace
from research.branch207 import run


def main():
    seed = 207011
    with patch.object(run.ref,"terms",run.terms):
        data,cols,_ = run.sample("interior",seed)
    x,y,z,_,_,valid,groups = data
    model = GrowingRouteBoost(n_estimators=128,random_state=seed,alignment="hybrid")
    model.fit(x,y,validation_indices=valid,groups=groups)
    snapshot = CompiledAligned().capture(model)
    raw = snapshot.decision_function(z)
    np.testing.assert_array_equal(raw,model.decision_function(z))
    with (run.OUT/"runs.jsonl").open(encoding="utf-8") as f:
        record = json.loads(f.readline())
    if (record["case"],record["seed"],record["model"],record["pred"])!=(
            "interior",seed,"hybrid",run.source.digest(raw)):
        raise ValueError("Prediction digest differs from study 207")
    bias,trees = trace(model,z[0])
    base,phi = snapshot.explain(z[:1],reference=x[0],groups=groups)
    np.testing.assert_allclose(base+phi.sum(),raw[0],atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(bias+sum(t.contribution for t in trees),raw[0],atol=1.e-10,rtol=0.)
    print("True interacting columns",cols[:4])
    print("Probability",snapshot.predict_proba(z[:1])[0,1],"logit",raw[0])
    print("Reference logit",float(np.asarray(base).item()),"five largest field effects")
    for j in np.argsort(-abs(phi[0]))[:5]:
        print(f"  x[{j}] {phi[0,j]:+.8f}")
    # Example of multivariate routing, chosen by weighted contribution to this row.
    rule = max((t for t in trees if t.continues),key=lambda t:abs(t.contribution))
    print("Path",rule.path,"tree",rule.tree,"weighted logit increment",rule.contribution)
    for d in rule.decisions:
        boxes = regions(model,rule.path,rule.tree,d.depth,d.parent)
        match, = [b for b in boxes if b.contains(z[0])]
        if match.branch!=d.branch:
            raise ValueError("Branch rule disagrees with trace")
        print(f"  level {d.depth}, branch {d.branch}, {d.family}",match.describe())


if __name__=="__main__":
    main()
