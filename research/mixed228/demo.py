"""Train the first mixed example through the public API and check its archive."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from boostpaths.fast_routes import CompiledAligned
from boostpaths.step_switch import CompetingRouteBoost
from research.mixed228.run import sample, source


def main():
    (x,y,z,_,_,valid,groups),_,_ = sample("mixed",228011)
    model = CompetingRouteBoost(n_estimators=128,random_state=228011)
    model.fit(x,y,validation_indices=valid,groups=groups)
    row = json.loads(Path("results/228/runs.jsonl").read_bytes().splitlines()[0])
    snapshot = CompiledAligned().capture(model)
    raw = snapshot.decision_function(z)
    if row["pred"]!=source.digest(raw) or row["info"]!=json.loads(source.encode(model.competition_)):
        raise ValueError("Archived trajectory changed")
    np.testing.assert_array_equal(raw,model.decision_function(z))
    baseline,phi = snapshot.explain(z[:32],reference=x[0],groups=groups)
    np.testing.assert_allclose(baseline+phi.sum(1),raw[:32],atol=1.e-10,rtol=0.)
    print("Selected terms",model.competition_["refit"])
    print("Actions",Counter(model.competition_["sequence"]))
    print("Validation weights",model.weights_)
    print("First probability",snapshot.predict_proba(z[:1])[0,1])
    print("Matched all 4096 test predictions and checked 32 local decompositions.")


if __name__=="__main__":
    main()
