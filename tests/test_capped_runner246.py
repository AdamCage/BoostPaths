"""Train the public interface separately from the benchmark runner."""
import json
import os

import numpy as np
import pytest

from boostpaths.capped_paths import RelayBoost
from research.capped246 import audit, data, ledger, records, search, tables


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_246_AUDIT")!="1",reason="Requires prepared source panels")
@pytest.mark.parametrize("task",["svmguide1","pgcb","nba"])
def test_from_public_api(task):
    book,rows,fits,_ = tables.inputs()
    k = tables.index(task,"relay",book)
    pairs = [data.part(task,i) for i in range(3)]
    x,y = (np.concatenate(a) for a in zip(*pairs[:2]))
    stop = np.arange(len(pairs[0][0]),len(y))
    trials = book[task]["policies"]["relay"]["choices"]["matched"]
    m = RelayBoost(trials=trials).fit(x,y,validation_indices=stop)
    assert m.choice_==k[2]
    for i,curve in enumerate(m.validation_curves_):
        assert ledger.path_hash(curve.tolist())==rows[task,"flat",i]["hash"]
    np.testing.assert_allclose(m.correction_,rows[k]["cal"]["relay"]["theta"],rtol=0.,atol=1.e-12)
    z,w = pairs[2]
    for predictor,name in ((m.original_,"raw"),(m,"relay")):
        result = audit.metrics(w,predictor.decision_function(z))
        assert result==fits[k]["scores"][name]


def test_gate_and_joint_measurements_together(monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(5000,8))
    y = ((x[:,0]>0) ^ (x[:,1]>0) ^ (x[:,3]>.9) ^ (rng.random(len(x))<.1)).astype(int)
    blocks = [(x[:3000],y[:3000]),(x[3000:4000],y[3000:4000]),(x[4000:],y[4000:])]
    monkeypatch.setattr(data,"part",lambda t,j: blocks[j])
    key = ("synthetic","flat",0)
    row = search.fit(key,search.z.settings(0,20,"flat"),*blocks[:2])[0]
    r = audit.evaluate(key,row,["flat","relay"])
    records.validate(key,json.loads(ledger.encode(r)),row,list(r["display"]),{"synthetic":{"width":8}})
    assert r["tree"]["continued"]>0
    assert len(r["joint"]["preserve"])==8
