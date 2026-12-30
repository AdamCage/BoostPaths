"""Independent checks for model selection, attribution logs and matched controls."""
import json

import numpy as np
import pandas as pd
import pytest

from research.tables129 import run as historical
from research.factor136 import run as factor
from research.match137 import run as repeat
from research.concentrate139 import comparison


def test_frozen_selection_and_replay_signature():
    assert historical.selected()=="single"
    rows = [json.loads(v) for v in (historical.OUT/"runs.jsonl").read_bytes().splitlines()]
    assert len(historical.tables(rows)["tasks"])==300
    rows[0]["explain"]["error"]=1.
    with pytest.raises(ValueError):
        historical.tables(rows)


def test_difference_of_differences():
    x = np.arange(20)*.001
    # A pure weighting effect shared by all three geometries.
    data = pd.DataFrame({name:x*(1+i//2)+x*x*(i%2) for i,name in enumerate(factor.ARMS)})
    effects = factor.effects(data).set_index("contrast")
    assert effects.loc["interaction","delta"]==pytest.approx(0.,abs=1e-14)
    assert effects.loc["geometry","delta"]==pytest.approx(-x.mean())
    assert effects.loc["weights","delta"]==pytest.approx(-(x*x).mean())


@pytest.mark.parametrize("library",repeat.LIBS)
def test_complete_traces(library):
    rng = np.random.default_rng(411)
    x = rng.normal(size=(192,6))
    y = (x[:,0]+x[:,1]+rng.normal(size=len(x))>0).astype(int)
    a,b,u,v = x[:112],y[:112],x[112:],y[112:]
    cfg = repeat.old.configs(library,len(a),902)[0]
    curve,trace,err = repeat.trajectory(library,cfg,a,b,u,v,12)
    model,logs = repeat.lib._train(library,cfg,a,b,12,(u,v))
    assert np.array_equal(curve,logs)
    assert trace.shape==(12,80)
    for i in [1,6,12]:
        fitted = repeat.lib._train(library,cfg,a,b,i)[0]
        direct = repeat.old._Control(library,[fitted],np.ones(1)).decision_function(u)
        np.testing.assert_allclose(direct,trace[i-1],atol=2e-6)
    assert err<1e-5


def test_single_path_control_picks_best_observed_point():
    y = np.array([0,1])
    traces = [np.zeros((2,2)) for _ in range(6)]
    traces[3][1] = [-10.,10.]
    curves = [np.mean(np.logaddexp(0.,f)-y*f,axis=1) for f in traces]
    w,n,i,k = repeat.choose(curves,traces,y,51)
    assert (i,k)==(3,2)
    assert np.argmax(w)==3 and n[i]==2


def test_comparison_rejects_mismatched_tasks_and_counters():
    df = pd.read_csv("results/132/tasks.csv")
    ours = df[df.model.isin(["adaptive","paired"])].copy()
    ours.model = ours.model.replace({"adaptive":"mean","paired":"concentrated"})
    others = df[df.model.isin(repeat.LIBS)]
    ours["logloss"] = np.arange(len(ours))/100.
    others = others.assign(logloss=np.arange(len(others))/100.)
    result = comparison.compare(ours,others)
    assert result["effects"].shape[0]==24
    with pytest.raises(ValueError):
        comparison.compare(ours.iloc[:-1],others)
    ours.loc[ours.index[0],"top3"] = .00001
    with pytest.raises(ValueError):
        comparison.compare(ours,others)
