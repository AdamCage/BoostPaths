"""Run 'python example.py fit', then 'python example.py read' in a fresh directory."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.base import clone

from boostpaths import BoostPathsClassifier
from boostpaths.maxbias import MaxBiasBoost  # existing public import
from boostpaths.cli import main                 # original console entry


def fixture():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(612,6))
    x[:,2]=rng.integers(0,7,len(x))
    classes=np.array(["no","yes"])
    y=classes[(x[:,0]+.4*x[:,1]-.7*(x[:,2]==2)+rng.normal(size=len(x))>.2).astype(int)]
    x[::17,3]=np.nan
    x[-1,2]=57
    return x[:600],y[:600],x[600:]


def fit():
    X,y,q=fixture()
    model=BoostPathsClassifier(random_state=42)
    model.fit(X,y,cat_features=[2])
    if model.fallback_:
        raise RuntimeError("The smoke check must fit a nonconstant estimator")
    probability=model.predict_proba(q)
    np.testing.assert_allclose(probability.sum(1),1.,rtol=0.,atol=1e-14)
    np.testing.assert_array_equal(model.predict(q),model.classes_[probability.argmax(1)])
    raw=model.decision_function(q)
    np.testing.assert_allclose(expit(raw),probability[:,1],rtol=0.,atol=1e-14)
    assert np.ptp(raw)>0 and clone(model).get_params()==model.get_params()
    model.save("model.bp")
    np.save("raw.npy",raw,allow_pickle=False)
    print("Selected",model.profile_,"with",model.n_models_,"inference models")
    print(probability[:3])


def read():
    q=fixture()[-1]
    model=BoostPathsClassifier.load("model.bp")
    raw=model.decision_function(q)
    np.testing.assert_array_equal(np.load("raw.npy",allow_pickle=False),raw)
    intercept,effects=model.explain(q)
    error=float(np.max(abs(intercept+effects.sum(1)-raw)))
    if error>1e-8:
        raise ArithmeticError("Attribution error")
    base,phi=model.shapley(q,reference=q[:2])
    shapley_error=float(np.max(abs(base+phi.sum(1)-raw)))
    np.testing.assert_allclose(base+phi.sum(1),raw,rtol=0.,atol=1e-8)
    for j,last in enumerate(model.staged_decision_function(q),1):
        pass
    np.testing.assert_allclose(last,raw,rtol=0.,atol=1e-9)
    record=dict(package=version("boostpaths"),rows=len(q),profiles=len(model.attempts_),
                selected=model.profile_,models=model.n_models_,stages=j,exact_reload=True,
                max_explanation_error=error,legacy_imports=True,legacy_cli=True,
                max_shapley_error=shapley_error,size_bytes=Path("model.bp").stat().st_size)
    Path("verified.json").write_text(json.dumps(record),encoding="utf-8")
    print(record)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["fit","read"])
    (fit if p.parse_args().step=="fit" else read)()
