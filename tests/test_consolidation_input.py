"""Classifier schema and splitting tests using only synthetic rows."""
import numpy as np
import pandas as pd
import pytest

from boostpaths.consolidated._schema import Schema
from boostpaths.consolidated._split import prepare
from research.consolidation.adapters import Encoder, split_valid


def example():
    return pd.DataFrame(dict(num=np.arange(80, dtype=float), city=["A", "B", "A", None]*20,
                             blank=np.full(80, np.nan), constant=np.ones(80))), np.arange(80)%2


def test_dataframe_alignment_and_missing():
    x,y = example()
    x.loc[4, "num"] = np.nan
    x.city = x.city.astype("category")
    schema, classes, t, v = prepare(x.iloc[:60], y[:60], 17, eval_set=(x.iloc[60:], y[60:]))
    assert schema.names == tuple(x)
    assert schema.cats == (1,)
    assert np.array_equal(classes, [0,1])
    q = pd.DataFrame([[None, "other", None, None]], columns=list(x))
    np.testing.assert_array_equal(schema.transform(q), [[30, 0, 0, 0]])
    with pytest.raises(ValueError, match="order"):
        schema.transform(q[list(x)[::-1]])
    with pytest.raises(ValueError, match="Column"):
        schema.transform(q.to_numpy())
    assert np.isfinite(t["x"]).all() and np.isfinite(v["x"]).all()


def test_only_train_dictionary_and_imputation():
    a = np.arange(40, dtype=float).reshape(-1, 2)
    a[:, 1] = np.arange(len(a))%3
    a[1,1] = np.nan
    y = np.arange(len(a))%2
    b = a + 1_000
    b[0,0] = np.nan
    s, _, train, valid = prepare(a, y, 42, cat_features=[1], eval_set=(b, y))
    e = Encoder().fit(a, [1])
    np.testing.assert_array_equal(train["x"], e.transform(a))
    np.testing.assert_array_equal(valid["x"], e.transform(b))
    assert np.all(valid["x"][:,1]==0) and valid["x"][0,0]==0
    assert s.transform([[10, 2]])[0,1] == e.transform(np.array([[10,2]]))[0,1]
    stop, cal = split_valid({"g":valid["g"]}, 42)
    assert np.array_equal(valid["stop"], stop) and np.array_equal(valid["cal"], cal)


def test_group_and_future_guards():
    x,y = example()
    g = np.arange(80)//2
    a, b = x.iloc[:60],x.iloc[60:]
    with pytest.raises(ValueError, match="shared"):
        prepare(a,y[:60],42,eval_set=(b,y[60:]),groups=g[:60],eval_groups=g[:20])
    with pytest.raises(ValueError, match="shared"):
        prepare(a,y[:60],42,eval_set=(x.iloc[59:],y[59:]))
    with pytest.raises(ValueError, match="eval_time"):
        prepare(x,y,42,time=g)
    with pytest.raises(ValueError, match="precede"):
        prepare(a,y[:60],42,eval_set=(b,y[60:]),time=g[:60],eval_time=g[:20])
    repeated = np.arange(20)+100
    repeated[-1] = repeated[0]
    with pytest.raises(ValueError, match="time boundary"):
        prepare(a,y[:60],42,eval_set=(b,y[60:]),time=g[:60],eval_time=g[60:],
                groups=g[:60],eval_groups=repeated)
    _,_,t,v = prepare(a,y[:60],42,eval_set=(b,y[60:]),time=g[:60],eval_time=g[60:],
                     groups=g[:60],eval_groups=g[60:])
    assert max(v["time"][v["stop"]]) < min(v["time"][v["cal"]])
    assert not set(t["g"]).intersection(v["g"])


def test_frequency_and_validation_contract():
    x,y = example()
    w = np.tile([0., .5, 1., 1.5], 20)
    _,_,t,v = prepare(x,y,38,groups=np.arange(80)//4,sample_weight=w)
    assert len(t["x"])+len(v["x"]) == 120
    assert not set(t["g"]).intersection(v["g"])
    assert not set(v["g"][v["stop"]]).intersection(v["g"][v["cal"]])
    for weight in [np.full(80, np.nan), -np.ones(80), np.zeros(80), np.full(80, np.pi)]:
        with pytest.raises(ValueError):
            prepare(x,y,38,sample_weight=weight)
    with pytest.raises(ValueError, match="eval_set"):
        prepare(x,y,38,eval_sample_weight=w)
    with pytest.raises(ValueError, match="two classes"):
        prepare(x,y*0,38)
    with pytest.raises(ValueError, match="distinct"):
        prepare(x,y,38,groups=np.zeros(80))
    with pytest.raises(ValueError, match="categorical"):
        prepare(x,y,38,cat_features=["bogus"])
    with pytest.raises(ValueError):
        prepare(x,y,38,cat_features=["city", 1])
    with pytest.raises(ValueError):
        prepare(x,y,38,cat_features=[])


def test_string_labels_automatic_split():
    x,y=example()
    y=np.where(y, "yes", "no")
    _,labels,a,b=prepare(x, y, 34)
    assert list(labels)==["no","yes"]
    assert np.ptp(a["y"]) and np.ptp(b["y"])
    assert np.isfinite(a["x"]).all() and np.isfinite(b["x"]).all()


def test_eval_types_do_not_change_train_dictionary():
    a = np.column_stack((np.arange(30)%3, np.arange(30)))
    b = np.column_stack((np.arange(10)%3, 50+np.arange(10))).astype(str)
    s, _, train, valid = prepare(a, np.arange(30)%2, 12, cat_features=[0],
                                 eval_set=(b, np.arange(10)%2))
    np.testing.assert_array_equal(train["x"], s.transform(a))
    assert np.all(train["x"][:,0] > 0) and np.all(valid["x"][:,0] == 0)


def test_common_frequency_scale_and_missing_mixed_inputs():
    x,y=example()
    _,_,t,v=prepare(x.iloc[:60],y[:60],42,sample_weight=np.full(60,.5),
                    eval_set=(x.iloc[60:],y[60:]),eval_sample_weight=np.ones(20))
    assert len(t["y"])==60 and len(v["y"])==40
    with pytest.raises(ValueError,match="labels"):
        prepare(x,["bad"]*79+[np.nan],42)
    with pytest.raises(ValueError,match="labels"):
        prepare(x,["bad"]*79+[1],42)
    with pytest.raises(ValueError,match="missing"):
        prepare(x,y,42,groups=[str(i) for i in range(79)]+[np.nan])
