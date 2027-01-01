"""S/H validation contracts. Only the small public synthetic fixture enters a fit."""
from contextlib import nullcontext
import io
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from research.consolidation import adapters as ad, confirmation_data as conf
from research.consolidation.engine import PLAN, fingerprint
from research.consolidation.finalists import no_ctr
from research.consolidation.measurement import benchmark
from research.consolidation.pilot import fixture
from research.consolidation.score import unit_loss
from research.consolidation.transfer import pick


def test_unit_weighted_loss():
    x=np.array([0.,0.,1.])
    y=np.array([0,1,1])
    v=unit_loss(y,x,np.array([0,0,1]))
    assert v==pytest.approx((np.log(2)+np.log1p(np.exp(-1)))/2)


@pytest.mark.parametrize("name",ad.RIVALS+ad.BASIC)
def test_locked_full_caller(name):
    meta,t,v,x=fixture()
    with no_ctr() if name=="catboost" else nullcontext():
        m=ad.fit_one(name,meta,t,v,8,4,PLAN["seed"])
    if name=="catboost":
        assert m.model.get_all_params()["one_hot_max_size"]==65535
    y,record=benchmark(m,0.,x,False,name)
    assert record["p95"]>=record["p50"]>0
    assert record["serialized_bytes"]>0 and record["batch_rows"]==1024
    assert record["trees"]>0 or name in ad.BASIC
    assert len(record["calls"])==len(record["batch_times"])==5
    np.testing.assert_array_equal(m.predict(x),y)


def test_unaffordable_or_failed_transfer_is_not_selectable():
    rows=[dict(reference="c",candidate=n,mean=m,p95_ratio=r,failures=f)
          for n,m,r,f in [("a",-.1,.1,1),("b",-.02,.5,0),("d",-.0002,.86,0)]]
    assert pick(rows,"c",{"b"})[0]=="c"
    rows.append(dict(reference="c",candidate="e",mean=.0002,p95_ratio=.79,failures=0))
    assert pick(rows,"c",{"b"})[0]=="e"
    assert pick(rows,"c",set())[0]=="b"


def test_external_columns_exclude_total_components_and_id():
    df=pd.DataFrame({col:np.arange(12) for col in
        "instant registered casual cnt season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()})
    df["dteday"]="2021-11-04"
    z=io.BytesIO()
    with ZipFile(z,"w") as a:
        a.writestr("hour.csv",df.to_csv(index=False))
    with ZipFile(z) as a:
        x, y, cats, dates=conf.table("capital275",a)
    assert x.shape==(12,12) and not {"casual","registered","cnt","instant"}.intersection(x)
    assert not y.any() and dates.nunique()==1


def test_source_reordering_requires_new_manifest(monkeypatch):
    conf.register()
    monkeypatch.setattr(conf,"ORDER",conf.ORDER[::-1])
    with pytest.raises(ValueError,match="registration"):
        conf.register()
