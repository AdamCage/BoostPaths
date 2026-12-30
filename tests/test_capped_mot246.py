from io import BytesIO
import json
import os

import numpy as np
import pandas as pd
import pytest

from research.capped246 import mot, data


def test_free_text_cannot_change_numerical_fields():
    header = mot.COLUMNS[:7]+["postcode_area","make","model","colour"]+mot.COLUMNS[-3:]
    a = (",".join(header)+'\n').encode()
    b = b'15,19,2019-04-04,4,NT,P,92232,ABC,DE,F","F,blue,PE,321,2004-01-08\n'
    c = b'42,19,2019-04-05,4,RT,P,92232,ABC,DE,X,blue,PE,321,2004-01-08\n'
    d = b'58,130,2019-01-04,4,NT,F,81003,XYZ,"A,""LONG,RED,DI,2000,1998-02-20\n'
    assert list(mot.columns(BytesIO(a+b+c+d)))==[
        b'15,19,2019-04-04,4,NT,P,92232,PE,321,2004-01-08\n'
        b'58,130,2019-01-04,4,NT,F,81003,DI,2000,1998-02-20\n']
    with pytest.raises(ValueError):
        list(mot.columns(BytesIO(b)))


def test_sampling_is_by_vehicle_not_result_or_chunk():
    z = pd.DataFrame({"vehicle_id":np.arange(10000).astype(str),"test_type":"NT",
                      "test_class_id":"4","test_result":"P"})
    subset = mot.subsample(z)
    assert 400<len(subset)<700
    z.test_result = "F"
    assert np.array_equal(subset.index,pd.concat([mot.subsample(z[:3456]),
                                                 mot.subsample(z[3456:])]).index)
    z.test_class_id = "7"
    assert mot.subsample(z).empty


def test_first_inspection_and_earliest_duplicate_block():
    def row(id, test, when, origin, mileage, label, fuel="DI"):
        return [test,id,when,"4","NT",label,mileage,fuel,1490,origin]
    x,y,a,b,c = mot.cleaned(pd.DataFrame([
        row(1,1,"2019-01-01","2018-01-01",8000,"P"),
        row(1,2,"2019-11-05","2018-01-01",9000,"F"),
        row(2,3,"2019-09-01","2015-03-16",15000,"PRS"),
        row(3,4,"2019-11-01","2017-06-11",7000,"F","PE"),
        row(4,5,"2019-11-05","2018-11-05",24000,"F"),
        row(5,6,"2019-01-01","2018-01-01",24000,"P"),
        row(6,7,"2019-01-01","2008-11-05",7000,"ABR"),
        row(6,8,"2019-01-02","2008-11-05",7100,"P"),
    ],columns=mot.COLUMNS))
    # Months of first use are part of the feature vector.
    assert list(y[a])==[0,0] and list(y[b])==[1] and list(y[c])==[1,1]
    assert x[c[0],3]==0 and x[a[0]].tolist()==[365.,8000.,1490.,1.,1.,1.]
    x,y,a,b,c = mot.cleaned(pd.DataFrame([
        row(1,1,"2019-01-01","2015-01-10",100,"P"),
        row(2,2,"2019-09-03","2015-09-12",100,"P"),
        row(3,3,"2019-11-05","2015-11-14",200,"F"),
        row(4,4,"2019-10-01","2015-10-10",300,"P"),
        row(5,5,"2019-11-05","2015-11-14",300,"F"),
        row(6,6,"2019-11-05","2015-11-14",300,"P"),
        row(7,7,"2019-12-31","2016-01-09",100,"F")],columns=mot.COLUMNS))
    assert len(c)==3
    assert (x[c[-1]]==x[c[-2]]).all()
    assert data.disjoint(x,(a,b,c))


def test_profile_collisions_including_float32():
    x = np.arange(24.).reshape(6,4)
    part = tuple(np.array([2*i,2*i+1]) for i in range(3))
    assert data.disjoint(x,part)
    x[2] = x[4]+1.e-10
    assert not data.disjoint(x,part)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_246_AUDIT")!="1",reason="Requires the original DfT archive")
def test_full_mot_population():
    x,y,*idx = mot.load("mot")
    assert x.shape==(1572134,6)
    assert [(len(i),int(y[i].sum())) for i in idx]==[(1103294,361054),(281744,89869),(187096,60691)]
    assert data.prepare("mot",(x,y,*idx))==json.loads(data.l.PLAN.read_bytes())["meta"]["mot"]
