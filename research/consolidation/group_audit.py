"""Follow-up to the strict H group assertion. No model fits, query records or scoring."""
import numpy as np
from boostpaths.consolidated._split import prepare
from boostpaths.crest_paths.model import clusters

from .io_parity import explicit, Encoder, PLAN, split_valid
from .engine import OUT, read_json, atomic
from .data import read
from .score import csv_blob


def effective(g):
    counts=np.unique(g,return_counts=True)[1]
    return len(g)**2/float(counts@counts)


def compare(meta):
    t,v=read(meta,"train"),read(meta,"valid")
    seed=PLAN["seed"]+meta["fold"]
    a=Encoder().fit(t["x"],meta["cats"])
    b,labels,train,val=prepare(t["x"],t["y"],seed,**explicit(meta,t,v))
    np.testing.assert_array_equal(labels,[0,1])
    np.testing.assert_array_equal(a.fill,b.fill)
    stop,cal=split_valid(v,seed)
    np.testing.assert_array_equal(stop,val["stop"])
    np.testing.assert_array_equal(cal,val["cal"])
    assert not np.intersect1d(val["g"][stop],val["g"][cal]).size
    if meta["temporal"]:
        assert max(t["time"]) < min(v["time"][stop]) <= max(v["time"][stop]) < min(v["time"][cal])
    result=dict(task=meta["task"],fold=meta["fold"],matrix=True,labels=True,
                masks=True,temporal=meta["temporal"])
    for name,src,dst in (("train",t,train),("validation",v,val)):
        np.testing.assert_array_equal(src["y"],dst["y"])
        np.testing.assert_array_equal(a.transform(src["x"]),dst["x"])
        g,h=src["g"],dst["g"]
        # Equivalence closure of original group and raw profile must explain every join.
        x=src["x"].copy()
        x[np.isnan(x)]=np.nan
        x[x==0]=0
        order=np.unique(x.view(np.uint64),axis=0,return_inverse=True)[1].ravel()
        np.testing.assert_array_equal(clusters(order[:,None],g),clusters(order[:,None],h))
        np.testing.assert_array_equal(clusters(dst["x"],g),clusters(dst["x"],h))
        assert len(np.unique(np.column_stack((g,h)),axis=0))==len(np.unique(g))
        exact=np.array_equal(np.unique(g,return_inverse=True)[1],np.unique(h,return_inverse=True)[1])
        if not exact and not meta["temporal"]:
            raise ValueError("Unexpected change in exchangeable groups")
        result.update({name+"_groups":len(np.unique(g)),name+"_connected":len(np.unique(h)),
                       name+"_same":exact})
    if meta["temporal"]:
        result.update(adapter_cal_mass=effective(v["g"][cal]),deployed_cal_mass=effective(val["g"][cal]))
    else:
        result.update(adapter_cal_mass=None,deployed_cal_mass=None)
    return result


if __name__=="__main__":
    rows=[compare(m) for m in read_json(OUT/"H.json")]
    atomic(OUT/"H.group_audit.csv",csv_blob(rows))
    print("verified",len(rows),"role pairs",[(r["task"],r["adapter_cal_mass"],r["deployed_cal_mass"])
        for r in rows if not r["train_same"] or not r["validation_same"]])
