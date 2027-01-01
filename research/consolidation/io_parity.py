"""Verify the deployed preprocessing using only the two authorized fitting roles."""
import argparse
import numpy as np
from boostpaths.consolidated._split import prepare
from .adapters import Encoder, split_valid
from .data import PLAN, read
from .engine import OUT, read_json, atomic


def explicit(meta, t, v):
    args = dict(cat_features=meta["cats"], groups=t["g"], eval_set=(v["x"],v["y"]), eval_groups=v["g"])
    if meta["temporal"]:
        args.update(time=t["time"], eval_time=v["time"])
    return args


def run(panel):
    from .score import csv_blob
    output=[]
    for meta in read_json(OUT/(panel+".json")):
        t, v = read(meta,"train"), read(meta,"valid")
        a=Encoder().fit(t["x"],meta["cats"])
        seed=PLAN["seed"]+meta["fold"]
        b, classes, train, val = prepare(t["x"], t["y"], seed, **explicit(meta, t, v))
        stop,cal=split_valid(v,seed)
        assert np.array_equal(classes,[0,1])
        np.testing.assert_array_equal(stop,val["stop"])
        np.testing.assert_array_equal(cal,val["cal"])
        for src, got in [(t,train),(v,val)]:
            np.testing.assert_array_equal(src["y"],got["y"])
            np.testing.assert_array_equal(a.transform(src["x"]),got["x"])
            np.testing.assert_array_equal(np.unique(src["g"], return_inverse=True)[1],
                                          np.unique(got["g"], return_inverse=True)[1])
        np.testing.assert_array_equal(a.fill,b.fill)
        output.append(dict(panel=panel, task=meta["task"], fold=meta["fold"], train=len(t["y"]),
                    stop=int(stop.sum()),cal=int(cal.sum()), fields=b.width,categories=len(b.cats),
                    exact=True))
    atomic(OUT/(panel+".encoding.csv"),csv_blob(output))
    print(panel,"exact",len(output))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=["D","S","H"])
    run(p.parse_args().panel)
