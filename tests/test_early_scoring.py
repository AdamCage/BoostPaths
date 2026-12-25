"""Independently recover the 045 targets and all ten simultaneous comparisons."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pytest


ROOT = Path("results/045")
SEAL = "e1b8380b328c5cfbd482ac4db983d9b3c09780206bf161aba5500ff372af0013"


def rows(name):
    file = ROOT / name
    with (gzip.open if name.endswith(".gz") else open)(file,"rt",encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def key(r):
    return r["world"], int(r["rep"]), r["horizon"]


def test_seal_and_reconstructed_targets():
    assert sha256((ROOT/"forecasts.csv").read_bytes()).hexdigest()==SEAL
    metrics = {(r["world"],int(r["rep"]),r["period"],r["profile"]):r
               for r in rows("metrics.csv.gz")}
    forecasts = {key(r):r for r in rows("forecasts.csv")}
    targets = {key(r):r for r in rows("targets.csv")}
    assert len(forecasts)==len(targets)==672 and set(forecasts)==set(targets)
    models = {(r["world"],int(r["rep"]),r["profile"]):r["fingerprint"]
              for r in rows("../043/models.csv")}
    for k,y in targets.items():
        w,i,h = k
        for p in ("free","conservative"):
            assert forecasts[k][p]==y[p]==models[w,i,p]
        for x in ("test_x","target_x"):
            assert forecasts[k][x]==y[x]
        for src,field in (("expected","risk"),("observed","loss")):
            def change(p):
                return float(metrics[w,i,h,p][field])-float(metrics[w,i,"test",p][field])
            assert change("free")-change("conservative")==pytest.approx(float(y[src]),abs=1e-14)
        if h in ("far","h0"):
            twin = (w,i,"joint" if h=="far" else "concept")
            assert {**forecasts[k],"horizon":twin[2]}==forecasts[twin]
            assert targets[k]["expected"]!=targets[twin]["expected"]


def test_order_and_control_errors_rebuilt_without_estimator():
    forecasts = {key(r):r for r in rows("forecasts.csv")}
    targets = {key(r):r for r in rows("targets.csv")}
    for r in rows("errors.csv"):
        method = r["method"]
        names = ["shuffle"+str(j) for j in range(8)] if method=="shuffle" else [method]
        keys = [k for k in targets if k[2]==r["horizon"] and r["world"] in (k[0],"all")]
        assert len(keys)==int(r["n"])
        y = np.array([float(targets[k][r["source"]]) for k in keys for _ in names])
        pred = np.array([float(forecasts[k][n]) for k in keys for n in names])
        assert float(r["rmse"])==pytest.approx(np.linalg.norm(pred-y)/np.sqrt(y.size))
        assert float(r["mae"])==pytest.approx(np.mean(np.abs(pred-y)))
        assert float(r["bias"])==pytest.approx((pred-y).mean())
        assert float(r["sign"])==pytest.approx(((pred>0)&(y>0) | (pred<0)&(y<0)).mean())


def test_independent_simultaneous_limits_by_resampling_counts():
    world = ("consumer","business","proxy")
    keys = [(w,i,"far") for w in world for i in range(32)]
    forecasts = {key(r):r for r in rows("forecasts.csv")}
    targets = {key(r):r for r in rows("targets.csv")}
    y = np.array([float(targets[k]["expected"]) for k in keys])
    idx = np.random.default_rng(45001).integers(32,size=(20000,3,32))
    counts = np.zeros((20000,96))
    for j in range(3):
        np.add.at(counts,(np.arange(20000)[:,None],idx[:,j,:]+32*j),1)
    assert np.all(counts.sum(1)==96)
    def mse(label):
        columns = ["shuffle"+str(i) for i in range(8)] if label=="shuffle" else [label]
        err = np.array([[float(forecasts[k][col]) for k in keys] for col in columns])-y
        return counts@np.square(err).mean(0)/96
    method = mse("order")
    verdict = json.loads((ROOT/"summary.json").read_bytes())
    passed, excluded = [], []
    for row in verdict["decisions"]:
        baseline = mse(row["control"])
        if row["criterion"]=="relative":
            values = method-(.95**2)*baseline
        else:
            values = np.sqrt(method)-np.sqrt(baseline)+.0001
        lo,hi = np.percentile(values,[.5,99.5])
        assert lo==pytest.approx(row["lower"],abs=1e-14)
        assert hi==pytest.approx(row["upper"],abs=1e-14)
        passed.append(hi<0)
        excluded.append(lo>=0)
    assert len(passed)==10 and sum(passed)==verdict["count_passed"]
    assert bool(all(passed))==verdict["transfer"]
    assert bool(any(excluded))==verdict["excluded"]
