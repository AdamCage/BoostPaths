"""195. Repeat the 151 scale test with selected routes and explicit CatBoost leaf settings."""
import json
from pathlib import Path
import time
from unittest.mock import patch

from research.lock193 import run as lock
from research.million151 import run as old
import numpy as np
import pandas as pd

OUT = Path("results/195")
CAP = old.LIMIT
SEED = old.SEED
TASK = "mobility"
source = lock.source


def signature():
    cfg = lock.verify()
    design = old.panel.details()
    if design!=json.loads((old.OUT/"protocol.json").read_bytes())["data"]:
        raise ValueError("Changed million-row input")
    files = ("research/million195/plan.md","research/million195/run.py","results/193/protocol.json",
             "research/million151/panel.py","research/million151/run.py","results/151/protocol.json")
    return dict(order=list(lock.MODELS),profile=cfg["profile"],cap=CAP,seed=SEED,data=design,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return list(lock.MODELS)


def fit(name):
    lock.warm(name)
    x,y,test,yt,tr,val = old.panel.load()
    g = np.arange(x.shape[1])
    data = x,y,test,yt,tr,val,g
    meta = lock.suite.metadata(TASK,data)
    rss0 = old.old.large.peak_mib()
    start = time.process_time()
    if name in lock.old.LIBS:
        with patch.object(lock.old,"CAP",CAP):
            m,details = lock.old.library(name,SEED,data,.0005)
    else:
        m = lock.method(name,SEED,CAP).fit(x,y,validation_indices=val,groups=g)
        details = dict(**lock.base.info(m),path_losses=m.validation_loss_.tolist(),
                       gates=m.pruning_stats_.tolist(),cutoff=m.threshold_,
                       drift=m.mean_drift_,shift=m.rms_shift_)
    cpu = time.process_time()-start
    rss1 = old.old.large.peak_mib()
    details.update(retained=len(x),slack=.0005,training_hash=source.digest(tr,val))
    if name not in lock.old.LIBS:
        details["structure"] = lock.base.structure(m)
    row = lock.base.record(data,meta,(SEED,),(TASK,SEED,name),m,details,cpu)
    row["rss"] = dict(pre=rss0,fit=rss1,end=old.old.large.peak_mib())
    return row


def tables(rows):
    reports = []
    design = json.loads((OUT/"protocol.json").read_bytes())["data"]
    for name,r in zip(jobs(),rows,strict=True):
        check = {k:rows[0][k] for k in ("data_hash","split_hash","groups_hash","design_hash","groups",
                                         "features","eligible","n","training_hash")}
        check.update(n_train=design["inner"]+design["valid"],n_test=design["test"],
                     n_inner=design["inner"],n_valid=design["valid"])
        lock.check((TASK,SEED,name),r,check)
        if max(r["evaluated"])>CAP or r["n_train"]<=1_000_000:
            raise ValueError("Invalid scale probe")
        attr = r["attribution"]
        reports.append(dict(model=name,logloss=r["logloss"],auc=r["auc"],brier=r["brier"],cpu=r["cpu"],
                            fit_mib=r["rss"]["fit"],predict=r["predict"],explain=r["explain"]["seconds"],
                            selected=sum(r["rounds"]),at_cap=r["rounds"].count(CAP),
                            fraction90=attr["size_sum"]/(r["n"]*r["groups"]),error=attr["error"]))
    return dict(means=pd.DataFrame(reports))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
