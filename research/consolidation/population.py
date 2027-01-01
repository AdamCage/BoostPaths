"""Descriptive covariates of the pre-registered fitting samples. No query labels."""
import argparse
import numpy as np
from .engine import OUT,read_json,atomic
from .data import read
from .score import csv_blob


def describe(panel):
    rows=[]
    for info in read_json(OUT/(panel+".json")):
        t=read(info,"train")
        support=[len(np.unique(t["x"][:,j][~np.isnan(t["x"][:,j])])) for j in info["cats"]]
        counts=np.unique(t["u"],return_counts=True)[1]
        rows.append(dict(panel=panel,task=info["task"],family=info["family"],fold=info["fold"],
             temporal=info["temporal"],fields=info["p"],categorical=len(support),
             train=info["n"][0],validation=info["n"][1],query=info["n"][2],
             train_positive=int(t["y"].sum()),train_prevalence=float(t["y"].mean()),
             train_groups=info["groups"][0],train_units=info["units"][0],max_rows_per_unit=int(max(counts)),
             largest_vocabulary=max(support,default=0),total_codes=sum(support),
             missing_fields=int(np.isnan(t["x"]).any(axis=0).sum()),missing_cells=int(np.isnan(t["x"]).sum())))
    atomic(OUT/(panel+".population.csv"),csv_blob(rows))
    print(panel,len(rows),"folds","positive rate range",min(r["train_prevalence"] for r in rows),
          max(r["train_prevalence"] for r in rows),"max vocabulary",max(r["largest_vocabulary"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panels",nargs="+",choices=["D","S","H"])
    for panel in p.parse_args().panels:
        describe(panel)
