"""Prospective sensitivity of an equal-task log-loss comparison.

Planning scenario only. Uses historical standard deviations from 118 without
reusing a realized effect as the target. Assumes iid Gaussian task contrasts.
"""
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import nct, t


def probability(n, effect, sd):
    critical = t.ppf(1 - .05/6, n-1)
    return float(nct.cdf(-critical, n-1, -effect*sqrt(n)/sd))


def required(effect, sd):
    low, high = 1, 2
    target = 1 - .2/3
    while probability(high, effect, sd) < target:
        low, high = high, high*2
    while high-low>1:
        m = (high+low)//2
        if probability(m,effect,sd)>=target:
            high = m
        else:
            low = m
    return high


def main():
    path = Path(__file__).resolve().parents[2]/"results/118/tasks.csv"
    with path.open(encoding="utf-8-sig",newline="") as file:
        by_key = {(r["task"],r["model"]):float(r["logloss"]) for r in csv.DictReader(file)}
    tasks = sorted({t for t,m in by_key})
    for name in ("catboost","lightgbm","xgboost"):
        reference = [by_key[t,name] for t in tasks]
        sd = stdev(by_key[t,"joint"]-by_key[t,name] for t in tasks)
        sizes = [required(target*mean(reference), sd) for target in (.005,.01,.02)]
        print(name, f"sd={sd:.6f}", *sizes)


if __name__=="__main__":
    main()
