"""Descriptive checks on locked fits. No examples, test labels or scoring code."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
from statistics import fmean

import numpy as np

from . import interactions as ix, trajectory as tr
from .inventory import OUT

# Same arm names and comparisons as TRAJECTORY.md.
PAIRS = (("length", "standard"), ("noisy_length", "noisy_standard"),
         ("curvature", "standard"), ("adaptive", "standard"), ("shrink", "standard"),
         ("adaptive", "shrink"), ("prior", "standard"))


def groups(rows, key):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    return result


def average(rows, field):
    """Equal fold, task, family averages. Unavailable for a partially measured cell."""
    if any(row[field] is None for row in rows):
        return None
    return fmean(fmean(fmean(r[field] for r in task)
                       for task in groups(family, "task").values())
                 for family in groups(rows, "family").values())


def table(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    print(name, tr.publish(OUT/name, stream.getvalue().encode()))


def common_prefix(candidate, reference):
    """Compare exact tree predicates, then leaf amplitudes before the first changed predicate."""
    for k in ("fill","cuts","ends"):
        if not np.array_equal(candidate[k],reference[k]):
            raise ValueError(f"Differing {k} invalidates split comparison")
    different = ((candidate["features"] != reference["features"]) |
                 (candidate["borders"] != reference["borders"])).any(axis=1)
    count = int(np.argmax(different)) if different.any() else len(different)
    changed = (np.abs(candidate["values"][:count] - reference["values"][:count]) > 1e-12)
    return dict(initial_delta=float(candidate["start"]-reference["start"]), prefix=count,
                first_amplitude=int(np.flatnonzero(changed.any(axis=1))[0]+1)
                if changed.any() else None,
                equal_structures=int((~different).sum()), total=len(different))


def load_arrays(r):
    path = tr.HOME/"fit"/(r["key"]+".npz")
    if tr.data.sha(path)!=r["model_sha256"]:
        raise ValueError("Archived trajectory model differs from fit receipt")
    with np.load(path,allow_pickle=False) as model:
        return dict(model)


def prefixes(records):
    rows = []
    for task, series in groups(records,"task").items():
        for fold, batch in groups(series,"fold").items():
            fits = {r["arm"]:r for r in batch}
            models = {k:load_arrays(r) for k,r in fits.items() if r["status"]=="ok"}
            for a,b in PAIRS:
                row = dict(task=task,fold=fold,family=fits[a]["family"],candidate=a,reference=b,
                           sha_a=fits[a]["model_sha256"],sha_b=fits[b]["model_sha256"])
                if a not in models or b not in models:
                    row.update(initial_delta=None,prefix=None,first_amplitude=None,
                               equal_structures=None,total=None)
                else:
                    row.update(common_prefix(models[a],models[b]))
                    if a != "prior" and (row["prefix"]<1 or row["first_amplitude"]==1):
                        raise ValueError("Different first tree at zero penalty")
                    if a.endswith("length") and row["prefix"]<2:
                        raise ValueError("Length regularization changed tree two before its update")
                rows.append(row)
    return rows


def trajectory(local=False):
    tr.verify()
    records = json.loads(tr.LOCK.read_bytes())["records"]
    summary = []
    for name, items in groups(records,"arm").items():
        rows = [dict(r,**r["diagnostic"]) for r in items]
        row = dict(arm=name, families=len(groups(rows,"family")), folds=len(rows),
                   failures=sum(r["status"]!="ok" for r in rows))
        for field in ("splits","excess","curvature","magnitude","slope","intercept","cpu","wall"):
            row[field] = average(rows,field)
        summary.append(row)
    table("trajectory_training.csv",summary)
    if local:
        table("trajectory_prefix.csv",prefixes(records))


def structural(r):
    s, d = r["structure"],r["decision"]
    row = {k:r[k] for k in ("task","family","fold","method","cpu","wall")}
    row.update(selection_cpu=d.get("selection_cpu") if r["method"].endswith("-FE") else None,
               rounds=s.get("rounds"),tried=s.get("tried"),splits=s.get("splits"),per_tree=None,
               paired=None, two=None, three=None, four=None, arithmetic_roots=None)
    if "splits" in s:
        row["per_tree"] = s["splits"]/s["rounds"]
    if "paired" in s:
        row["paired"] = s["paired"]
        if not 0<=s["paired"]<=s["splits"] or (r["method"]=="axis252" and s["paired"]):
            raise ValueError("Invalid pair count")
    if "arities" in s:
        axis, two, three, four = s["arities"]
        if (min(axis,two,three,four)<0 or sum(s["arities"])!=s["splits"] or
                r["method"]=="axis-local" and axis!=s["splits"] or
                r["method"]=="local-2" and three+four or
                not 0<=s["arithmetic_roots"]<=min(s["rounds"],s["splits"]-axis)):
            raise ValueError("Invalid expression arity")
        row.update(two=two,three=three,four=four,arithmetic_roots=s["arithmetic_roots"])
    return row


def geometry(cases):
    summary = []
    for law,rows in groups(cases,"law").items():
        n = sum(r["n"] for r in rows)
        row = dict(law=law,seeds=len(rows),n=n)
        for method in ("formula","axis","linear_grid","oblique"):
            row[method] = fmean(r[method] for r in rows) if method in rows[0] else None
        for key in ("mismatch","shift_mismatch"):
            row[key] = sum(r[key] for r in rows) if law=="ros" else None
        row["segment_checks"] = (sum(r["segment"]==[True,True,False] for r in rows)
                                 if law!="ros" else None)
        summary.append(row)
    return summary


def interactions():
    ix.verify()
    records = json.loads(ix.LOCK.read_bytes())["records"]
    by_fold = defaultdict(list)
    for r in records:
        if r["method"].endswith("-FE") and r["status"]=="ok":
            by_fold[r["task"],r["fold"]].append(tr.digest(r["decision"]["selection"]))
    if any(len(set(ids))!=1 for ids in by_fold.values()):
        raise ValueError("Inconsistent global dictionary")
    summary = []
    for name,items in groups(records,"method").items():
        rows = [structural(r) for r in items]
        item = dict(method=name,families=len(groups(rows,"family")),folds=len(rows),
                    failures=sum(r["status"]!="ok" for r in items))
        for field in rows[0]:
            if field not in ("task","fold","family","method"):
                item[field] = average(rows,field)
        summary.append(item)
    table("interactions_structures.csv",summary)
    cases = [json.loads(line) for line in ix.SYNTH.read_bytes().splitlines()]
    table("interactions_synthetic.csv",geometry(cases))


def field_rows(records):
    baseline = {"energy255":"fresh255","frozen255":"fresh255","off255":"fresh255",
                "fee255":"off255","shrink238":"axis238","frozen238":"axis238",
                "triple238":"axis238"}
    index = {(r["task"],r["fold"],r["method"]):r["detail"] for r in records}
    for r in records:
        name = r["method"]
        row = {k:r[k] for k in ("task","family","fold","method","cpu","wall")}
        detail = r["detail"]
        for key in ("levels","splits","fields","repeats","multiplier","charge","scale"):
            row[key] = detail.get(key)
        row.update(occupied=None,accepted=None,saved=None)
        if "paths" in detail and name!="axis238":
            for key in ("occupied","accepted","saved"):
                row[key] = sum(p[key] for p in detail["paths"])
        ref = baseline.get(name)
        row["reference"] = ref
        row["changed"] = None
        if ref and "structure" in detail:
            previous = index[r["task"],r["fold"],ref]
            if "structure" in previous:
                row["changed"] = int(previous["structure"]!=detail["structure"])
        yield row


def field_refit():
    from . import field_refit as study
    study.verify()
    records = json.loads(study.LOCK.read_bytes())["records"]
    summary = []
    for name,rows in groups(field_rows(records),"method").items():
        item = dict(method=name,families=len(groups(rows,"family")),folds=len(rows),
                    failures=sum(r["status"]!="ok" for r in records if r["method"]==name),
                    reference=rows[0]["reference"],
                    changed_folds=sum(r["changed"] for r in rows)
                    if all(r["changed"] is not None for r in rows) else None)
        for field in rows[0]:
            if field not in ("task","fold","family","method","changed","reference"):
                item[field] = average(rows,field)
        summary.append(item)
    table("field_refit_structures.csv",summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("trajectory","interactions","field_refit"))
    parser.add_argument("--models",action="store_true",help="also read local trajectory .npz")
    args = parser.parse_args()
    if args.study=="trajectory":
        trajectory(args.models)
    elif args.study=="field_refit":
        field_refit()
    else:
        interactions()
