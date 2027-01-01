"""Independent D-engine checks. No target arrays, scores or prediction values are read."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

from .. import engine as eng
from .. import adapters as ad
from ..data import LOCAL, sha
from ..inventory import OUT

import numpy as np


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def profiles(x):
    b = np.array(x,dtype="<f4",order="C")
    b[b==0.] = 0.
    b[np.isnan(b)] = np.nan
    return np.unique(b.view(f"V{b.strides[0]}").ravel(),return_inverse=True)[1].ravel()


def disjoint(blocks):
    seen = set()
    for b in blocks:
        if not len(b) or seen.intersection(b):
            return False
        seen.update(b)
    return True


def features(m,role):
    """Read only the named features and group metadata, never a label matrix."""
    if role=="query":
        require((OUT/"D.predictions.json").is_file(),"Unclosed D predictions")
    require(m["panel"]=="D" and role in ("train","valid","query"),"Wrong panel or role")
    path = LOCAL/"D"/role/f'{m["task"]}-{m["fold"]}.npz'
    require(sha(path)==m["files"][role],"Feature file changed")
    with np.load(path,allow_pickle=False) as f:
        require(role!="query" or "y" not in f.files,"Labels in query archive")
        return {key:f[key] for key in ("x","g","u","index","time") if key in f.files}


def audit_roles(metadata,query=False):
    totals = Counter()
    unexpected = Counter()
    for m in metadata:
        tr,va = features(m,"train"),features(m,"valid")
        a,b = ad.split_valid(va,266011+m["fold"])
        stops = {k:v[a] for k,v in va.items()}
        cals = {k:v[b] for k,v in va.items()}
        parts = [tr,stops,cals]
        if query:
            parts.append(features(m,"query"))
        for k in ("g","u","index"):
            require(disjoint([v[k] for v in parts]),"Overlapping "+k)
        if m["temporal"]:
            require(all(max(q["time"])<min(w["time"]) for q,w in zip(parts,parts[1:])),
                    "Time order")
            totals["temporal"] += 1
        raw = np.vstack([v["x"] for v in parts])
        ends = np.cumsum([len(v["x"]) for v in parts])[:-1]
        require(disjoint(np.split(profiles(raw),ends)),"Raw profile overlap")
        encoder = ad.Encoder().fit(tr["x"],m["cats"])
        ids = np.split(profiles(encoder.transform(raw)),ends)
        cross = len(set(ids[1]).intersection(ids[2]))
        totals["inner_folds"] += int(bool(cross))
        totals["inner_encoded_profiles"] += cross
        totals["training_validation_folds"] += int(bool(set(ids[0]).intersection(
                                                       np.concatenate(ids[1:3]))))
        if query:
            totals["query_encoded_folds"] += int(bool(set(ids[3]).intersection(
                                                      np.concatenate(ids[:3]))))
        for j in range(m["p"]):
            train = tr["x"][:,j]
            if j in m["cats"] or np.isnan(train).any() or np.median(train)==0:
                continue
            hits = int(np.isnan(va["x"][:,j]).sum())
            if hits:
                unexpected[m["task"]+"/"+m["fields"][j]] += hits
        totals["folds"] += 1
    print("roles",dict(totals),"zero instead of nonzero train median on valid",dict(unexpected))


def expected(lock,sizes):
    """Reconstruct profile choices independently from validation and cumulative CPU."""
    job = lock["job"]
    attempts = lock["attempts"]
    n,p = sizes[job["task"],job["fold"]]
    require(job["B"]==int(np.ceil(12+.0015*n+.000115*n*p+.07*p)),
            "Budget differs from protocol")
    require([a["profile"] for a in attempts]==job["profiles"],"Changed profile order")
    require([a["k"] for a in attempts]==list(range(len(attempts))),"Invalid attempt indexes")
    require(all(a["status"] in ("failed","ok","not_started_over_budget") for a in attempts),
            "Unknown attempt status")
    require(all(b["cumulative"]>=a["cumulative"] and b["wall"]>=a["wall"]
                for a,b in zip(attempts,attempts[1:])),"Non-monotone costs")
    for mode in job["modes"]:
        valid = [a for a in attempts if a["status"]=="ok"]
        if mode in ("short","budget","long"):
            cutoff = {"short":.25,"budget":1.,"long":4.}[mode]*job["B"]
            choices = [(a["validation"],a["k"]) for a in valid if a["cumulative"]<=cutoff]
            chosen = [min(choices)[1]] if choices else []
            last = next((a for a in attempts if a["cumulative"]>cutoff),attempts[-1])
            status = "ok" if choices else ("over_budget" if valid else "failed")
        elif mode=="six":
            last = attempts[-1]
            chosen = list(range(6)) if len(valid)==6 else []
            status = "ok" if chosen else "failed"
        else:
            last = attempts[0]
            status = last["status"]
            chosen = [0] if status=="ok" else []
        r = lock["decisions"][mode]
        require(r["status"]==status and r["chosen"]==chosen,"Wrong budget decision")
        require(r["cpu"]==last["cumulative"] and r["wall"]==last["wall"],"Wrong charge")
        require(r["models"]==sum(attempts[j]["models"] for j in chosen),"Wrong model count")


def audit_locks(jobs,metadata,complete=False):
    sizes = {(m["task"],m["fold"]):(m["n"][0],m["p"]) for m in metadata}
    states = Counter()
    profiles = Counter()
    discrepancies = Counter()
    cutoffs = Counter()
    if complete:
        locks = [json.loads(line) for line in (OUT/"D.locks.jsonl").read_bytes().splitlines()]
        receipts = eng.read_json(OUT/"D.predictions.json")
        require(len(jobs)==len(locks)==len(receipts),"Incomplete sealed panel")
    done = 0
    for i,job in enumerate(jobs):
        if complete:
            lock,receipt = locks[i],receipts[i]
        else:
            base = eng.folder(job)
            if not (base/"receipt.json").is_file():
                continue
            lock = eng.read_json(base/"lock.json")
            receipt = eng.read_json(base/"receipt.json")
        done += 1
        require(lock["job"]==job and receipt["key"]==job["key"],"Mismatched identities")
        require(receipt["lock"]==hashlib.sha256(eng.canonical(lock)+b"\n").hexdigest(),
                "Changed validation lock")
        require(set(lock["decisions"])==set(receipt["outputs"])==set(job["modes"]),
                "Missing prediction mode")
        expected(lock,sizes)
        for a in lock["attempts"]:
            profiles[a["status"]] += 1
        for mode,d in lock["decisions"].items():
            out = receipt["outputs"][mode]
            if d["status"]!=out["status"]:
                discrepancies[d["status"]+"/"+out["status"]] += 1
            states[mode+"/"+out["status"]] += 1
            if mode=="budget":
                cutoffs["paid_above_B"] += int(d["cpu"]>job["B"])
                cutoffs["within_5_percent"] += int(any(
                    abs(a["cumulative"]/job["B"]-1.)<=.05 for a in lock["attempts"]))
    print("receipts",done,"attempts",dict(profiles),"status",dict(sorted(states.items())))
    print("status discrepancies",dict(discrepancies),"budget",dict(cutoffs))


def audit_guard(metadata):
    from .. import catboost_guard as guard
    guard.verify()
    native = {r["key"]:r for r in eng.read_json(OUT/"D.predictions.json")}
    sealed = eng.read_json(guard.LOCK)["records"]
    expected_cases = {(r["task"],r["fold"]) for r in metadata if r["cats"] and
                      (r["temporal"] or min(r["groups"][0],r["units"][0])<r["n"][0])}
    sizes = {(m["task"],m["fold"]):(m["n"][0],m["p"]) for m in metadata}
    cases = {(r["job"]["task"],r["job"]["fold"]) for r in sealed}
    require(len(sealed)==len(expected_cases) and expected_cases==cases,"Wrong CatBoost subset")
    counts = Counter()
    for r in sealed:
        expected(dict(r,job=dict(r["job"],modes=["budget"])),sizes)
        for attempt in r["attempts"]:
            counts.update(attempt.get("splits",{}))
    require(set(counts)<={"OneHotFeature","FloatFeature"},"Unexpected split type")
    copies = 0
    for line in guard.LEDGER.read_bytes().splitlines():
        row = json.loads(line)
        if row["method"]=="catboost":
            ref = native[row["reference"]]
            require(row["sha256"]==ref["outputs"]["budget"]["sha256"] and
                    row["lock"]==ref["lock"],"Different CatBoost reference")
            copies += 1
    require(copies==len(cases),"Incomplete CatBoost reference")
    print("verified native CatBoost copies",copies,"guard splits",dict(counts))


def synthetic():
    from boostpaths.strand_paths.trees import EntityMap
    x = np.arange(120)[:,None]%24
    g = np.arange(120)//3
    y = (np.arange(120)%7>2).astype(float)
    z = y.copy()
    z[g==4] = 1.-z[g==4]
    first = EntityMap().fit_transform(x,y,[0],g,266011)
    second = EntityMap().fit_transform(x,z,[0],g,266011)
    np.testing.assert_array_equal(first[g==4],second[g==4])
    require(np.max(np.abs(first-second))>0,"Vacuous category test")
    meta,train,valid,q = eng.fixture()
    for lib in ad.RIVALS:
        predictor = ad.fit_one(lib,meta,train,valid,12,5,266011)
        f = predictor.predict(q)
        individual = np.array([predictor.predict(v[None,:])[0] for v in q])
        np.testing.assert_allclose(f,individual,atol=2e-6 if lib=="xgboost" else 1e-9,rtol=0.)
        print(lib,"prediction difference",float(np.max(np.abs(f-individual))))
        if lib=="catboost":
            p = predictor.model.get_all_params()
            print("native CatBoost",p.get("has_time"),p.get("permutation_count"))
    require(ad.Encoder().fit([[1.],[2.],[3.]]).transform([[np.nan]])[0,0]==0.,
            "Novel-missing convention changed")
    # Two distinct terminal statuses for the same fallback logits may share the
    # first status in the inference memo. Preserve the observed behavior for review.
    with tempfile.TemporaryDirectory() as tmp, patch.object(eng,"read",return_value=dict(x=q)):
        lock = dict(job=dict(key="synthetic"),base=0.,decisions={
            "fixed":dict(chosen=[],status="failed"),
            "budget":dict(chosen=[],status="over_budget")})
        path = Path(tmp)
        eng.save(path/"lock.json",lock)
        eng.predict_locked(path,meta,{},lock)
        r = eng.read_json(path/"receipt.json")
        print("memo synthetic",lock["decisions"]["budget"]["status"],
              "->",r["outputs"]["budget"]["status"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles",action="store_true",help="local train/validation features")
    parser.add_argument("--query",action="store_true",help="also query features after D close")
    parser.add_argument("--live",action="store_true",help="inspect only finished local receipts")
    parser.add_argument("--complete",action="store_true",help="verify published D decision ledger")
    parser.add_argument("--guard",action="store_true",help="compare native CatBoost receipt hashes")
    args = parser.parse_args()
    metadata = eng.read_json(OUT/"D.json")
    roster = eng.read_json(OUT/"D.freeze.json")
    require(roster["roles"]==sha(OUT/"D.json"),"Metadata hash changed")
    jobs = roster["jobs"]
    require(len({j["key"] for j in jobs})==len(jobs)==3756,"Job count differs")
    require(all(j["key"]==eng.fingerprint({k:v for k,v in j.items() if k!="key"}) for j in jobs),
            "Incorrect job fingerprints")
    print("jobs",dict(Counter(j["regime"] for j in jobs)),"outputs",sum(len(j["modes"]) for j in jobs))
    synthetic()
    if args.roles or args.query:
        audit_roles(metadata,args.query)
    if args.live or args.complete:
        audit_locks(jobs,metadata,args.complete)
    if args.guard:
        audit_guard(metadata)
