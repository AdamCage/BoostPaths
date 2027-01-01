"""Paired budget check with CatBoost target statistics disabled, D only."""
from __future__ import annotations

import argparse
import ctypes
import io
import json
from pathlib import Path
import pickle
import tempfile
import time
from unittest.mock import patch

from . import engine as eng  # sets single-thread environment before imports below
from . import data
from .inventory import OUT,ROOT,HERE
from .trajectory import digest,encode,publish

import catboost
import numpy as np
from threadpoolctl import threadpool_limits

HOME = ROOT/"outputs/consolidation/c01/catboost_guard"
PLAN = OUT/"catboost_guard_plan.json"
LOCK = OUT/"catboost_guard_lock.json"
LEDGER = OUT/"catboost_guard_predictions.jsonl"
MANIFEST = OUT/"catboost_guard_manifest.json"
THRESHOLD = 65535
METHODS = ("catboost_no_ctr","catboost")


def eligible(m):
    return m["panel"]=="D" and bool(m["cats"]) and (m["temporal"]
        or min(m["groups"][0],m["units"][0])<m["n"][0])


def jobs():
    roster = eng.read_json(OUT/"D.freeze.json")
    if roster["roles"]!=data.sha(OUT/"D.json"):
        raise ValueError("D metadata changed")
    meta = {(m["task"],m["fold"]):m for m in eng.read_json(OUT/"D.json") if eligible(m)}
    cases = []
    for job in roster["jobs"]:
        k = job["task"],job["fold"]
        if job["method"]=="catboost" and job["regime"]=="main" and k in meta:
            if job["inputs"]!=eng.fingerprint(meta[k]) or len(job["profiles"])!=6:
                raise ValueError("Incorrect D identity")
            cases.append((job,meta.pop(k)))
    if meta or not cases:
        raise ValueError("Missing CatBoost reference")
    return cases


def plan():
    paths = [Path(__file__),HERE/"CATBOOST_GUARD.md",HERE/"trajectory.py",
             ROOT/"tests/test_consolidation_catboost_guard.py",OUT/"D.freeze.json",
             HERE/"adapters.py",HERE/"engine.py",HERE/"pilot.py",HERE/"design.py",
             HERE/"data.py",HERE/"decision_rule.yaml",ROOT/"env/regularization/uv.lock"]
    return dict(panel="D",jobs=[j for j,_ in jobs()],methods=METHODS,budget="B",
                one_hot_max_size=THRESHOLD,catboost=catboost.__version__,
                code={p.relative_to(ROOT).as_posix():data.sha(p) for p in paths})


def fixed():
    if PLAN.read_bytes()!=encode(plan()):
        raise ValueError("Guard plan changed")
    return data.sha(PLAN)


def free_bytes():
    if eng.os.name=="nt":
        class Status(ctypes.Structure):
            _fields_ = [("size",ctypes.c_ulong),("used",ctypes.c_ulong)]+[
                (s,ctypes.c_ulonglong) for s in ("total","free","page","fp","vm","fv","ex")]
        mem = Status()
        mem.size = ctypes.sizeof(mem)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            raise OSError("Could not check free RAM")
        return mem.free
    return eng.os.sysconf("SC_AVPHYS_PAGES")*eng.os.sysconf("SC_PAGE_SIZE")


def inspect_model(model):
    if model.get_all_params()["one_hot_max_size"]!=THRESHOLD:
        raise ValueError("CatBoost ignored categorical threshold")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"model.json"
        model.save_model(str(target),format="json")
        d = eng.read_json(target)
    counts = {}
    for tree in d["oblivious_trees"]:
        for split in tree.get("splits") or []:
            kind = split["split_type"]
            counts[kind] = counts.get(kind,0)+1
    if d["features_info"].get("ctrs") or set(counts)-{"FloatFeature","OneHotFeature"}:
        raise ValueError("Unexpected CTR or split type")
    return counts


def fit_guard(job,meta,train,valid):
    if not eligible(meta) or job["method"]!="catboost" or job["regime"]!="main":
        raise ValueError("Scope is restricted to the registered D subset")
    maximum = max(len(np.unique(train["x"][:,j])) for j in meta["cats"])
    if maximum>THRESHOLD:
        raise ValueError("Insufficient one-hot limit")
    native_fit = catboost.CatBoostClassifier.fit

    def fit(model,*args,**kwargs):
        model.set_params(one_hot_max_size=THRESHOLD)
        return native_fit(model,*args,**kwargs)

    # The patch exists only inside this dedicated, single-process diagnostic.
    with patch.object(catboost.CatBoostClassifier,"fit",fit),threadpool_limits(limits=1):
        lock,models = eng.fit_attempts(job,meta,train,valid)
    lock["max_cardinality"] = maximum
    for k,obj in models.items():
        lock["attempts"][k]["splits"] = inspect_model(obj.model)
    lock["decisions"] = dict(budget=lock["decisions"]["budget"])
    chosen = lock["decisions"]["budget"]["chosen"]
    return lock,{k:models[k] for k in chosen}


def folder(job):
    return HOME/"fits"/job["key"]


def record(job,frozen):
    path = folder(job)
    lock = eng.read_json(path/"lock.json")
    note = eng.read_json(path/"fit.json")
    if (lock["job"]!=job or lock["plan"]!=frozen or digest(lock)!=note["digest"]
            or lock["model_sha256"]!=data.sha(path/"model.bin")):
        raise ValueError("Guard cache mismatch")
    return lock


def train_one(job,meta,frozen):
    path = folder(job)
    if (path/"fit.json").exists():
        return record(job,frozen)
    while free_bytes()<=6*2**30:
        print("Waiting for 6 GiB free",flush=True)
        time.sleep(20)
    train,valid = data.read(meta,"train"),data.read(meta,"valid")
    lock,models = fit_guard(job,meta,train,valid)
    blob = pickle.dumps(models,protocol=5)
    _,cal = eng.ad.split_valid(valid,job["seed"])
    for k,m in pickle.loads(blob).items():
        f = np.asarray(m.predict(valid["x"][cal]),float)
        if eng.hashlib.sha256(f.tobytes()).hexdigest()!=lock["attempts"][k]["validation_hash"]:
            raise ValueError("Validation replay mismatch")
    lock.update(plan=frozen,model_sha256=publish(path/"model.bin",blob))
    publish(path/"lock.json",encode(lock))
    publish(path/"fit.json",encode(dict(digest=digest(lock))))
    return lock


def locked(frozen):
    return dict(plan=frozen,records=[record(j,frozen) for j,_ in jobs()])


def check_attempts(lock):
    job = lock["job"]
    series = lock["attempts"]
    if ([a["profile"] for a in series]!=job["profiles"] or
            [a["k"] for a in series]!=list(range(len(series))) or
            any(a["status"] not in ("failed","ok") for a in series)):
        raise ValueError("Invalid CatBoost profiles")
    ok = [a for a in series if a["status"]=="ok" and a["cumulative"]<=job["B"]]
    chosen = [min(ok,key=lambda a:a["validation"])["k"]] if ok else []
    if lock["decisions"]["budget"]["chosen"]!=chosen:
        raise ValueError("Budget decision inconsistent")


def entry(job,lock,path,name,receipt):
    check_attempts(lock)
    m = receipt["outputs"]["budget"]
    p = path/"budget.npy"
    if (receipt["key"]!=job["key"] or data.sha(p)!=m["sha256"]
            or receipt["lock"]!=data.sha(path/"lock.json") or lock["job"]!=job):
        raise ValueError("Guard receipt mismatch")
    target = HOME/"pred"/name/(job["key"]+".npy")
    publish(target,p.read_bytes())
    d = lock["decisions"]["budget"]
    return dict(task=job["task"],fold=job["fold"],method=name,reference=job["key"],
                lock=receipt["lock"],filename=target.relative_to(HOME).as_posix(),
                cpu=d["cpu"],wall=d["wall"],chosen=d["chosen"],**m)


def predict_all(frozen,replay=False):
    if LOCK.read_bytes()!=encode(locked(frozen)):
        raise ValueError("Unsealed CatBoost fits")
    rows = []
    missing = 0
    for job,meta in jobs():
        path = folder(job)
        lock = record(job,frozen)
        if replay or not (path/"receipt.json").exists():
            predictors = pickle.loads((path/"model.bin").read_bytes())
            if not replay:
                eng.predict_locked(path,meta,predictors,lock)
            else:
                x = data.read(meta,"query")["x"]
                models = eng.get_predictors(predictors,lock["decisions"]["budget"],"budget")
                np.testing.assert_array_equal(eng.evaluate(models,lock["base"],x),
                                              np.load(path/"budget.npy",allow_pickle=False))
        rows.append(entry(job,lock,path,METHODS[0],eng.read_json(path/"receipt.json")))
        if not eng.check_cache(job):
            missing += 1
            continue
        baseline = eng.folder(job)
        rows.append(entry(job,eng.read_json(baseline/"lock.json"),baseline,METHODS[1],
                          eng.read_json(baseline/"receipt.json")))
    if missing:
        raise FileNotFoundError(f"Missing {missing} native CatBoost receipts, repeat predict later")
    return b"".join(map(encode,rows))


def verify(replay=False):
    manifest = eng.read_json(MANIFEST)
    if any(manifest[p.name]!=data.sha(p) for p in (PLAN,LOCK,LEDGER)):
        raise ValueError("Guard manifest changed")
    design = eng.read_json(PLAN)
    sealed = eng.read_json(LOCK)
    if [r["job"] for r in sealed["records"]]!=design["jobs"] or sealed["plan"]!=data.sha(PLAN):
        raise ValueError("Invalid CatBoost fit coverage")
    required = {}
    for r in sealed["records"]:
        check_attempts(r)
        if any(set(a.get("splits",{}))-{"FloatFeature","OneHotFeature"} or
               (a["status"]=="ok" and "splits" not in a) for a in r["attempts"]):
            raise ValueError("Invalid CatBoost split ledger")
        for method in design["methods"]:
            j = r["job"]
            required[j["task"],j["fold"],method] = j["key"]
    rows = [json.loads(line) for line in LEDGER.read_bytes().splitlines()]
    got = {(r["task"],r["fold"],r["method"]):r["reference"] for r in rows}
    if got!=required or len(rows)!=len(required):
        raise ValueError("Invalid guard prediction coverage")
    if replay and LEDGER.read_bytes()!=predict_all(fixed(),True):
        raise ValueError("Guard replay mismatch")
    print("Verified",len(rows),"CatBoost budget predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","fit","lock","predict","verify"))
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.action=="verify":
        verify(args.replay)
    elif args.action=="freeze":
        eng.plan("D")
        print(publish(PLAN,encode(plan())))
    elif args.action=="fit":
        frozen = fixed()
        eng.warm("catboost")
        series = jobs()
        for i,(job,meta) in enumerate(series,1):
            lock = train_one(job,meta,frozen)
            print(i,len(series),meta["task"],meta["fold"],
                  lock["attempts"][-1]["cumulative"],lock["decisions"]["budget"]["status"],
                  flush=True)
    elif args.action=="lock":
        print(publish(LOCK,encode(locked(fixed()))))
    else:
        publish(LEDGER,predict_all(fixed()))
        print(publish(MANIFEST,encode({p.name:data.sha(p) for p in (PLAN,LOCK,LEDGER)})))
        verify()


if __name__=="__main__":
    main()
