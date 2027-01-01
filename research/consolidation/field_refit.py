"""Paired interventions on field history and table-leaf refinement, numeric D only."""
from __future__ import annotations

import os
if __name__ in {"__main__", "__mp_main__"}:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import pickle
import platform
import time

import numba
import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from boostpaths.energy_paths.model import EnergyBoost
from boostpaths.energy_paths.kernel import profile
from boostpaths.refit_paths import model as historical
from boostpaths.scale_paths.trajectory import prepare, predict
from . import adapters, data
from .inventory import BASE, HERE, OUT, ROOT
from .trajectory import digest, encode, jobs, publish, rss, D_FILE, SEED

HOME = ROOT / "outputs/consolidation/c01/field_refit"
PLAN = OUT / "field_refit_plan.json"
LOCK = OUT / "field_refit_lock.json"
LEDGER = OUT / "field_refit_predictions.jsonl"
MANIFEST = OUT / "field_refit_manifest.json"
ENERGY = ("off255","fresh255","fee255","energy255","frozen255")
LEAVES = ("axis238","frozen238","shrink238","triple238")
METHODS = ENERGY + LEAVES
ROUNDS = 64
SETTINGS = dict(max_depth=8,learning_rate=.05,l2=6.,max_bins=128,min_leaf=8,
                feature_fraction=.8,logit_l2=.05)
SLOTS = (1,3)


def plan():
    paths = [Path(__file__), D_FILE, HERE/"data.py", HERE/"trajectory.py",
             HERE/"FIELD_REFIT.md", HERE/"decision_rule.yaml", ROOT/"env/regularization/uv.lock",
             ROOT/"tests/test_consolidation_field_refit.py"]
    src = ROOT/"src/boostpaths"
    for folder in ("energy_paths","refit_paths","scale_paths","lattice_paths","canopy_paths",
                   "shared_paths","pooled_paths","context_paths","main_effects"):
        paths.extend(sorted((src/folder).glob("*.py")))
    for name in ("bit_screen","contrast_kernel","fork_kernel","fork_table","ladder_fork",
                 "partition_table","direction_kernel","route_profiles","route_alignment",
                 "ratio_kernel","consensus_fork"):
        paths.append(src/(name+".py"))
    code = {p.relative_to(ROOT).as_posix(): data.sha(p) for p in paths}
    for obj in (adapters.Encoder, adapters.split_valid, adapters.calibrate):
        code[obj.__name__] = sha256(inspect.getsource(obj).encode()).hexdigest()
    roster = [dict(task=m["task"], fold=m["fold"], family=m["family"], inputs=digest(m))
              for m in jobs()]
    return dict(base=BASE, roles="D_numeric", threads=1, seed=SEED, profile=SETTINGS,
                code=code, jobs=roster, rounds=ROUNDS, slots=SLOTS, methods=METHODS,
                environment=[platform.python_version(),np.__version__,numba.__version__,
                             scipy.__version__])


def fixed():
    if PLAN.read_bytes()!=encode(plan()):
        raise ValueError("Field and refit plan changed")
    return data.sha(PLAN)


def rescale(model, history):
    """Freeze derivatives, accepted levels and centering. Only rescale edge increments."""
    energy = np.zeros_like(model.energy_)
    weight = model.values_.copy()
    levels = model.levels_.copy()
    for t,tree in enumerate(model.levels_):
        for j,trace in enumerate(tree):
            used, col, _, gain, _, scale, _, _ = trace
            if not used:
                continue
            field = model.groups_[int(col)]
            if scale <= 0.:
                raise ArithmeticError("Nonpositive multiplier on a deployed split")
            past = energy[field]
            score, s = profile(gain,past if history else 0.,model.tau_)
            levels[t,j,4:] = score,s,past,s*s*gain
            energy[field] += s*s*gain
            parent = np.arange((1<<j)-1,(2<<j)-1)
            parent = parent[model.rules_[t,parent,0]>=0]
            if len(parent)!=used:
                raise ArithmeticError("Level count does not match deployed rules")
            for child in (2*parent+1,2*parent+2):
                change = model.values_[t,child]-model.values_[t,parent]
                weight[t,child] = weight[t,parent]+change*(s/scale)
    return weight,levels,energy


def fit_energy(x,y,method,seed,rounds):
    mode = {"frozen255":"fresh","off255":"energy"}.get(method,method[:-3])
    model = EnergyBoost(**SETTINGS,n_estimators=rounds,penalty=mode,
                        strength=0. if method=="off255" else .4,random_state=seed).fit(x,y)
    if method=="frozen255":
        model.values_,model.levels_,model.energy_ = rescale(model,True)
    return model


def energy_report(model,method):
    levels = model.levels_[model.levels_[:,:,0]>0]
    energy = np.zeros_like(model.energy_)
    payment = 0.
    for trace in levels:
        _, col, _, gain, score, s, past, added = trace
        field = model.groups_[int(col)]
        if abs(energy[field]-past)>1e-8*(1.+past):
            raise ArithmeticError("Inconsistent field history")
        payment += gain*s*(2.-s)-score
        energy[field] += added
    np.testing.assert_allclose(energy,model.energy_,atol=1e-8,rtol=1e-12)
    tau = model.tau_
    if method=="fee255":
        target = tau*tau*np.count_nonzero(energy)
    elif method=="fresh255":
        target = 2.*tau*np.sqrt(levels[:,7]).sum()
    else:
        target = 2.*tau*np.sqrt(energy).sum()
    np.testing.assert_allclose(payment,target,atol=1e-7,rtol=1e-10)
    if method in ("fresh255","energy255"):
        repeat,_,_ = rescale(model,method=="energy255")
        np.testing.assert_allclose(repeat,model.values_,atol=1e-9,rtol=0.)
    return dict(structure=sha256(model.rules_.tobytes()).hexdigest(),
                levels=len(levels),splits=int(levels[:,0].sum()),energy=float(energy.sum()),
                repeats=int((levels[:,6]>0).sum()),fields=int(np.count_nonzero(energy)),
                charge=float(payment),error=float(abs(payment-target)),
                multiplier=float(levels[:,5].mean()) if len(levels) else None)


def frozen_leaves(path,grid,y,rate):
    """Evaluate original 238 refinement at the original inputs to each axis update."""
    bias,_,_,trees = path
    raw = np.full(len(y),bias)
    total = np.zeros(6)
    for table in trees:
        ids = table.indices(grid)
        anchor = np.clip(table.values/rate,-4.,4.)
        revised,stats = historical.refine(ids,raw,y,anchor,rate,3,True)
        total += stats
        # Preserve *original* inputs to subsequent local interventions.
        raw += table.values[ids]
        change = revised != rate*anchor
        table.values[change] = revised[change]
    return dict(n=len(trees),occupied=int(total[0]),accepted=int(total[1]),mass=float(total[2]),
                gain=float(total[3]),saved=float(total[4]),bound=float(total[5]))


def fit_leaves(x,y,method,seed,rounds):
    mode = "axis" if method=="frozen238" else method[:-3]
    specs = historical.RefitPathBoost(random_state=seed,n_estimators=rounds)._specs()
    encoded = prepare(x,96)
    paths,logs = [],[]
    for slot in SLOTS:
        path,_,_,trace = historical._train(encoded,y,seed+slot,rounds,specs[slot],mode)
        if method=="frozen238":
            rate = historical.RATE if slot==3 else historical.settings("ladder")[slot][2]
            trace = frozen_leaves(path,encoded[0],y,rate)
        logs.append(trace)
        paths.append(path)
    return paths,logs


def leaves_report(x,paths,logs):
    grid = historical._encode(x,paths[0][1])
    keys = []
    for path in paths:
        h = sha256()
        for table in path[3]:
            h.update(np.asarray(table.indices(grid),dtype="<i8").tobytes())
        keys.append(h.hexdigest())
    return dict(structure=digest(keys),paths=logs)


def forecast(obj,x):
    if obj["model"] is None:
        return np.full(len(x),obj["fallback"],dtype=np.float64)
    x = obj["encoder"].transform(x)
    model = obj["model"]
    if obj["method"] in ENERGY:
        f = model.decision_function(x)
    else:
        grid = historical._encode(x,model[0][1])
        f = np.mean([predict(p,grid) for p in model],axis=0)
    out = np.asarray(f*obj["scale"]+obj["offset"],dtype=np.float64)
    if out.shape!=(len(x),) or not np.isfinite(out).all():
        raise ArithmeticError("Invalid prediction")
    return out


def estimate(train,valid,name,seed,rounds):
    if name not in METHODS:
        raise ValueError("Unknown intervention")
    y = train["y"]
    enc = adapters.Encoder().fit(train["x"])
    x = enc.transform(train["x"])
    stop,cal = adapters.split_valid(valid,seed)
    data.safe_roles((valid["g"][stop],valid["g"][cal]),
                    (valid["time"][stop],valid["time"][cal]) if "time" in valid else None)
    if name in ENERGY:
        model,logs = fit_energy(x,y,name,seed,rounds),None
    else:
        model,logs = fit_leaves(x,y,name,seed,rounds)
    obj = dict(method=name,encoder=enc,model=model,scale=1.,offset=0.)
    obj["scale"],obj["offset"] = adapters.calibrate(valid["y"][cal],forecast(obj,valid["x"][cal]))
    return obj,logs,x


def record(meta,name,frozen):
    key = digest([meta,name,frozen])
    path = HOME/"fit"/(key+".json")
    note = json.loads(path.read_bytes())
    row = note["row"]
    if (digest(row)!=note["digest"] or row["key"]!=key or row["inputs"]!=digest(meta)
            or row["method"]!=name or row["task"]!=meta["task"] or row["fold"]!=meta["fold"]
            or row["family"]!=meta["family"] or row["model_sha256"]!=data.sha(path.with_suffix(".bin"))):
        raise ValueError("Field and refit cache mismatch")
    return row


def train_one(meta,train,valid,name,position,frozen):
    key = digest([meta,name,frozen])
    path = HOME/"fit"/(key+".json")
    if path.exists():
        return record(meta,name,frozen)
    seed = SEED+meta["fold"]
    status,error = "ok",None
    t,w = time.process_time(),time.perf_counter()
    try:
        obj,logs,x = estimate(train,valid,name,seed,ROUNDS)
    except (MemoryError,ArithmeticError,ValueError,RuntimeError) as exc:
        status,error = type(exc).__name__,str(exc).split("\n")[0][:160]
        y = train["y"]
        obj = dict(model=None,fallback=float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5))))
    cpu,wall = time.process_time()-t,time.perf_counter()-w
    t = time.process_time()
    if status=="ok":
        summary = (energy_report(obj["model"],name) if name in ENERGY
                   else leaves_report(x,obj["model"],logs))
        summary.update(scale=obj["scale"],offset=obj["offset"])
    else:
        summary = dict(fallback=obj["fallback"])
    blob = pickle.dumps(obj,protocol=5)
    np.testing.assert_array_equal(forecast(obj,valid["x"]),forecast(pickle.loads(blob),valid["x"]))
    checksum = publish(path.with_suffix(".bin"),blob)
    row = dict(task=meta["task"],fold=meta["fold"],family=meta["family"],method=name,position=position,
               status=status,error=error,key=key,inputs=digest(meta),seed=seed,model_sha256=checksum,
               cpu=cpu,wall=wall,fit_rss=rss(),diagnostic_cpu=time.process_time()-t,detail=summary)
    publish(path,encode(dict(row=row,digest=digest(row))))
    return row


def warm():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(192,6))
    y = (x[:,0]*x[:,1]>.1).astype(int)
    g = np.arange(len(y))
    train = dict(x=x[:128],y=y[:128],g=g[:128])
    valid = dict(x=x[128:],y=y[128:],g=g[128:])
    for name in ("energy255","frozen255","shrink238","frozen238"):
        estimate(train,valid,name,SEED,3)


def train_fold(meta,frozen):
    if meta["panel"]!="D" or meta["cats"]:
        raise ValueError("Numeric D only")
    train,valid = data.read(meta,"train"),data.read(meta,"valid")
    data.safe_roles((train["g"],valid["g"]),
                    (train["time"],valid["time"]) if meta["temporal"] else None)
    rng = np.random.default_rng([SEED,255,meta["fold"],*meta["task"].encode()])
    with threadpool_limits(limits=1):
        for pos,name in enumerate(rng.permutation(METHODS)):
            train_one(meta,train,valid,str(name),pos,frozen)
    return meta["task"],meta["fold"]


def check_structure(rows):
    for group in (("frozen255","fresh255"),("frozen238","axis238")):
        a,b = (rows[name] for name in group)
        if a["status"]==b["status"]=="ok" and a["detail"]["structure"]!=b["detail"]["structure"]:
            raise ValueError("Fixed geometry changed")


def lock(frozen):
    records = []
    for meta in jobs():
        rows = {name:record(meta,name,frozen) for name in METHODS}
        check_structure(rows)
        records.extend(rows.values())
    return dict(plan=frozen,records=records)


def predict_one(meta,row,query,replay=False):
    if "y" in query:
        raise PermissionError("External labels forbidden")
    path = HOME/"pred"/(row["key"]+".npy")
    note = path.with_suffix(".json")
    expected = {k:row[k] for k in ("task","fold","family","method","cpu","wall","status")}
    expected.update(filename=path.relative_to(HOME).as_posix(),entry=digest(row))
    if note.is_file():
        payload = json.loads(note.read_bytes())
        out = payload["row"]
        if (payload["digest"]!=digest(out) or any(out[k]!=v for k,v in expected.items())
                or out["sha256"]!=data.sha(path)):
            raise ValueError("Field and refit prediction cache mismatch")
        if not replay:
            return out
    elif replay:
        raise ValueError("Missing prediction receipt")
    blob = (HOME/"fit"/(row["key"]+".bin")).read_bytes()
    if sha256(blob).hexdigest()!=row["model_sha256"]:
        raise ValueError("Serialized model changed")
    obj = pickle.loads(blob)
    x = query["x"]
    t = time.perf_counter()
    logits = forecast(obj,x)
    batch_s = time.perf_counter()-t
    if len(logits)!=meta["n"][2]:
        raise ValueError("Incorrect prediction count")
    stream = io.BytesIO()
    np.save(stream,logits,allow_pickle=False)
    if replay:
        if path.read_bytes()!=stream.getvalue():
            raise ValueError("Field and refit replay mismatch")
        return out
    fingerprint = publish(path,stream.getvalue())
    samples = []
    for j in range(32):
        i = j%len(x)
        t = time.perf_counter_ns()
        value = forecast(obj,x[i:i+1])
        if j:
            samples.append((time.perf_counter_ns()-t)/1e6)
        np.testing.assert_array_equal(value,logits[i:i+1])
    p50,p95 = np.percentile(samples,[50,95])
    out = dict(expected,sha256=fingerprint,batch_s=batch_s,rss=max(rss(),row["fit_rss"]),
               p50=float(p50),p95=float(p95))
    publish(note,encode(dict(row=out,digest=digest(out))))
    return out


def predict_all(frozen,replay=False):
    if LOCK.read_bytes()!=encode(lock(frozen)):
        raise ValueError("Unsealed fits")
    rows = []
    with threadpool_limits(limits=1):
        for meta in jobs():
            query = data.read(meta,"query")
            for name in METHODS:
                rows.append(predict_one(meta,record(meta,name,frozen),query,replay))
    return b"".join(map(encode,rows))


def verify(replay=False):
    manifest = json.loads(MANIFEST.read_bytes())
    for path in (PLAN,LOCK,LEDGER):
        if manifest[path.name]!=data.sha(path):
            raise ValueError("Field and refit manifest changed")
    design = json.loads(PLAN.read_bytes())
    sealed = json.loads(LOCK.read_bytes())
    records = sealed["records"]
    roster = {(e["task"],e["fold"],name):e["inputs"] for e in design["jobs"]
              for name in design["methods"]}
    fits = {(r["task"],r["fold"],r["method"]):r for r in records}
    if (len(fits)!=len(records) or {k:r["inputs"] for k,r in fits.items()}!=roster
            or sealed["plan"]!=data.sha(PLAN)):
        raise ValueError("Invalid fit coverage")
    for e in design["jobs"]:
        check_structure({m:fits[e["task"],e["fold"],m] for m in design["methods"]})
    for line in LEDGER.read_bytes().splitlines():
        p = json.loads(line)
        fit = fits.pop((p["task"],p["fold"],p["method"]),None)
        if (fit is None or p["entry"]!=digest(fit) or p["filename"]!=f'pred/{fit["key"]}.npy'
                or any(p[k]!=fit[k] for k in ("family","status","cpu","wall"))):
            raise ValueError("Invalid prediction")
    if fits:
        raise ValueError("Missing predictions")
    if replay and LEDGER.read_bytes()!=predict_all(fixed(),replay=True):
        raise ValueError("Replay ledger mismatch")
    print(f"Verified {len(records)} field history and leaf refinement predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","fit","lock","predict","verify"))
    parser.add_argument("--jobs",type=int,default=1,choices=(1,2))
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.action=="verify":
        verify(args.replay)
    elif args.action=="freeze":
        print(publish(PLAN,encode(plan())))
    elif args.action=="fit":
        frozen = fixed()
        rows = sorted(jobs(),key=lambda m:m["p"]*m["n"][0],reverse=True)
        with ProcessPoolExecutor(max_workers=args.jobs,initializer=warm) as pool:
            progress = [pool.submit(train_fold,m,frozen) for m in rows]
            for i,done in enumerate(as_completed(progress),1):
                print(i,"of",len(rows),*done.result(),flush=True)
    elif args.action=="lock":
        print(publish(LOCK,encode(lock(fixed()))))
    else:
        publish(LEDGER,predict_all(fixed()))
        print(publish(MANIFEST,encode({p.name:data.sha(p) for p in (PLAN,LOCK,LEDGER)})))
        verify()


if __name__=="__main__":
    main()
