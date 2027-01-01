"""061 on numeric D. Only max vs fb changes the correction, with one or three paths."""
from .engine import (atomic, canonical, core_id, fingerprint, read_json, save, sha,
                     threadpool_limits)
from . import adapters as ad
from .data import PLAN, read, LOCAL
from .inventory import OUT, HERE
from boostpaths.maxbias import MaxBiasBoost
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
import argparse
import io
import json
import time
import numpy as np


HOME = LOCAL.parent / "maxbias_control"
LEDGER = OUT / "maxbias_control_predictions.jsonl"
MANIFEST = OUT / "maxbias_control_manifest.json"
LOCK = OUT / "maxbias_control_plan.json"
MODES = ("fb", "max")
ARMS = (1, 3)


def panel():
    return [r for r in read_json(OUT/"D.json") if not r["cats"]]


def plan(freeze=False):
    lock = dict(code=core_id(), diagnostic=sha(Path(__file__)), seed=PLAN["seed"], rounds=256,
                modes=list(MODES), paths=list(ARMS), folds=[fingerprint(r) for r in panel()])
    if freeze:
        save(LOCK, lock)
    if read_json(LOCK) != lock:
        raise ValueError("Frozen MaxBias control changed")
    return sha(LOCK)


def job(args):
    meta, mode, frozen, replay = args
    task, fold = meta["task"], meta["fold"]
    seed = PLAN["seed"] + fold
    key = fingerprint([frozen, meta, mode])
    path = HOME / key
    record = path/"receipt.json"
    if record.exists() and not replay:
        return check(meta, mode, frozen)
    train, val = read(meta,"train"), read(meta,"valid")
    with threadpool_limits(1):
        t, w = time.process_time(), time.perf_counter()
        enc = ad.Encoder().fit(train["x"])
        model = MaxBiasBoost(mode=mode, seed=seed, rounds=256, calibrate=False)
        model.fit(enc.transform(train["x"]), train["y"])
        if model.fallback_:
            raise ValueError("Unexpected fallback")
        _, cal = ad.split_valid(val, seed)
        v = enc.transform(val["x"][cal])
        z = val["y"][cal]
        base = time.process_time()-t, time.perf_counter()-w
        costs, fits, coefs = {}, {}, {}
        for n in ARMS:
            t, w = time.process_time(), time.perf_counter()
            m = copy(model)
            m.paths_ = model.paths_[:n]
            a, b = ad.calibrate(z, m.decision_function(v))
            costs[n] = base[0]+time.process_time()-t, base[1]+time.perf_counter()-w
            fits[n] = ad.Predictor("maxbias061", enc, m, False, a, b)
            coefs[str(n)] = [a, b]
        lock = path/"lock.json"
        if lock.exists():
            if read_json(lock)["coefs"] != coefs:
                raise ValueError("Validation replay")
            costs = {int(k): v for k,v in read_json(lock)["costs"].items()}
        else:
            save(lock, dict(key=key, coefs=coefs, costs=costs))
        x = read(meta,"query")["x"]
        rows = []
        for n in ARMS:
            output = fits[n].predict(x)
            if not np.isfinite(output).all():
                raise ValueError("Output")
            b = io.BytesIO()
            np.save(b, output, allow_pickle=False)
            f = path / (str(n)+".npy")
            atomic(f, b.getvalue())
            rows.append(dict(task=task, fold=fold, method=mode+"061_"+str(n), status="ok",
                      lock=sha(lock), filename=f.relative_to(HOME).as_posix(), sha256=sha(f),
                      cpu=costs[n][0], wall=costs[n][1], paths=n))
        save(record, rows)
        return check(meta, mode, frozen)


def check(meta, mode, frozen):
    key = fingerprint([frozen, meta, mode])
    receipt = read_json(HOME/key/"receipt.json")
    lock = HOME/key/"lock.json"
    if len(receipt) != 2 or read_json(lock)["key"] != key:
        raise ValueError("MaxBias coverage")
    for n, r in zip(ARMS, receipt, strict=True):
        if (r["lock"] != sha(lock) or r["method"] != mode+"061_"+str(n)
            or r["filename"] != f"{key}/{n}.npy" or r["fold"] != meta["fold"] or r["task"] != meta["task"]
            or r["sha256"] != sha(HOME/r["filename"])):
            raise ValueError("MaxBias receipt")
    return receipt


def verify():
    frozen = plan()
    rows = [r for meta in panel() for m in MODES for r in check(meta, m, frozen)]
    if not LEDGER.exists() or LEDGER.read_bytes() != b"".join(canonical(r)+b"\n" for r in rows):
        raise ValueError("MaxBias ledger")
    if read_json(MANIFEST) != dict(rows=len(rows), plan=frozen, ledger=sha(LEDGER)):
        raise ValueError("MaxBias manifest")
    print("verified",len(rows),sha(MANIFEST))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("freeze", "run", "verify", "replay"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    digest = plan(args.step == "freeze")
    if args.step == "freeze":
        print(digest)
    else:
        if args.step != "verify":
            inputs = [(r, m, digest, args.step == "replay") for r in panel() for m in MODES]
            rows = []
            with ProcessPoolExecutor(args.workers) as pool:
                for i, batch in enumerate(pool.map(job, inputs)):
                    print(i+1, len(inputs), batch[0]["method"], batch[0]["task"], flush=True)
                    rows.extend(batch)
            atomic(LEDGER, b"".join(canonical(r)+b"\n" for r in rows))
            save(MANIFEST, dict(rows=len(rows), plan=digest, ledger=sha(LEDGER)))
        verify()
