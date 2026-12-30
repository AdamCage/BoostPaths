"""114. Two independent refits and matched logit attribution games for GeometryBoostSix."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path

from research.integrate113 import run as source
from research.external101 import run as match
from boostpaths.geometry_six import GeometryBoostSix

OUT = Path("results/114")
ARCHIVE, PROTOCOL = OUT/"runs.jsonl.gz", OUT/"protocol.json"
digest, encode = source.digest, source.encode
NAME = "geo_all"


def setup(training):
    registry, first, prior = match.locked(training)
    if (match.checksums() != json.loads((match.ROOT/"checksums.json").read_bytes())
            or source.checksums() != json.loads((source.OUT/"checksums.json").read_bytes())):
        raise ValueError("Changed inputs")
    signature = dict(tasks=sorted(registry), explanation=first, classifier=source.locked(training)[1],
                     seeds=list(match.SEEDS), name=NAME,
                     files={str(f.as_posix()):source.bench.previous._source_hash(f)
                            for f in (Path("research/audit114/run.py"),Path("research/audit114/plan.md"))})
    return signature, registry, prior


def rename(row,name):
    return dict(row,model=name,explain=dict(row["explain"],method=name))


def fit(task, seed, meta):
    prepared, data = match.prepared(task,meta["categorical"])
    if prepared != meta:
        raise ValueError("Unpaired design")
    x,y,test,groups,splits = data
    tr,val = splits[seed]
    model = GeometryBoostSix(random_state=seed).fit(x,y,validation_indices=val)
    e = match.collect(task,seed,"tail",model,x,y,test,groups)
    row = dict(task=task,model="tail",seed=seed,explain=e,split_hash=digest(tr,val),
               raw_hash=digest(model.decision_function(test)),rounds=model.rounds_.tolist(),
               weights=model.weights_.tolist(),evaluated=list(map(len,model.validation_curves_)),
               curves_hash=digest(*model.validation_curves_),
               **{k:meta[k] for k in ("data_hash","groups_hash","n_test","n_train","features")})
    match.validate(row,meta)
    return rename(row,NAME)


def tables(rows, registry, prior):
    controls = match.first_rows(prior)
    with gzip.open(match.ARCHIVE,"rt",encoding="utf-8") as file:
        controls.extend(map(json.loads,file))
    expected = {r["task"]:r for r in map(json.loads,(source.OUT/"runs.jsonl").read_bytes().splitlines())
                if r["seed"] == match.SEEDS[0] and r["model"] == NAME}
    for r in rows:
        if r["model"] != NAME or r["explain"]["method"] != NAME:
            raise ValueError("Unknown estimator")
        if r["seed"] == match.SEEDS[0]:
            base = expected.pop(r["task"])
            if any(r[k] != base[k] for k in ("rounds","evaluated","weights","curves_hash","raw_hash")):
                raise ValueError("Different base than 113")
    if expected:
        raise ValueError("Missing validation fit")
    paired = [r for r in controls if r["model"] != "tail"] + [rename(r,"tail") for r in rows]
    result = match.tables(paired,registry)
    for name in ("tasks","summary","coalitions"):
        result[name]["model"] = result[name].model.replace({"tail":NAME})
    result["effects"].insert(0,"model",NAME)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze","build","replay"):
        mode.add_argument("--"+arg,action="store_true")
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    signature,registry,prior = setup(args.freeze or args.build or args.replay)
    if args.freeze:
        OUT.mkdir(exist_ok=True,parents=True)
        with PROTOCOL.open("xb") as file:
            file.write(encode(signature))
        return
    if json.loads(PROTOCOL.read_bytes()) != signature:
        raise ValueError("Changed sources")
    if args.build and ARCHIVE.exists():
        raise FileExistsError("Use --replay to verify a completed run")
    if args.build or args.replay:
        order = sorted(registry,key=lambda t:-registry[t]["n_train"]*registry[t]["features"])
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(fit,t,s,registry[t]) for t in order for s in match.SEEDS]
            for i,future in enumerate(as_completed(jobs)):
                r = future.result()
                print(i+1,len(jobs),r["task"],r["seed"],flush=True)
            actual = sorted([f.result() for f in jobs],key=lambda r:(r["task"],r["seed"]))
        if setup(True)[0] != signature:
            raise ValueError("Changed sources")
        tables(actual,registry,prior)
        blob = b"".join(map(encode,actual))
        if args.build:
            ARCHIVE.write_bytes(gzip.compress(blob,mtime=0))
        elif blob != gzip.decompress(ARCHIVE.read_bytes()):
            raise ValueError("Replay mismatch")
    with gzip.open(ARCHIVE,"rt",encoding="utf-8") as file:
        result = tables(list(map(json.loads,file)),registry,prior)
    for name,table in result.items():
        path = OUT/(name+".csv")
        blob = table.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError("Changed table")
    print(result["effects"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
