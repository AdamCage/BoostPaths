"""045. Produce the immutable prediction ledger before generating any new outcomes."""
import argparse
from hashlib import sha256
from pathlib import Path

from . import early_archive as arc, early_core as ec, early_diagnostics as diag
from . import temporal_core as c

FROZEN = ("forecasts.csv", "freeze.json")
BASE = Path("results/043/models.csv")


def inputs():
    return arc.inputs(45, ("early_paths","early_diagnostics","early_forecast"),
                      (str(BASE), "results/043/pilot.csv","results/043/pilot.json",
                       "research/early-paths.md"))


def replay(key):
    world, rep = key
    seed = ec.seed_for(1, world, rep)
    historical = ec.past(world, seed)
    fits = ec.fit(historical, seed)
    records = {r["profile"]:r for r in c.table(BASE)
               if r["world"]==world and int(r["rep"])==rep}
    fingerprints = {}
    for p, winner in ec.chosen(fits).items():
        fingerprint = winner.fingerprint()
        r = records[p]
        if (fingerprint!=r["fingerprint"] or winner.start!=int(r["start"])
                or winner.val!=float(r["loss"]) or winner.trees!=int(r["length"])):
            raise ValueError(f"Different 043 model {key} {p}")
        fingerprints[p] = fingerprint
    return seed, historical, fits, fingerprints


def job(key):
    seed, historical, fits, digests = replay(key)
    new = ec.new_x(seed, blind=True)
    view = [new[k] for k in ("test", *ec.FUTURES)]
    predictions = diag.forecast([fits[p] for p in ec.PROFILES], historical["validation"],
                                view, (seed+40,seed+41))
    if predictions[0]!=predictions[5] or predictions[2]!=predictions[6]:
        raise ValueError("Prediction changed despite identical X")
    return [dict(world=key[0],rep=key[1],horizon=h,**digests,**prediction)
            for h,prediction in zip(ec.FUTURES,predictions,strict=True)]


def check(folder):
    records = c.table(folder/"forecasts.csv")
    keys = arc.history_keys()
    if [(r["world"],int(r["rep"]),r["horizon"]) for r in records] != [
            (w,i,h) for w,i in keys for h in ec.FUTURES]:
        raise ValueError("Calendar mismatch")
    for pos in range(0,len(records),len(ec.FUTURES)):
        for j,k in ((0,5),(2,6)):
            a = records[pos+j]
            b = records[pos+k]
            if {**a,"horizon":b["horizon"]}!=b:
                raise ValueError("Not invariant to hidden outcomes")
    info = dict(inputs=inputs(), histories=len(keys),
                files={"forecasts.csv": c.digest(folder/"forecasts.csv", True)})
    arc.write_or_check(folder/"freeze.json", c.encode(info), False)
    return records


def run(folder, mode, jobs):
    snapshot = inputs()
    if mode!="verify":
        if mode=="seal" and any((folder/f).exists() for f in FROZEN):
            raise FileExistsError("Use a new folder for an independent seal")
        raw = c.csv_bytes([r for batch in arc.parallel(job, arc.history_keys(), jobs) for r in batch])
        if inputs()!=snapshot:
            raise ValueError("Changed inputs")
        info = dict(inputs=snapshot, histories=len(arc.history_keys()),
                    files={"forecasts.csv":sha256(raw).hexdigest()})
        arc.write_or_check(folder/"forecasts.csv", raw, mode=="seal")
        arc.write_or_check(folder/"freeze.json", c.encode(info), mode=="seal")
    rows = check(folder)
    print("045", mode, len(rows), c.digest(folder/"forecasts.csv", True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal","refit","verify"))
    cli.add_argument("--out",type=Path, default=Path("results/045"))
    cli.add_argument("--jobs",type=int,default=10)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
