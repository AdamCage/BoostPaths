"""043. Common LightGBM baselines with disjoint calibration and evaluation samples."""
import argparse
from pathlib import Path

from . import early_core as ec, early_archive as arc, early_evaluation as ev, temporal_core as c


def job(pair):
    world, rep = pair
    seed = ec.seed_for(1, world, rep)
    blocks = ec.past(world, seed)
    fits = ec.fit(blocks, seed)
    blocks.update(ec.futures(world, seed))
    return ev.identify(ev.evaluate(blocks, fits), world=world, rep=rep)


def inputs():
    return arc.inputs(43, ("early_baseline","early_evaluation"), ("research/early-pilot.md",))


def analyze(folder):
    keys = arc.history_keys()
    panel, periods = ev.read_panel(folder, keys, ec.FUTURES)
    means = ev.means(panel, periods, keys, ec.FUTURES)
    ids = arc.bootstrap(43)
    tests = {"spread":0., "absolute":0., "test":.002, "holdout":.002, "auc_holdout":.005}
    comparisons = [("conservative_slope","free_slope")]
    comparisons.extend((p+"_"+s, p+"_raw") for p in ec.PROFILES for s in ("offset","slope"))
    result = {}
    for first, other in comparisons:
        details = {}
        for field in (*tests, "collapsed", "train", "validation","same_time","auc_same_time",
                      "total","future","harm","abs_bias","brier","auc_gap","auc_spread",
                      "excess_shift","risk_shift"):
            sign = -1 if field=="auc_holdout" else 1
            d = [sign*(panel[k,first,"far"][field]-panel[k,other,"far"][field]) for k in keys]
            name = "auc_deterioration" if field=="auc_holdout" else field
            details[name] = arc.paired(d, ids, 5, tests.get(field, 0.))
        ok = all(v["passed"] for v in list(details.values())[:5]) and details["collapsed"]["mean"]<=0
        result[first+"_minus_"+other] = dict(stable=bool(ok), stats=details)
    return {"means.csv": c.csv_bytes(means), "summary.json": c.encode(result)}


def run(folder, mode, jobs):
    snapshot = inputs()
    pilot = Path("results/043")
    for name in ("pilot.csv","pilot.json"):
        arc.write_or_check(folder/name, (pilot/name).read_bytes(), mode=="run")
    if mode!="verify":
        arc.tables(folder, arc.parallel(job, arc.history_keys(), jobs), ev.FILES, mode=="run")
    outputs = analyze(folder)
    for name, data in outputs.items():
        arc.write_or_check(folder/name, data, mode=="run")
    if snapshot != inputs():
        raise ValueError("Inputs changed during fitting")
    arc.manifest(43, folder, snapshot, (*ev.FILES, *outputs, "pilot.csv","pilot.json"), mode=="run")
    print("043", mode, "verified", len(arc.history_keys())*16, "fits")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run","refit","verify"))
    cli.add_argument("--out", type=Path, default=Path("results/043"))
    cli.add_argument("--jobs", type=int, default=10)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
