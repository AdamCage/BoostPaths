"""Generate future outcomes only after publishing the forecast ledger."""
import argparse
from pathlib import Path

from . import early_archive as arc, early_core as ec, factorial_core as fc
from . import factorial_forecast as frozen, temporal_core as c

FILES = ("metrics.csv.gz", "targets.csv.gz", "models.csv")
CHECK = ("world", "rep", *frozen.FACTORS[:3], "horizon", "free", "conservative",
         "test_x", "target_x")


def assess(stage, key, horizons):
    history = fc.past(stage, key)
    data = ec.futures(key[0], fc.seed(stage, key), blind=True)
    future = {h: data[h] for h in ("test", *horizons)}
    hashes = {k: frozen.digest(block.X) for k, block in future.items()}
    direct = fc.compare(stage, key, history) if key[1] == 0 else None
    metrics, targets, models = [], [], []
    for i, (t, u, a, fits) in enumerate(fc.variants(stage, key, history)):
        ident = frozen.identity(key, (t, u, a), fits)
        if direct is not None and any(ident[k] != v for k, v in direct[i].items()):
            raise ValueError("Selected model differs from direct fit")
        design = {k: v for k, v in ident.items() if k not in ec.PROFILES}
        for p, item in ec.chosen(fits).items():
            b0, b1 = item.params["slope"]
            models.append(dict(**design, profile=p, trees=item.trees, start=item.start,
                               intercept=b0, slope=b1, fingerprint=ident[p],
                               direct_check=int(direct is not None)))
        scores, changes = fc.evaluate(fits, history, t, future)
        metrics.extend(dict(**design, **r) for r in scores)
        targets.extend(dict(**ident, test_x=hashes["test"], target_x=hashes[r["horizon"]],
                            **r) for r in changes)
    return metrics, targets, models


def job(key):
    return assess(48, key, frozen.HORIZONS)


def index(rows, columns):
    out = {(*frozen.key_of(r, False), *(r[k] for k in columns)): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Duplicate record")
    return out


def join(folder, forecasts, horizons, copies):
    scores = index(c.table(folder / FILES[0]), ("profile", "period"))
    targets = index(c.table(folder / FILES[1]), ("horizon",))
    models = index(c.table(folder / FILES[2]), ("profile",))
    total = len(forecasts) // (copies * len(horizons))
    if (len(scores) != total * 2 * (4 + len(horizons)) or len(models) != total * 2
            or len(targets) != total * len(horizons)):
        raise ValueError("Incomplete assessment")
    paired = []
    for f in forecasts:
        key, h = frozen.key_of(f, False), f["horizon"]
        target = targets[*key, h]
        if any(f[k] != target[k] for k in CHECK):
            raise ValueError("Forecast and outcome do not refer to the same pair")
        for p in ec.PROFILES:
            m = models[*key, p]
            if m["fingerprint"] != f[p] or int(m["direct_check"]) != (key[1] == 0):
                raise ValueError("Incorrect scoring model")
            for period in ("train", "within", "validation", "test", h):
                if (*key, p, period) not in scores:
                    raise ValueError("Missing period")
        for field, column in (("expected", "risk"), ("observed", "loss")):
            changes = [float(scores[*key, p, h][column]) - float(scores[*key, p, "test"][column])
                       for p in ec.PROFILES]
            if (any(float(target[field+"_"+p]) != v for p, v in zip(ec.PROFILES, changes))
                    or changes[0] - changes[1] != float(target[field])):
                raise ValueError("Loss changes do not match target")
        paired.append({**f, **target})
    return paired, scores


def read(folder):
    return join(folder, frozen.read(folder), frozen.HORIZONS, 2)


def run(folder, mode, jobs):
    snapshot = frozen.inputs()
    frozen.read(folder)
    if mode != "verify":
        write = mode == "reveal"
        if write and any((folder / f).exists() for f in FILES):
            raise FileExistsError("Use refit for an existing archive")
        batches = arc.parallel(job, fc.keys(48), jobs)
        if frozen.inputs() != snapshot:
            raise ValueError("Inputs changed during fitting")
        arc.tables(folder, batches, FILES, write)
    print("048", mode, "verified", len(read(folder)[0]), "forecast pairs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("reveal", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/048"))
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
