"""Local freeze, run, replay and checks for training experiments 010/011."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform

from .cli import dump, now, sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(identifier):
    cfg = Path(f"experiments/{identifier}.json")
    params = read(cfg)
    if params["id"] != identifier or identifier not in ("010", "011"):
        raise ValueError("Invalid experiment")
    sources = ["cli", "cycle3", "cohorts", "public", "instability", "paths", "features",
               "worlds", "trajectory", "intervention", "trial_metrics"]
    inputs = [cfg, Path(params["protocol"]), Path("research/trajectory-method.md"),
              Path("pyproject.toml"), Path("env/regularization/uv.lock"),
              Path("env/regularization/pyproject.toml")]
    inputs.extend(Path("src/boostpaths") / f"{s}.py" for s in sources)
    if identifier == "010":
        inputs.extend([Path("experiments/003.json"), Path("data/public/SouthGermanCredit.asc")])
        inputs.extend(Path("data/public/transfer") / s for s in
                      ("bank.csv", "data_banknote_authentication.txt", "winequality-red.csv"))
    files = {f.as_posix(): sha(f) for f in inputs}
    return params, {"protocol_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                    "inputs": files}


def freeze(identifier, out):
    _, basis = plan(identifier)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty directory")
    with (out / "protocol.lock.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump({"frozen_utc": now(), **basis}, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print("Frozen", out, basis["protocol_sha256"])


def check(identifier, out):
    cfg, basis = plan(identifier)
    snapshot = read(out / "protocol.lock.json")
    if any(snapshot[k] != v for k, v in basis.items()):
        raise ValueError("Protocol or source differs from the frozen files")
    return cfg, basis


def _worker(cfg, key, out):
    import numpy as np
    from .intervention import compute
    from .trial_metrics import archive
    results = compute(cfg, key)
    path = archive(out, key)
    with path.with_suffix(".tmp").open("xb") as file:
        np.savez_compressed(file, **results)
    path.with_suffix(".tmp").replace(path)
    return key


def evidence(out):
    files = {f.relative_to(out).as_posix(): sha(f) for f in sorted(out.rglob("*"))
             if f.suffix in (".csv", ".npz")}
    return dict(files=files, protocol_lock_sha256=sha(out / "protocol.lock.json"))


def execute(identifier, out, jobs):
    cfg, basis = check(identifier, out)
    if jobs < 1 or any(f.name != "protocol.lock.json" for f in out.iterdir()):
        raise ValueError("Use a new, frozen output directory and positive job count")
    from .intervention import design
    from .trial_metrics import collect
    started = now()
    (out / "panels").mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        todo = [pool.submit(_worker, cfg, k, out) for k in design(cfg)]
        for i, done in enumerate(as_completed(todo), 1):
            key = done.result()
            if i % 4 == 0:
                print(identifier, f"{i}/{len(todo)}", key, flush=True)
    report = collect(cfg, out, checking=False)
    if report != collect(cfg, out, checking=True):
        raise ValueError("Outcome differs")
    check(identifier, out)
    packages = ("numpy", "numba", "llvmlite", "xgboost", "scipy")
    dump(out / "manifest.json", dict(id=identifier, protocol_sha256=basis["protocol_sha256"],
         started_utc=started, finished_utc=now(), jobs=jobs, python=platform.python_version(),
         versions={p: metadata.version(p) for p in packages}, outcome=report, **evidence(out)))
    print("Complete", identifier, report["primary"], report["differences"][report["primary"].split()[-1]])


def verify(identifier, out):
    from .trial_metrics import collect
    cfg, basis = check(identifier, out)
    manifest = read(out / "manifest.json")
    check_values = dict(id=identifier, protocol_sha256=basis["protocol_sha256"], **evidence(out))
    if any(manifest[k] != v for k, v in check_values.items()):
        raise ValueError("Manifest or numeric files differ")
    if manifest["outcome"] != collect(cfg, out, checking=True):
        raise ValueError("Reported summaries differ")
    print("Verified", out, len(manifest["files"]), "numeric files")
    return manifest


def main():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "verify"])
    parser.add_argument("identifier", choices=["010", "011"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    ident = args.identifier
    out = args.out or Path("results") / ident
    if args.action == "freeze":
        freeze(ident, out)
    elif args.action == "run":
        execute(ident, out, args.jobs)
    else:
        verify(ident, out)


if __name__ == "__main__":
    main()
