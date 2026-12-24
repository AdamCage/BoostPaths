"""Local protocol snapshots, execution and integrity checks."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8", newline="\n")


def plan(identifier):
    cfg = Path("experiments") / f"{identifier}.json"
    config = json.loads(cfg.read_text(encoding="utf-8"))
    if config["id"] != identifier:
        raise ValueError("Wrong experiment ID")
    modules = {"001": ["instability", "features", "metrics"], "002": ["credit"],
               "003": ["public", "instability", "features", "metrics"],
               "004": ["reference", "instability", "features", "metrics"]}[identifier]
    sources = [Path("src/boostpaths") / f"{name}.py"
               for name in ["worlds", "paths", *modules]]
    inputs = [cfg, Path(config["protocol"]), Path("uv.lock"), *sources]
    if identifier == "003":
        inputs.append(Path("data/public/SouthGermanCredit.asc"))
    if identifier == "004":
        inputs.extend([Path("experiments/001.json"), Path("results/001/manifest.json")])
        inputs.extend(sorted(Path("results/001/panels").glob("credit-3000-*.npz")))
    hashes = {p.as_posix(): sha(p) for p in inputs}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return config, {"protocol_sha256": digest, "inputs": hashes}


def freeze(identifier, out):
    _, basis = plan(identifier)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("A new protocol requires an empty directory")
    path = out / "protocol.lock.json"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump({"frozen_utc": now(), **basis}, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Frozen", path, basis["protocol_sha256"])


def verify_plan(identifier, out):
    config, basis = plan(identifier)
    snapshot = json.loads((out / "protocol.lock.json").read_text(encoding="utf-8"))
    if any(snapshot[k] != v for k, v in basis.items()):
        raise ValueError("Inputs differ from the frozen protocol. Use a new run directory.")
    return config, basis


def execute(identifier, out, jobs):
    config, basis = verify_plan(identifier, out)
    if (out / "manifest.json").exists():
        raise ValueError("Preserving existing run. Choose a new output directory.")
    started = now()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    outcome = None
    if identifier == "001":
        from .instability import run
        run(config, out, jobs)
    elif identifier == "002":
        from .credit import run
        outcome = run(config, out)
    elif identifier == "003":
        from .public import run
        outcome = run(config, out)
    else:
        from .reference import run
        verify("001", Path("results/001"))
        outcome = run(config, out, jobs)
    verify_plan(identifier, out)
    import importlib.metadata as md
    files = {f.name: sha(f) for f in sorted(out.glob("*.csv"))}
    if identifier == "004":
        files["reference.npz"] = sha(out / "reference.npz")
    if not files:
        raise ValueError("No experiment data")
    dump(out / "manifest.json", {
        "id": identifier, "started_utc": started, "finished_utc": now(),
        "python": sys.version, "platform": platform.platform(),
        "versions": {p: md.version(p) for p in ("catboost", "numpy", "scikit-learn", "scipy")},
        "protocol_sha256": basis["protocol_sha256"],
        "protocol_lock_sha256": sha(out / "protocol.lock.json"),
        "scores_sha256": files.get("scores.csv"), "files": files,
        **({"outcome": outcome} if outcome else {}),
    })
    print("Recorded", out / "manifest.json")


def verify(identifier, out):
    config, basis = verify_plan(identifier, out)
    record = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    expected_names = {
        "001": {"scores.csv"},
        "002": {"credit_rows.csv", "credit_replicates.csv", "credit_summary.csv"},
        "003": {"public_rows.csv", "public_replicates.csv"},
        "004": {"reference.npz", "sensitivity.csv"},
    }
    if (record["id"] != identifier or record["protocol_sha256"] != basis["protocol_sha256"]
            or record["protocol_lock_sha256"] != sha(out / "protocol.lock.json")
            or not expected_names[identifier].issubset(record["files"])):
        raise ValueError("Manifest differs from protocol")
    for name, expected in record["files"].items():
        if Path(name).name != name or sha(out / name) != expected:
            raise ValueError(f"Data have changed in {name}")
    if identifier == "001":
        from .checks import verify_panels
        verify_panels(config, out, record)
    elif identifier == "002":
        from .check_credit import verify_credit
        verify_credit(config, out)
    elif identifier == "003":
        from .checks import verify_public
        verify_public(config, out, record)
    else:
        from .reference import check
        check(config, out, record)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "verify", "report"])
    parser.add_argument("id", choices=["001", "002", "003", "004"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel panels for 001 and 004")
    args = parser.parse_args()
    out = args.out or Path("results") / args.id
    if args.action == "freeze":
        freeze(args.id, out)
    elif args.action == "run":
        execute(args.id, out, args.jobs)
    else:
        config = verify(args.id, out)
        if args.action == "report":
            from .report import render
            render(args.id, config, out)
        print("Verified", out)


if __name__ == "__main__":
    main()
