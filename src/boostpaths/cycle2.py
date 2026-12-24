"""Preserve original 001–004 runner. Freeze and check 005–006 from project root."""
import argparse
import hashlib
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
import sys

from .cli import dump, now, sha

EXPERIMENTS = {"005": "transfer", "006": "shift"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(identifier):
    cfg = Path("experiments") / f"{identifier}.json"
    config = _read(cfg)
    if config["id"] != identifier or identifier not in EXPERIMENTS:
        raise ValueError("Invalid protocol")
    names = ["cli", "cycle2", "worlds", "paths", "features", "engines", "metrics",
             "instability", "public", "cohorts", "transfer", "transfer_metrics"]
    inputs = [cfg, Path(config["protocol"]), Path("pyproject.toml"),
              Path("env/transfer/pyproject.toml"), Path("env/transfer/uv.lock"),
              Path("experiments/003.json"), Path("data/public/SouthGermanCredit.asc")]
    inputs.extend(Path("data/public/transfer") / filename for filename in
                  ("bank.csv", "data_banknote_authentication.txt", "winequality-red.csv"))
    if identifier == "006":
        names.append("shift")
        upstream = Path("results/005")
        inputs.extend([Path("experiments/005.json"), upstream / "manifest.json",
                       upstream / "protocol.lock.json"])
        inputs.extend(sorted((upstream / "panels").glob("*-700-*.npz")))
    inputs.extend(Path("src/boostpaths") / f"{name}.py" for name in names)
    hashes = {p.as_posix(): sha(p) for p in inputs}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return config, {"protocol_sha256": digest, "inputs": hashes}


def freeze(identifier, out):
    if identifier == "006":
        verify("005", Path("results/005"))
    _, basis = plan(identifier)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty directory")
    with (out / "protocol.lock.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump({"frozen_utc": now(), **basis}, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print("Frozen", out, basis["protocol_sha256"])


def check_plan(identifier, out):
    cfg, basis = plan(identifier)
    locked = _read(out / "protocol.lock.json")
    if any(locked[k] != value for k, value in basis.items()):
        raise ValueError("Frozen inputs changed. Choose a new run directory.")
    return cfg, basis


def _evidence(out):
    files = {f.relative_to(out).as_posix(): sha(f)
             for f in sorted(out.rglob("*")) if f.suffix in (".csv", ".npz")}
    return dict(protocol_lock_sha256=sha(out / "protocol.lock.json"), files=files,
                scores_sha256=files.get("scores.csv", files.get("shift_rows.csv")))


def execute(identifier, out, jobs):
    cfg, basis = check_plan(identifier, out)
    if jobs < 1 or any(p.name != "protocol.lock.json" for p in out.iterdir()):
        raise ValueError("Expected jobs >= 1 and a fresh frozen directory")
    if identifier == "006":
        verify("005", Path("results/005"))
    started = now()
    module = import_module("." + EXPERIMENTS[identifier], __package__)
    outcome = module.run(cfg, out, jobs)
    if outcome != module.verify(cfg, out):
        raise ValueError("Recomputed summary disagrees")
    check_plan(identifier, out)
    packages = ("catboost", "xgboost", "lightgbm", "numpy", "scikit-learn", "scipy")
    dump(out / "manifest.json", {
        "id": identifier, "started_utc": started, "finished_utc": now(),
        "python": sys.version, "platform": platform.platform(),
        "versions": {p: metadata.version(p) for p in packages},
        "protocol_sha256": basis["protocol_sha256"], **_evidence(out), "outcome": outcome,
    })
    print("Completed", out, outcome.get("differences", outcome))


def verify(identifier, out):
    cfg, basis = check_plan(identifier, out)
    doc = _read(out / "manifest.json")
    fields = {"id": identifier, "protocol_sha256": basis["protocol_sha256"], **_evidence(out)}
    if any(doc[k] != value for k, value in fields.items()):
        raise ValueError("Saved evidence differs from the manifest")
    module = import_module("." + EXPERIMENTS[identifier], __package__)
    if module.verify(cfg, out) != doc["outcome"]:
        raise ValueError("Outcome differs from recomputed results")
    print("Verified", out, doc["scores_sha256"])
    return doc


def main():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "run", "verify"])
    parser.add_argument("identifier", choices=EXPERIMENTS)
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
