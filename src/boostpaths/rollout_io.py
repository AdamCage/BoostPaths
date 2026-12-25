"""Protocol snapshots and exact replay for the two historical rollout experiments."""
import argparse
import csv
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import platform

import numpy as np

from .cli import dump, now, sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(identifier):
    path = Path("experiments") / f"{identifier}.json"
    cfg = read(path)
    if cfg["id"] != identifier:
        raise ValueError("Wrong protocol")
    names = ["worlds", "paths", "features", "engines", "exposure", "cli", "rollout",
             "rollout_io", "historical_transfer" if identifier == "018" else "historical_budget"]
    files = [path, Path(cfg["protocol"]), Path("research/worlds.md"), Path("research/engines.md"),
             Path("research/features.md"), Path("pyproject.toml"),
             Path("env/transfer/pyproject.toml"), Path("env/transfer/uv.lock"),
             *(Path("src/boostpaths") / f"{name}.py" for name in names)]
    if identifier == "019":
        files.extend([Path("experiments/018.json"), Path("research/protocols/018.md")])
        cfg = {**read(files[-2]), **cfg}
    hashes = {p.as_posix(): sha(p) for p in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return cfg, dict(inputs=hashes, protocol_sha256=digest)


def summaries(cfg, rows, axes, methods, comparisons):
    """The bootstrap draws complete histories shared by engines and all conditions."""
    n = cfg["replicates"]
    groups = {}
    for r in rows:
        key = "_".join(str(r[a]) for a in axes)
        pair = r["replicate"], r["algorithm"]
        entries = groups.setdefault(key, {})
        if pair in entries:
            raise ValueError("Duplicate comparison")
        entries[pair] = [r[m] / r["k"] for m in methods]
    draws = np.random.default_rng([cfg["seed"], 999]).integers(
        n, size=(cfg["bootstrap_resamples"], n))
    summary = {}
    for key, entries in groups.items():
        data = np.array([[entries[rep, alg] for alg in cfg["algorithms"]] for rep in range(n)])
        if len(entries) != n * len(cfg["algorithms"]):
            raise ValueError("Unexpected history")
        by_alg = {a: dict(zip(methods, rates, strict=True))
                  for a, rates in zip(cfg["algorithms"], data.mean(axis=0), strict=True)}
        contrasts = {}
        for first, second in comparisons:
            diff = (data[:, :, methods.index(first)] - data[:, :, methods.index(second)]).mean(axis=1)
            lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            contrasts[f"{first}_{second}"] = dict(mean=diff.mean(), low=lo, high=hi,
                                                   positive=int((diff > 1e-14).sum()),
                                                   negative=int((diff < -1e-14).sum()))
        summary[key] = dict(recall=dict(zip(methods, data.mean(axis=(0, 1)), strict=True)),
                            by_algorithm=by_alg, contrasts=contrasts)
    return summary


def payloads(tables, arrays):
    for name, rows in tables.items():
        buffer = StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        yield name + ".csv", buffer.getvalue().encode("utf-8")
    for name, data in arrays.items():
        buffer = BytesIO()
        np.savez_compressed(buffer, **data)
        yield name + ".npz", buffer.getvalue()


def run(identifier, calculate, action, out, jobs):
    cfg, basis = snapshot(identifier)
    lock = out / "protocol.lock.json"
    if action == "freeze":
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Choose an empty directory")
        dump(lock, dict(frozen_utc=now(), **basis))
        print("Frozen", basis["protocol_sha256"])
        return
    frozen = read(lock)
    if any(frozen[k] != v for k, v in basis.items()):
        raise ValueError("Frozen protocol differs")
    if action == "run" and any(p != lock for p in out.iterdir()):
        raise ValueError("Use a fresh frozen directory")
    if action not in ("run", "verify"):
        raise ValueError("Unknown action")
    started = now()
    tables, arrays, primary, summary = calculate(cfg, jobs)
    if snapshot(identifier)[1] != basis:
        raise ValueError("Protocol changed during the experiment")
    hashes = {}
    for name, data in payloads(tables, arrays):
        p = out / name
        if action == "run":
            p.write_bytes(data)
        elif p.read_bytes() != data:
            raise ValueError(f"{name} differs from refits")
        hashes[name] = sha(p)
    contents = dict(id=identifier, protocol_sha256=basis["protocol_sha256"],
                    protocol_lock_sha256=sha(lock), files=hashes, primary=primary, outcome=summary)
    manifest = out / "manifest.json"
    if action == "run":
        dump(manifest, dict(started_utc=started, finished_utc=now(), jobs=jobs,
                            python=platform.python_version(), **contents))
    else:
        saved = read(manifest)
        if any(saved[k] != v for k, v in contents.items()):
            raise ValueError("Numerical comparison differs")
    print(action, primary)


def main(identifier, calculate):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=f"Historical transfer study {identifier}")
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results") / identifier)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(identifier, calculate, args.action, args.out, args.jobs)
