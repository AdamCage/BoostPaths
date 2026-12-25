"""Verify experimental inputs and outputs without loading credit records or native code."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from importlib.metadata import version


def digest(path):
    data = Path(path).read_bytes()
    if Path(path).suffix not in (".csv", ".gz", ".png", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def seal(stage, folder, extra, artifacts):
    modules = ["engines", "penalty_engines", "penalty_verify", "temporal_core", "temporal_metrics", *extra]
    sources = [f"src/boostpaths/{m}.py" for m in modules] + [
        "native/build.py", "native/lightgbm-4.7.0.patch", "env/regularization/uv.lock",
        "research/penalty-engines.md", f"research/protocols/{stage:03}.md"]
    if stage == 53:
        sources.extend(["research/protocols/052.md", "research/penalty-data.md"])
    manifest = dict(stage=stage, python=platform.python_version(), system=platform.system(),
                    versions={p: version(p) for p in ("numpy", "scipy", "lightgbm", "xgboost",
                                                       "catboost", "scikit-learn", "threadpoolctl")},
                    inputs={p: digest(p) for p in sources},
                    artifacts={p: digest(folder / p) for p in artifacts})
    (folder / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())


def verify(stage, folder=None):
    folder = folder or Path(f"results/{stage:03}")
    m = json.loads((folder / "manifest.json").read_bytes())
    if m["stage"] != stage:
        raise ValueError("Wrong stage")
    for root, group in [(Path.cwd(), "inputs"), (folder, "artifacts")]:
        for filename, sha in m[group].items():
            if digest(root / filename) != sha:
                raise ValueError(f"{filename} mismatch")
    print(stage, len(m["inputs"]), "inputs,", len(m["artifacts"]), "artifacts verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=int, nargs="+")
    for stage in parser.parse_args().stages:
        verify(stage)
