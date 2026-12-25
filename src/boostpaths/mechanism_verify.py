"""055. Hashes of the design, independent replay and path summaries."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from . import trace_study, stump_study, trace_costs

ROOT = Path("results/055")
FILES = (
    *trace_study.FILES,
    "stumps.csv",
    "matched.csv",
    "interventions.csv",
    "delays.csv",
    "paths.jsonl.gz",
    "mechanism.png",
    "costs.csv",
)
SOURCES = (
    "research/protocols/055.md",
    "env/regularization/uv.lock",
    "native/build.py",
    "native/lightgbm-4.7.0.patch",
    "native/trace.patch",
    "native/trace.hpp",
    "native/trace_build.py",
    "research/figure_055.py",
    *(
        f"src/boostpaths/{m}.py"
        for m in (
            "trace_capture",
            "trace_oracle",
            "trace_decisions",
            "trace_study",
            "trace_costs",
            "stump_control",
            "mechanism_design",
            "stump_study",
            "mechanism_verify",
        )
    ),
)


def digest(p):
    data = p.read_bytes()
    if p.suffix in (".py", ".hpp", ".md", ".patch", ".lock"):
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def hashes(out):
    return dict(
        stage=55,
        inputs={name: digest(Path(name)) for name in SOURCES},
        artifacts={name: digest(out / name) for name in FILES},
    )


def verify(out, seal=False):
    data = hashes(out)
    path = out / "manifest.json"
    if not seal:
        saved = json.loads(path.read_bytes())
        if any(saved[k] != v for k, v in data.items()):
            raise ValueError("055 manifest mismatch")
    trace_study.verify(out)
    stump_study.verify(out)
    if (out/"costs.csv").read_bytes() != trace_costs.table(out):
        raise ValueError("Cost decomposition mismatch")
    if seal:
        from .trace_capture import has_trace
        import lightgbm

        if not has_trace():
            raise ValueError("Missing trace ABI")
        data["environment"] = dict(
            python=platform.python_version(),
            system=platform.system(),
            versions={k: version(k) for k in ("numpy", "scipy", "lightgbm", "matplotlib")},
            binary=digest(Path(lightgbm.basic._LIB._name)),
        )
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("055 verified", len(SOURCES), "inputs", len(FILES), "artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    verify(args.out, args.seal)
