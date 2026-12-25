"""Portable SHA-256 check for the published archives, independent of the fitting OS."""
from hashlib import sha256
from pathlib import Path
import argparse
import json


def verify(stage, root=Path(".")):
    folder = root / "results" / f"{stage:03}"
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if manifest["stage"] != stage or not manifest["files"] or not manifest["inputs"]:
        raise ValueError(f"Bad manifest {stage}")
    docs = [manifest]
    if stage in (44,45,47,48,50):
        docs.append(json.loads((folder/"freeze.json").read_bytes()))
    for doc in docs:
        for field, where in [("inputs",root), ("files",folder)]:
            for name, digest in doc[field].items():
                # Keep the original Windows metadata byte-for-byte intact.
                file = where / name.replace("\\", "/")
                if not file.resolve().is_relative_to(where.resolve()):
                    raise ValueError("Unexpected path")
                data = file.read_bytes()
                if file.suffix in (".py", ".md", ".lock", ".toml"):
                    data = data.replace(b"\r\n", b"\n")
                if sha256(data).hexdigest()!=digest:
                    raise ValueError(f"SHA-256 mismatch: {file}")
    print(stage, len(manifest["inputs"]), "inputs,", len(manifest["files"]),
          "artifacts,", len(docs)-1, "pre-outcome ledgers verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stages", nargs="+", type=int)
    for stage in cli.parse_args().stages:
        verify(stage)
