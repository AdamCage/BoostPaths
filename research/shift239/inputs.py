"""Check the four registered OpenML files, optionally retrieving missing inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from research.shift239.panel import SOURCES, ROOT


URLS = {
    "jannis": "https://openml.org/data/v1/download/22103065/jannis.arff",
    "jannis_splits": "https://openml.org/api_splits/get/362456/Task_362456_splits.arff",
    "fires": "https://openml.org/data/v1/download/22125748/CanadaFiresD.arff",
    "trees": "https://openml.org/data/v1/download/22125749/aztrees3.arff",
}


def check_inputs(root: Path, download=False):
    for name, (path, expected) in SOURCES.items():
        dest = root / path
        if not dest.exists() and download:
            with urlopen(URLS[name], timeout=120) as response:
                body = response.read(64*1024*1024)
            if sha256(body).hexdigest() != expected:
                raise ValueError(f"{name} download changed. No file written.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(body)
        if sha256(dest.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} cache mismatch at {path}. Existing file preserved.")
        print(name, expected, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true", help="Fetch missing files from OpenML")
    check_inputs(ROOT, cli.parse_args().download)
