"""Resume individual openwide tasks during data preparation. Final pass rebuilds all rows."""

import argparse
import hashlib
import json

import budget65 as budget
import panel65
from inputs65 import OUT, jobs


def fingerprints(tables):
    dest = OUT / "batches"
    dest.mkdir(exist_ok=True, parents=True)
    for name, x, y in tables:
        checksum = hashlib.sha256(
            x.astype("<f8").tobytes() + y.astype("i1").tobytes()
        ).hexdigest()
        path = dest / (name + ".json")
        actual = {"task": name, "n": len(y), "p": x.shape[1], "sha256": checksum}
        if path.exists():
            assert json.loads(path.read_text(encoding="utf-8")) == actual
        else:
            path.write_text(json.dumps(actual, indent=2), encoding="utf-8")


def run(names, workers):
    tables = panel65.panels(names=names if names else None)
    if names:
        assert set(names) == {t[0] for t in tables}
    fingerprints(tables)
    # Limit only acquisition, keep the exact final split and seed generator.
    original = panel65.panels
    try:
        panel65.panels = lambda: tables
        todo = list(jobs(*budget.profile("openwide")[1:]))
    finally:
        panel65.panels = original
    if names:
        # Keep the interim CSV in outputs. The final pass uses all accepted tables.
        stage = OUT / "batches" / names[0]
        stage.mkdir(exist_ok=True, parents=True)
        original_here = budget.HERE
        original_signature = budget.signature
        frozen = original_signature("openwide")
        try:
            budget.HERE = stage
            budget.signature = lambda tag: frozen
            budget.main(todo, workers, "openwide")
        finally:
            budget.HERE = original_here
            budget.signature = original_signature
    else:
        budget.main(todo, workers, "openwide")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    run(args.tasks, args.workers)
