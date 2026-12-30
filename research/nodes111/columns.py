"""Canonicalize presentation order after a clean 111 build, preserving every field."""
import argparse
import csv
from io import StringIO
import json

from . import run


def rows(blob):
    return list(csv.DictReader(StringIO(blob.decode("utf-8"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    protocol, stamp = run.locked(False)
    ref = run.reference(protocol)
    base = run.OUT
    file = base/"checksums.json"
    original = json.loads(file.read_bytes())
    if original != run.checksums():
        raise ValueError("Unexpected change to the original build")
    saved = list(map(json.loads, (base/"runs.jsonl").read_bytes().splitlines()))
    run.audit(saved, protocol, ref, stamp)
    updates = {}
    for name, table in run.summarize(saved, ref).items():
        old = (base/(name+".csv")).read_bytes()
        new = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if old != new:
            if name not in ("nodes","explanations") or rows(old) != rows(new):
                raise ValueError(f"Unexpected change in {name}")
            updates[name] = new
            print(name, "column order only", len(rows(new)), "identical records")
    if args.apply and updates:
        record = dict(original=original, columns={name:list(rows((base/(name+".csv")).read_bytes())[0])
                                                  for name in updates})
        with (base/"column_order.json").open("xb") as fp:
            fp.write(run.encode(record))
        for name, blob in updates.items():
            (base/(name+".csv")).write_bytes(blob)
        file.write_bytes(run.encode(run.checksums()))


if __name__ == "__main__":
    main()
