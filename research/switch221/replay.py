"""Reproduce the *serialized* records of studies 221-223.

The frozen runner serializes Python tuples as arrays when building the
archive but compares its in-memory tuples to decoded lists on replay. The
adapter applies the exact same encoder before comparison. No field or
floating-point value is rounded and no archived output is written.
"""
import argparse
from importlib import import_module
import json
import sys


MODULES = {221:"switch221",222:"switch222",223:"reuse223"}


def study(n):
    return import_module("research."+MODULES[n]+".run")


def encoded(item):
    n,job = item
    module = study(n)
    return json.loads(module.source.encode(module.fit(job)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number",type=int,choices=list(MODULES))
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    module = study(args.number)
    jobs = module.jobs()
    def grouped():
        return [(args.number,k) for k in jobs]
    sys.argv[1:] = ["--replay","--workers",str(args.workers)]
    module.source.run(module.OUT,module.signature,grouped,encoded,module.tables)


if __name__=="__main__":
    main()
