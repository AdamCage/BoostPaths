"""Verify the finite registered list, allowing later unrelated modules in src/boostpaths."""
import json
from . import run as seal


def verify():
    cfg = json.loads((seal.OUT/"protocol.json").read_bytes())
    if (cfg["candidate"]!=seal.candidate(0).get_params() or
        cfg["seeds"]!=list(seal.SEEDS) or cfg["libraries"]!=list(seal.LIBS) or
        cfg["order"]!=list(seal.GROUPS) or cfg["env"]!=seal.old.verify()["env"]):
        raise ValueError("201 configuration")
    for p,digest in cfg["files"].items():
        if digest!=seal.source.hash_file(p):
            raise ValueError("201 changed "+p)
    return cfg
