"""Measure only the new decision on the synthetic proposals from 234."""
import json
from pathlib import Path
import sys
import numpy as np
from boostpaths.conditional_paths.model import confirm
from boostpaths.collision_paths.screen import discover
from boostpaths.scale_paths.trajectory import prepare
from research.collision234 import run as source

OUT = Path("results/235/screens.jsonl")


def replay():
    for line in (source.OUT/"runs.jsonl").read_bytes().splitlines():
        item = json.loads(line)
        if item["model"]!="fold":
            continue
        case,seed = item["case"],item["seed"]
        data,cols,f = source.sample(case,seed)
        if item["data"]!=source.source.digest(*data,f) or item["cols"]!=cols.tolist():
            raise ValueError("Synthetic input mismatch")
        x,y = data[:2]
        for phase,rows in (("inner",data[4]),("full",np.arange(len(x)))):
            enc = prepare(x[rows],96)
            labels = y[rows]
            _,_,test = discover(enc[0],enc[2],labels,seed+3)
            if test!=item["trace"][phase]["screen"]:
                raise ValueError((case,seed,phase,"Changed screen"))
            yield dict(case=case,seed=seed,phase=phase,**confirm(enc,labels,seed+3,test))


if __name__=="__main__":
    if len(sys.argv)!=1:
        raise ValueError("No arguments expected")
    payload = b"".join(source.source.encode(item) for item in replay())
    if not OUT.exists():
        with OUT.open("xb") as file:
            file.write(payload)
    if OUT.read_bytes()!=payload:
        raise ValueError("Different confirmation records")
    print("235 replicated 160 synthetic phase decisions")
