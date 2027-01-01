"""Local end-to-end fixture, including a real pause, a replay and the installed API."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .distribution import files, location, python, verify_wheel
from .inventory import ROOT, HERE
from .engine import OUT, save, sha


def run(*,record=False):
    with tempfile.TemporaryDirectory(prefix="boostpaths-smoke-") as folder:
        root=Path(folder)
        for f in files()+["env/regularization/uv.lock"]:
            (root/f).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/f,root/f)
        package=root/"research/consolidation"
        package.mkdir(exist_ok=True,parents=True)
        for f in HERE.iterdir():
            if f.suffix in (".py",".json",".yaml",".md"):
                shutil.copyfile(f,package/f.name)
        summary=root/"results/consolidation/c01"
        summary.mkdir(exist_ok=True,parents=True)
        env={k:v for k,v in os.environ.items() if k.upper()!="PYTHONPATH"}
        env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1",OMP_NUM_THREADS="1")
        def command(*args):
            subprocess.run([sys.executable,"-B","-u",*args],cwd=root,env=env,check=True)
        def engine(*args):
            command("-m","research.consolidation.engine","smoke",*args)
        engine("freeze")
        engine("full","--workers","1","--take","2")
        jobs=root/"outputs/consolidation/c01/roles2/jobs/smoke"
        receipts={f:sha(f) for f in jobs.glob("*/receipt.json")}
        if len(receipts)!=2:
            raise RuntimeError("The interrupted run needs exactly two receipts")
        engine("full","--workers","1")
        if any(sha(p)!=v for p,v in receipts.items()) or len(list(jobs.glob("*/receipt.json")))!=6:
            raise RuntimeError("Incorrect resumption")
        engine("close")
        command("-m","research.consolidation.score","smoke")
        command("-m","research.consolidation.verify_stats","smoke")
        engine("replay","--workers","1")
        api_python = sys.executable
        if record:
            verify_wheel()
            api_python = python(location(), "clean")
        for stage in ("fit","read"):
            subprocess.run([api_python,"-I",str(package/"example.py"),stage],cwd=root,env=env,check=True)
        result=dict(before=2,after=6,unchanged=True,verified=True,replay=True,
                    api=json.loads((root/"verified.json").read_bytes()))
        if record:
            save(OUT/"smoke_e2e.json",result)
        print(result)


if __name__=="__main__":
    run(record="--record" in sys.argv)
