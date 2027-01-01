"""Build from an explicit source allow-list and exercise the wheel outside the checkout."""
from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZipFile

from .engine import HERE, BASE, OUT, ROOT, LOCAL, fingerprint, save, sha, read_json
from .registry import read_csv

DIST = LOCAL.parent / "dist"
POINTER = LOCAL.parent / "installation.json"
PROJECT = ROOT / "pyproject.toml"
M = tomllib.loads(PROJECT.read_text(encoding="utf-8"))["project"]
VERSION = M["version"]
WHEEL = DIST / f"boostpaths-{VERSION}-py3-none-any.whl"
ENV = {k:v for k,v in os.environ.items() if k.upper() not in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV")}
ENV.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", SOURCE_DATE_EPOCH="1798761600")


def run(args, cwd=ROOT, capture=False):
    p = subprocess.run(list(map(str,args)), cwd=cwd, env=ENV, check=True,
                       capture_output=capture, text=True, encoding="utf-8")
    return p.stdout if capture else None


def files():
    base = [r["path"] for r in read_csv(OUT/"tree.csv") if r["path"].startswith("src/boostpaths/")]
    current = [p.relative_to(ROOT).as_posix() for p in (ROOT/"src/boostpaths/consolidated").rglob("*.py")]
    paths = sorted(set(base+current))
    if any("branch_paths" in s or not s.endswith(".py") for s in paths):
        raise ValueError("Unexpected source")
    return ["pyproject.toml"] + paths


@lru_cache(maxsize=1)
def source_blobs():
    return {r["path"]:r["git_blob"] for r in read_csv(OUT/"tree.csv")}


def contents(f):
    """Use the exact base blob even on an earlier checkout made with autocrlf."""
    data=(ROOT/f).read_bytes()
    if f.startswith("src/boostpaths/") and f in source_blobs() and f!="src/boostpaths/__init__.py":
        for b in (data, data.replace(b"\r\n",b"\n")):
            if hashlib.sha1(f"blob {len(b)}\0".encode()+b,usedforsecurity=False).hexdigest()==source_blobs()[f]:
                return b
        raise ValueError("Historical source differs from the snapshot "+f)
    return data


def content_digest(f):
    return hashlib.sha256(contents(f)).hexdigest()


def inputs():
    return {f:content_digest(f) for f in files()}


def build():
    if not (OUT/"S/decision.json").exists():
        raise ValueError("Select the fixed procedure before building the deliverable")
    from boostpaths import BoostPathsClassifier
    method=read_json(OUT/"S/decision.json")["winner"]
    role="C" if method==read_json(OUT/"D/C.json")["budget"] else "U"
    if method!=BoostPathsClassifier.procedure or inputs()!=read_json(OUT/(role+".parity.json"))["code"]:
        raise ValueError("Winner or verified implementation changed")
    run(["uv","lock","--check"])
    DIST.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for f in files():
            (work/f).parent.mkdir(exist_ok=True,parents=True)
            (work/f).write_bytes(contents(f))
        run(["uv","build","--wheel","--out-dir",work/"dist"],work)
        wheel = work/"dist"/WHEEL.name
        with ZipFile(wheel) as z:
            code = {p for p in z.namelist() if p.endswith(".py")}
            if code != {s[4:] for s in files() if s.startswith("src/")}:
                raise ValueError("Inconsistent wheel")
            for p in code:
                if z.read(p) != contents("src/"+p):
                    raise ValueError("Changed source "+p)
        if WHEEL.exists() and sha(wheel) != sha(WHEEL):
            raise ValueError("Rebuilt wheel differs from the original")
        if not WHEEL.exists():
            shutil.copyfile(wheel,WHEEL)
    save(OUT/"wheel.json", dict(name=WHEEL.name, version=VERSION, sha256=sha(WHEEL),
         files=inputs(), lock=sha(ROOT/"uv.lock"), base=BASE, selection=sha(OUT/"S/decision.json"),
         uv=run(["uv","--version"],capture=True).strip(), epoch=int(ENV["SOURCE_DATE_EPOCH"])))
    print(WHEEL,sha(WHEEL))


def location():
    p = Path(read_json(POINTER)["path"])
    if p.resolve().is_relative_to(ROOT) or not p.name.startswith("boostpaths-c01-"):
        raise ValueError("Expected external test environment")
    return p


def python(work,kind):
    return work/kind/("Scripts/python.exe" if os.name=="nt" else "bin/python")


def prepare():
    if not POINTER.exists():
        save(POINTER,dict(path=tempfile.mkdtemp(prefix="boostpaths-c01-")))
    work = location()
    work.mkdir(exist_ok=True)
    print(work)
    for kind in ("clean","test"):
        target = python(work,kind)
        if not target.is_file():
            run(["uv","venv","--python",sys.executable,work/kind],work)
        req = work/(kind+".txt")
        source = ROOT if kind=="clean" else ROOT/"env/regularization"
        run(["uv","export","--frozen","--no-dev","--no-emit-project","--no-emit-package",
             "boostpaths","--no-header","--no-annotate","--output-file",req],source)
        if "editable" in req.read_text(encoding="utf-8").lower():
            raise ValueError("Unexpected editable dependency")
        run(["uv","pip","install","--python",target,"--require-hashes","-r",req],work)


def verify_wheel():
    record=read_json(OUT/"wheel.json")
    if (sha(WHEEL)!=record["sha256"] or inputs()!=record["files"]
            or sha(ROOT/"uv.lock")!=record["lock"] or record["selection"]!=sha(OUT/"S/decision.json")):
        raise ValueError("Changed release inputs")
    return record


def install():
    work = location()
    verify_wheel()
    for kind in ("clean","test"):
        target = python(work,kind)
        run(["uv","pip","install","--no-deps","--reinstall","--python",target,WHEEL],work)
        run(["uv","pip","check","--python",target],work)
        run([target,"-I","-c","import boostpaths, sys, pathlib; assert pathlib.Path(boostpaths.__file__).resolve().is_relative_to(sys.prefix)"],work)
        installed = json.loads(run(["uv","pip","list","--python",target,"--format","json"],work,True))
        versions = {r["name"]:r["version"] for r in installed}
        if versions.get("boostpaths") != VERSION or kind=="clean" and {"lightgbm","xgboost"}.intersection(versions):
            raise ValueError("Unexpected installation")
        save(OUT/(kind+"_environment.json"),versions)
    cli=python(work,"clean").parent/("boostpaths.exe" if os.name=="nt" else "boostpaths")
    help_text=run([cli,"--help"],work,True)
    if "usage:" not in help_text:
        raise ValueError("Missing historical CLI")
    print(help_text.splitlines()[0])


def exercise():
    work = location()
    verify_wheel()
    py = python(work,"clean")
    demo = work/"example.py"
    shutil.copyfile(HERE/"example.py",demo)
    run([py,"-I",demo,"fit"],work)
    run([py,"-I",demo,"read"],work)
    save(OUT/"installed.json", read_json(work/"verified.json"))


def external(*args):
    """Run the experiment with the non-editable test venv. No checkout package imports."""
    work = location()
    verify_wheel()
    run([python(work,"test"),"-B","-u","-m","research.consolidation.finalists","H",*args])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step", choices=("prepare","build","install","exercise","verify","external"))
    a,args=p.parse_known_args()
    if a.step=="external":
        external(*args)
    else:
        dict(prepare=prepare,build=build,install=install,exercise=exercise,verify=verify_wheel)[a.step]()
