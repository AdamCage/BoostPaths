"""Build a separate instrumented CPU LightGBM 4.7.0 from the pinned 051 sources."""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess as sp
import sys
import tarfile
import urllib.request
from pathlib import Path

import build as base  # sibling native/build.py from 051, never call its build()


HERE = Path(__file__).resolve().parent
TARGET = base.OUT / "trace-lgb"


def build_trace(jobs):
    TARGET.mkdir(parents=True, exist_ok=True)
    path = base.OUT / base.TAR
    if not path.exists():
        path = TARGET / base.TAR
        if not path.exists():
            urllib.request.urlretrieve(base.URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != base.SHA:
        raise ValueError(f"Incorrect source digest for {path}")
    with tarfile.open(path) as src:
        src.extractall(TARGET, filter="data")
    source = TARGET / "lightgbm-4.7.0"
    for patch in (base.PATCH, HERE / "trace.patch"):
        for line in patch.read_text(encoding="utf-8").splitlines():
            if line.startswith("--- a/"):
                p = source / line[6:]
                p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        sp.run(["git", "apply", "--whitespace=nowarn", "--directory=" +
                source.relative_to(base.ROOT).as_posix(), str(patch)], check=True, cwd=base.ROOT)
    shutil.copyfile(HERE / "trace.hpp", source / "include/LightGBM/boostpaths_trace.hpp")
    gen = ["-G", "Visual Studio 17 2022", "-A", "x64"] if sys.platform == "win32" else []
    tool, b = base.cmake(), TARGET / "build"
    sp.run([tool, "-S", source, "-B", b, *gen, "-DBUILD_CLI=OFF",
            "-DCMAKE_BUILD_TYPE=Release"], check=True)
    sp.run([tool, "--build", b, "--target", "_lightgbm", "--config", "Release",
            "--parallel", str(jobs)], check=True)
    name = {"Windows": "lib_lightgbm.dll", "Darwin": "lib_lightgbm.dylib"}.get(platform.system(), "lib_lightgbm.so")
    binary = next(p for p in (source / "Release" / name, source / name, b / "Release" / name) if p.is_file())
    shutil.copytree(source / "lightgbm", TARGET / "lightgbm", dirs_exist_ok=True)
    lib = TARGET / "lightgbm/lib"
    lib.mkdir(exist_ok=True)
    shutil.copyfile(binary, lib / name)
    code = ("import lightgbm as l; assert l.__version__=='4.7.0'; "
            "assert l.basic._LIB.LGBM_BoostPathsABI()==1; "
            "assert l.basic._LIB.LGBM_BoostPathsTraceABI()==1; print(l.basic._LIB._name)")
    sp.run([sys.executable, "-c", code], check=True, cwd=TARGET, env=dict(os.environ, PYTHONPATH=str(TARGET)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=4)
    build_trace(cli.parse_args().jobs)
