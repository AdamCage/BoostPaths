"""Build the experimental LightGBM locally. Never replaces the installed wheel."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess as sp
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TAR = "lightgbm-4.7.0.tar.gz"
URL = "https://files.pythonhosted.org/packages/63/8e/4db5e29290d7e619c307fdb8dab0a0514090af2ce3ec483050e024ec6126/" + TAR
SHA = "f8e20f682c9aabd000bcf4a7ed8aa6f473c1adfecccae34ec24e823d156f4af0"
PATCH = ROOT / "native/lightgbm-4.7.0.patch"


def cmake():
    path = shutil.which("cmake")
    if path:
        return path
    if sys.platform == "win32":
        under = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio"
        found = sorted(under.glob("2022/*/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"))
        if found:
            return str(found[0])
    raise RuntimeError("CMake required")


def build(stock, jobs):
    OUT.mkdir(exist_ok=True)
    path = OUT / TAR
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Incorrect source digest for {path}")
    target = OUT / ("lgb-stock" if stock else "lgb-path")
    target.mkdir(exist_ok=True)
    with tarfile.open(path) as src:
        src.extractall(target, filter="data")
    source = target / "lightgbm-4.7.0"
    if not stock:
        # The source release contains mixed line endings. Only normalize patched files.
        for line in PATCH.read_text(encoding="utf-8").splitlines():
            if line.startswith("--- a/"):
                p = source / line[6:]
                p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        sp.run(["git", "apply", "--whitespace=nowarn", "--directory=" +
                source.relative_to(ROOT).as_posix(), str(PATCH)], check=True, cwd=ROOT)
    gen = ["-G", "Visual Studio 17 2022", "-A", "x64"] if sys.platform == "win32" else []
    tool, b = cmake(), target / "build"
    sp.run([tool, "-S", source, "-B", b, *gen, "-DBUILD_CLI=OFF",
            "-DCMAKE_BUILD_TYPE=Release"], check=True)
    sp.run([tool, "--build", b, "--target", "_lightgbm", "--config", "Release",
            "--parallel", str(jobs)], check=True)
    name = {"Windows": "lib_lightgbm.dll", "Darwin": "lib_lightgbm.dylib"}.get(platform.system(), "lib_lightgbm.so")
    candidates = [p for p in (source / "Release" / name, source / name, b / "Release" / name) if p.is_file()]
    lib = target / "lightgbm/lib"
    shutil.copytree(source / "lightgbm", target / "lightgbm", dirs_exist_ok=True)
    lib.mkdir(exist_ok=True)
    shutil.copyfile(candidates[0], lib / name)
    code = ("import lightgbm as l; assert l.__version__=='4.7.0'; "
            "abi=getattr(l.basic._LIB,'LGBM_BoostPathsABI',None); "
            f"assert (abi is None) == {stock}; assert not abi or abi()==1; print(l.basic._LIB._name)")
    sp.run([sys.executable, "-c", code], check=True, cwd=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", action="store_true", help="Build unmodified control with the same compiler")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    build(args.stock, args.jobs)
