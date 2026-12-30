"""Build the interaction-forest comparison without installing R or touching system paths."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import argparse
import io
import os
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/"outputs/common250/native"
NAME = "diversityForest_0.6.0.tar.gz"
SOURCE = "https://cran.r-project.org/src/contrib/Archive/diversityForest/"+NAME
DIGEST = "b00d9adfa3d0dd01ef8613122983c1755a924416dc13ad05e0f4455982820c64"
ARCHIVE = BASE/NAME
DLL = BASE/("interaction.dll" if os.name=="nt" else "interaction.so")
FILES = ("Forest","ForestProbability","Tree","TreeProbability","Data","DataFloat",
         "DataChar","utility","Hungarian")


def read_archive(fetch=False):
    if not ARCHIVE.exists() and fetch:
        with urlopen(SOURCE,timeout=120) as stream:
            blob = stream.read(1024*1024)
        if sha256(blob).hexdigest()!=DIGEST:
            raise ValueError("Unexpected upstream download")
        BASE.mkdir(exist_ok=True,parents=True)
        with ARCHIVE.open("xb") as f:
            f.write(blob)
    blob = ARCHIVE.read_bytes()
    if sha256(blob).hexdigest()!=DIGEST:
        raise ValueError("Wrong upstream SHA-256")
    return blob


def sources(dest,blob):
    # No R build scripts. Preserve every algorithm and upstream copyright.
    with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
        for stem in (*FILES,"globals","DataDouble"):
            for ext in ((".cpp",".h") if stem in FILES else (".h",)):
                name = stem+ext
                code = archive.extractfile("diversityForest/src/"+name).read().decode("utf-8")
                code = code.replace("#include <Rcpp.h>",
                    "#include <cmath>\n#include <limits>\n#include <fstream>\n#include <cstdint>")
                (dest/name).write_text(code,encoding="utf-8",newline="\n")
    shutil.copyfile(HERE/"forest.cpp",dest/"interface.cpp")


def build(blob):
    with tempfile.TemporaryDirectory(dir=BASE,prefix="core-") as work:
        dest = Path(work)
        sources(dest,blob)
        files = [s+".cpp" for s in (*FILES,"interface")]
        if os.name=="nt":
            opts = ["/nologo","/O2","/EHsc","/utf-8","/std:c++17","/MP6","/LD",
                    "/D_CRT_SECURE_NO_WARNINGS",*files,"/link","/Brepro","/OUT:"+DLL.name]
            if shutil.which("cl.exe"):
                cmd = ["cl.exe",*opts]
            else:
                script = """
$ErrorActionPreference='Stop'
$tool=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs=& $tool -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if(!$vs){throw 'Visual Studio C++ x64 compiler required'}
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
& cl.exe """+" ".join(opts)+"\nexit $LASTEXITCODE"
                cmd = ["pwsh","-NoProfile","-NonInteractive","-Command",script]
        else:
            cmd = ["c++","-std=c++17","-O3","-shared","-fPIC","-pthread",*files,"-o",DLL.name]
        subprocess.run(cmd,cwd=dest,check=True)
        os.replace(dest/DLL.name,DLL)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    data = read_archive(args.fetch)
    print("Source",DIGEST)
    if args.build:
        build(data)
    if DLL.exists():
        print(DLL.name,sha256(DLL.read_bytes()).hexdigest())
