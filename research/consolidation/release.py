"""Package the verified Git blobs. Never include a local model, cache or working draft."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .distribution import WHEEL, DIST, verify_wheel
from .engine import ROOT, OUT, HERE, sha, read_json
from .verify import MANIFEST, checksums


def archive(tag, revision):
    checksums()
    verify_wheel()
    recorded=read_json(MANIFEST)["sha256"]
    index=dict(recorded)
    index[MANIFEST.relative_to(ROOT).as_posix()]=sha(MANIFEST)
    name=f"BoostPaths-{tag}-266"
    dest=DIST/(name+".zip")
    process=subprocess.Popen(["git","cat-file","--batch"],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=7) as z:
            for rel,expected in sorted(index.items()):
                process.stdin.write(f"{revision}:{rel}\n".encode())
                process.stdin.flush()
                fields=process.stdout.readline().split()
                if len(fields)!=3 or fields[1]!=b"blob":
                    raise ValueError(f"Missing material {rel}")
                data=process.stdout.read(int(fields[2]))
                if process.stdout.read(1)!=b"\n" or hashlib.sha256(data).hexdigest()!=expected:
                    raise ValueError(f"Staged file differs from verification {rel}")
                zi=ZipInfo(f"{name}/{rel}",date_time=(2027,1,1,0,0,0))
                zi.external_attr=0o100644<<16
                z.writestr(zi,data,compress_type=ZIP_DEFLATED,compresslevel=7)
    finally:
        process.stdin.close()
        process.wait()
    with ZipFile(dest) as z:
        if len(z.infolist())!=len(index) or z.testzip() is not None:
            raise ValueError("Invalid archive")
    assets=[dest,WHEEL,OUT/"REPORT.html",HERE/"EXECUTIVE_SUMMARY.md",HERE/"BENCHMARK.md",
            HERE/"MODEL_CARD.md",HERE/"ABLATIONS.md",OUT/"TABLES.md",ROOT/"research/266.md"]
    sums=DIST/"SHA256SUMS.txt"
    sums.write_text("".join(f"{sha(p)}  {p.name}\n" for p in assets),encoding="utf-8",newline="\n")
    for p in [*assets,sums]:
        print(p.name,p.stat().st_size,sha(p))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--revision",default="HEAD")
    args=p.parse_args()
    archive(args.tag,args.revision)
