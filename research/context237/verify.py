"""Standard-library audit for the asymmetric context trees."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.joint115.verify import RESULTS, require
from research.context237.check import check_runs

MANIFEST = RESULTS/"237/manifest.json"
STAMP = "e0cf6690b85662a25656b7cb75df924b91ac08211bdc9f125596d2de3d0d6515"


def hashes():
    paths = {RESULTS/"236/manifest.json",ROOT/"research/237.md"}
    paths.update((ROOT/"src/boostpaths/context_paths").glob("*.py"))
    paths.update((ROOT/"tests").glob("test_*237*.py"))
    paths.update(p for p in (ROOT/"research/context237").iterdir()
                 if p.is_file() and p.suffix in (".py",".md",".html"))
    paths.update(p for p in MANIFEST.parent.iterdir() if p.is_file() and p!=MANIFEST)
    out = {}
    for p in sorted(paths):
        b = p.read_bytes()
        if p.suffix in (".md",".py",".jsonl",".html"):
            b = b.replace(b"\r\n",b"\n")
        out[p.relative_to(ROOT).as_posix()] = sha256(b).hexdigest()
    return out


def check_example():
    from math import comb, fsum, isfinite
    data = json.loads((MANIFEST.parent/"example.json").read_bytes())
    vals, phi = data["step"], data["phi"]
    require(data["fields"]==[[0,1,2,4,5,6],[0,1,2,3,4,6]], "example supports")
    require(len(vals)==len(phi)==256 and all(isfinite(x) for x in vals), "example cube")
    error = 0.
    for i, out in enumerate(phi):
        side = int(((i>>7)&1)==((i>>6)&1))
        require(len(out)==8 and all(isfinite(v) for v in out), "example width")
        for j in range(8):
            b = 128>>j
            if j not in data["fields"][side]:
                require(vals[i]==vals[i^b], "inactive field changed output")
            # Reduce to the coalition by bitwise AND with the input row.
            exact = fsum((vals[(s|b)&i]-vals[s&i])/(8*comb(7,s.bit_count()))
                         for s in range(256) if not s&b)
            error = max(error, abs(out[j]-exact))
        require(abs(fsum(out)+vals[0]-vals[i])<1e-12, "example additive sum")
    require(error<1e-12 and phi[255][5]>.06 and vals[255]==vals[251], "example oracle")
    print("237 verified 2048 attributions by enumeration, max error", error)


def verify(seal=False):
    from research.context237.report import render
    sums = hashes()
    require(sha256((MANIFEST.parent/"protocol.json").read_bytes()).hexdigest()==STAMP,"237 launch")
    check_runs()
    check_example()
    require(render()==(MANIFEST.parent/"Context.html").read_bytes(),"237 report")
    if seal:
        with MANIFEST.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(sums,indent=2,sort_keys=True)+"\n")
    require(sums==hashes()==json.loads(MANIFEST.read_bytes()),"237 manifest")
    print("237 verified",len(sums),"file hashes.")


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--seal"]),"237 arguments")
    verify(sys.argv[1:]==["--seal"])
