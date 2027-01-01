"""Offline verification of the released summaries. No downloads, model training or vault."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import subprocess
import hashlib
from graphlib import TopologicalSorter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from . import statistics as stats
from .engine import OUT, HERE, ROOT, sha, read_json, save, fingerprint
from .inventory import BASE, IDS
from .registry import read_csv, get_records, validate, TYPES
from .score import DIAGNOSTICS, read_lines, csv_blob
from .verify_stats import verify, _same_summary
from .distribution import files, content_digest, inputs, VERSION
from .transfer import candidates, pick, registration

MANIFEST=OUT/"materials.json"
PANELS=("smoke","D",*DIAGNOSTICS,"S","H")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def archive_inputs():
    allowed={".py",".csv",".tsv",".md",".txt",".json",".jsonl",".yaml",".html",".js",".css",".log",".svg"}
    dirs=[HERE,OUT]
    sources=set(files())|{"uv.lock","env/regularization/uv.lock","env/regularization/pyproject.toml",
        "research/266.md"}
    for d in dirs:
        for p in d.rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts or p==MANIFEST:
                continue
            check(p.suffix in allowed, "Not a public summary or script "+p.name)
            sources.add(p.relative_to(ROOT).as_posix())
    for p in (ROOT/"tests").glob("test_consolidation*.py"):
        sources.add(p.relative_to(ROOT).as_posix())
    check(not any("branch_paths" in p or "253/" in p or p.startswith("outputs/") for p in sources),
          "Unexpected drafts or cache")
    return sorted(sources)


def seal():
    index={p:content_digest(p) for p in archive_inputs()}
    save(MANIFEST,dict(sha256=index,base=BASE,run="c01",experiment=266))
    print("materials",len(index),sha(MANIFEST))


def checksums():
    doc=read_json(MANIFEST)
    check(doc["base"]==BASE and doc["experiment"]==266 and doc["run"]=="c01","Wrong study")
    for name,digest in doc["sha256"].items():
        f=(ROOT/name).resolve()
        check(f.is_relative_to(ROOT) and f.is_file() and content_digest(name)==digest,"Changed file "+name)
    check(set(doc["sha256"])==set(archive_inputs()),"Public inputs differ from the manifest")


def source_lines(pointer):
    """Compare every citation to Git bytes, even after the landing pages are updated."""
    groups=defaultdict(list)
    for row in pointer:
        filename,n=row["reference"].rsplit(":",1)
        groups[filename].append((int(n),row))
    with subprocess.Popen(["git","cat-file","--batch"],cwd=ROOT,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            for name,rows in sorted(groups.items()):
                p.stdin.write(f"{BASE}:{name}\n".encode())
                p.stdin.flush()
                header=p.stdout.readline().split()
                check(len(header)==3 and header[1]==b"blob","Missing base file "+name)
                lines=p.stdout.read(int(header[2])).split(b"\n")
                check(p.stdout.read(1)==b"\n","Incomplete Git response")
                for n,row in rows:
                    check(header[0].decode()==row["blob"] and 1<=n<=len(lines)
                          and hashlib.sha256(lines[n-1].rstrip(b"\r")).hexdigest()==row["line_sha256"],
                          "Mismatched reference "+row["reference"])
        finally:
            p.stdin.close()


def registry(sources=False):
    cards=get_records()
    built=read_lines(OUT/"studies.jsonl")
    check([c["id"] for c in cards]==IDS==[c["id"] for c in built],"Study range")
    if sources:
        validate(cards)
    check(Counter(c["status"] for c in cards)==dict(reviewed=264,reserved=1)
          and cards[252]["status"]=="reserved","Coverage")
    actual=set()
    graph=TopologicalSorter()
    edges=set()
    for c,r in zip(cards,built,strict=True):
        check(all(r[k]==v for k,v in c.items() if k not in ("commit","release","snapshot")),
              "Card mismatch "+c["id"])
        check(bool(c["refs"] and c["mechanism"] and c["result"] and c["limit"]),"Missing evidence")
        for ref in c["refs"]:
            actual.add((c["id"],ref))
        for t,p in c["links"]:
            check(t in TYPES and p in IDS and c["id"]!=p,"Invalid link")
            edges.add((c["id"],p,t))
            if t=="inherits":
                graph.add(c["id"],p)
    tuple(graph.static_order())
    tree={r["path"]:r["git_blob"] for r in read_csv(OUT/"tree.csv")}
    pointer=read_csv(OUT/"pointers.csv")
    if sources:
        source_lines(pointer)
    check(actual=={(r["study"],r["reference"]) for r in pointer} and len(actual)==len(pointer),"Pointers")
    for r in pointer:
        name,idx=r["reference"].rsplit(":",1)
        check(idx.isdigit() and int(idx)>0 and tree[name]==r["blob"] and
              re.fullmatch("[a-f0-9]{64}",r["line_sha256"]),"Bad source entry")
    check(actual=={(r["study"],r["reference"]) for r in read_csv(OUT/"evidence.csv")},"Bad evidence")
    check(edges=={(r["study"],r["parent"],r["relation"]) for r in read_csv(OUT/"lineage.csv")},"Edges")
    symbols={r["method_id"] for r in read_csv(OUT/"methods.csv")}
    for r in read_csv(OUT/"variants.csv"):
        check(r["method_id"] in symbols and r["study"] in IDS,"Method reference")
    for name in ("sources","mechanisms","numbers"):
        for r in read_csv(OUT/(name+".csv")):
            check(r["study"] in IDS,"Study reference "+name)
    print("studies",len(cards),"reviewed",264,"edges",len(edges),"pointers",len(pointer))


def transfer():
    candidate=read_json(OUT/"D/C.json")["budget"]
    u=read_json(OUT/"D/U.json")
    check(u["registered"]==registration() and u["c"]==candidate and u["basis"]==sha(OUT/"D/C.json"),
          "Transfer rule or incumbent")
    input_rows=read_csv(OUT/"D/folds.csv")
    rows,outside=candidates(input_rows,read_lines(OUT/"D.locks.jsonl"),candidate)
    target=OUT/"transfer"
    check(csv_blob(rows)==(target/"folds.csv").read_bytes() and sha(target/"folds.csv")==u["folds"],
          "Incorrect transfer folds")
    with TemporaryDirectory() as name:
        d=Path(name)
        pairs=stats.summarize(rows,"D",d) if len({r["method"] for r in rows})>1 else []
        for f in d.glob("*.csv"):
            _same_summary(f,target/f.name)
        chosen,attempts=pick(pairs,candidate,outside)
        check(chosen==u["u"] and attempts==u["attempts"],"Invalid transfer")
    for role in ("C","U") if chosen!=candidate else ("C",):
        f=OUT/(role+".parity.json")
        a=read_csv(OUT/(role+".parity.csv"))
        check(len({r["key"] for r in a})==len(a)==read_json(f)["folds"]==99,"Incomplete replay")
        check(all(r["plan"]==sha(f) and r["reload_equal"]=="True" and
              max(float(r["max_logit_error"]),float(r["validation_error"]))<=1e-9 for r in a),"Parity mismatch")
    print("transfer",candidate,chosen)


def check_finalists(panel):
    """Bind the final jobs to the implementation and recompute H power offline."""
    from .finalists import power
    from .engine import core_id
    from .design import profiles, budget
    spec=read_json(OUT/(panel+".protocol.json"))
    plan=read_json(OUT/(panel+".freeze.json"))
    decision=read_json(OUT/panel/"decision.json")
    check(spec["implementation"]==fingerprint(inputs()) and spec["core"]==core_id(),
          "Different implementation")
    check(spec["selection_code"]==sha(OUT/"D/U.json") and spec["sources"]==sha(OUT/"H_sources.json")
          and decision["scores"]==sha(OUT/panel/"folds.csv")
          and decision["protocol"]==sha(OUT/(panel+".protocol.json")), "Selection provenance")
    for f,d in spec["versions"].items():
        check(sha(HERE/f)==d,"Protocol revision "+f)
    if panel=="H":
        check(spec["power"]==power(spec["winner"]), "Power calculation")
    roster=read_json(OUT/(panel+".json"))
    tasks={(r["task"],r["fold"]):r for r in roster}
    check(plan["code"]==fingerprint(spec),"Unknown evaluation code")
    check(Counter((j["task"],j["fold"],j["method"]) for j in plan["jobs"])==
          Counter((t,f,m) for t,f in tasks for m in spec["participants"]),"Different evaluation roster")
    for j in plan["jobs"]:
        r=tasks[j["task"],j["fold"]]
        m=j["method"]
        grid=profiles(m.removesuffix("-fixed"))
        if m.endswith("-fixed"):
            grid=grid[:1]
        safe=bool(m=="catboost" and r["cats"] and
                  (r["temporal"] or min(r["groups"][0],r["units"][0])<r["n"][0]))
        check(j["code"]==plan["code"] and j["version"]==VERSION and j["profiles"]==list(map(list,grid))
              and j["public"]==(m==spec["winner"]) and j["safe_cat"]==safe
              and j["seed"]==spec["seed"]+r["fold"] and j["B"]==budget(r["n"][0],r["p"])
              and j["modes"]==["budget"], "Inconsistent finalist job")


def full(wheel=None):
    checksums()
    registry()
    for name in PANELS:
        print(verify(name))
    transfer()
    for panel in "SH":
        check_finalists(panel)
    h=read_json(OUT/"H.protocol.json")
    check(h["S"]==sha(OUT/"S/decision.json") and h["sources"]==sha(OUT/"H_sources.json"),"H protocol")
    heldout=read_json(OUT/"H.custody.json")
    check(heldout["roles"]==fingerprint(read_json(OUT/"H.json")),"Custody mismatch")
    for file,digest in heldout["records"].items():
        check(sha(OUT/"custody"/file)==digest,"Source custody")
    artifact=read_json(OUT/"wheel.json")
    check(h["wheel"]==artifact["sha256"] and artifact["selection"]==h["S"],"Wrong wheel")
    for file,value in artifact["files"].items():
        check(content_digest(file)==value,"Changed package source")
    if wheel:
        check(sha(wheel)==artifact["sha256"],"Changed wheel file")
    print("Verified",sha(MANIFEST))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=("seal","full","registry","sources","transfer","checksums"),default="full",nargs="?")
    p.add_argument("--wheel",type=Path)
    args=p.parse_args()
    dict(seal=seal,full=lambda:full(args.wheel),registry=registry,sources=lambda:registry(True),
         transfer=transfer,checksums=checksums)[args.step]()
