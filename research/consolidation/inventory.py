"""Index the frozen Git tree. No checkout or modification of historic artifacts."""
from __future__ import annotations

import csv
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

BASE = "1288387b3f912e870755031c99523b1267759f14"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/consolidation/c01"
IDS = [f"{i:03d}" for i in range(1, 266)]
HERE = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args], cwd=ROOT).decode()


def write(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def positions(s):
    for m in re.finditer(r"(?<!\d)(\d{3})(?:[-–](\d{3}))?(?!\d)", s):
        a,b = m.groups()
        if a in IDS:
            yield a
            if b in IDS and 0 < int(b)-int(a) < 70:
                yield from IDS[int(a):int(b)]


def inventory():
    OUT.mkdir(exist_ok=True, parents=True)
    by_id = defaultdict(list)
    history = defaultdict(list)
    files = {}
    manifest = []
    for line in git("ls-tree", "-rl", BASE).splitlines():
        attr, path = line.split("\t", 1)
        mode,kind,oid,size = attr.split()
        files[path] = oid
        # Identifiers here are search hints. They are not positive evidence.
        indexes = sorted(set(positions(path)))
        for i in indexes:
            by_id[i].append(path)
        manifest.append(dict(path=path, git_blob=oid, bytes=size, hits=" ".join(indexes)))
    write(OUT/"tree.csv", manifest)
    tags = defaultdict(list)
    releases = (OUT/"releases.tsv").read_text(encoding="utf-8-sig").splitlines()
    for row in releases:
        tag = row.split("\t")[0]
        if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
            raise ValueError(tag)
        tags[git("rev-parse", tag+"^{}").strip()].append(tag)
    history_rows = []
    filelog = defaultdict(list)
    for record in git("log", "--name-only", "--format=%x1e%H%x09%s", BASE).split("\x1e")[1:]:
        header,*paths = record.strip().splitlines()
        sha,title = header.split("\t", 1)
        hits = sorted(set(positions(title)))
        for i in hits:
            history[i].append(sha)
        for path in filter(bool, paths):
            filelog[path].append(sha)
        history_rows.append(dict(commit=sha,subject=title,ids=" ".join(hits),
                                 tags=" ".join(tags[sha]), files=len(list(filter(bool,paths)))))
    write(OUT/"history.csv",history_rows)
    write(OUT/"changes.csv", (dict(path=p, commits=" ".join(v)) for p,v in sorted(filelog.items())))
    maps = ["README.md","OVERVIEW.md"] + [p for p in files if p.endswith(".md") and
        ("findings" in p or p.endswith("/reproduce.md") or "integration/" in p or p.endswith("/plan.md"))]
    refs = defaultdict(list)
    for name in maps:
        for n,line in enumerate(git("show",BASE+":"+name).splitlines(),1):
            for i in sorted(set(positions(line))):
                refs[i].append(f"{name}:{n}")
    records = []
    for i in IDS:
        linked = sorted({t for h in history[i] for t in tags[h]})
        records.append(dict(id=i, tree=by_id[i], mentions=refs[i], commits=history[i], releases=linked))
    (OUT/"inventory.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n"
                                   for r in records),encoding="utf-8",newline="\n")
    print("tree, commits, releases, positions",len(files),len(history_rows),len(releases),len(records))
    for k in ("tree","mentions","commits"):
        print(k,"without hits",[i["id"] for i in records if not i[k]])


if __name__ == "__main__":
    inventory()
