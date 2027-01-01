"""Check identifiers against every tracked text blob in the reference tree and local drafts."""
import json
from collections import defaultdict
from pathlib import Path
import subprocess
from .inventory import BASE,HERE,OUT,ROOT,write
from .registry import read_csv

PROVENANCE={
 "naca291":["10.24432/c5vw2c","airfoil","naca 0012","naca0012","air foil","шум крыла","marcolini","аэродинамическ"],
 "ise247":["10.24432/c54p4j","istanbul","стамбул","akbilgic","akbilgiç","bist 100","стамбульск","ise100"],
 "capital275":["10.24432/c5w894","capital bike","capitalbike","bike sharing","bikesharing","bike_sharing","bike-sharing",
               "hour.csv","fanaee","прокат велосипед","аренда велосипед","велопрокат"],
 "yeast110":["10.24432/c5kg68","yeast","дрожж","swiss-prot","swissprot","nakai"],
 "seoul560":["10.24432/c5f62r","seoulbike","seoul bike"],
 "estate477":["10.24432/c5j30w","sindian","new taipei"],
 "ccpp294":["10.24432/c5002n","combined cycle","ccpp"],
 "mashable332":["10.24432/c5ns3v","mashable","online news popularity"],
 "npha936":["10.3886/icpsr37305","npha-doctor","healthy aging"],
 "raisin850":["10.24432/c5660t","raisin","кечимен","изюм","kecimen"],
 "rice545":["cammeo","osmancik"],
}
for key,words in PROVENANCE.items():
    i=key[-3:]
    words.extend([f"/{prefix}/{i}/" for prefix in ("dataset","public")]+[f"uci-{i},",f"uci {i} ",f"uci{i}.zip",f"u{i}.zip"])
PROVENANCE.update(
    vanpave=["pavement-condition-rating","pci_rating","оценка покрытия"],
    frdnb=["fr-en-dnb-par-etablissement","nombre_d_admis_mention_ab","diplôme national du brevet"],
    bselpower=["data.bs.ch/explore/dataset/100245","stromverbrauch","basel-stadt","базель"],
    melbtree=["trees-with-species-and-dimensions","diameter_breast_height","urban forest"],
    frdg=["agregats-comptables-des-collectivites","dgfip","cstyp","ndept"],
    plnwater=["pln-suivi-en-continu","turbidite_ntu","port-la-nouvelle","port-la nouvelle"],
    brurack=["places-de-parking-velos-rencensees","parking.brussels"])


def search(spec=PROVENANCE):
    import re
    combined={term.lower():t for t,terms in spec.items() for term in terms}
    pattern=re.compile(b"|".join(re.escape(k.encode()) for k in sorted(combined,key=len,reverse=True)))
    hits=defaultdict(set)
    rows=read_csv(OUT/"tree.csv")
    paths=[(r["path"],"snapshot") for r in rows if Path(r["path"]).suffix.lower() not in
           (".npz",".png",".jpg",".pdf",".gif",".npy",".gz",".zip",".webp")]
    paths+=[(p.relative_to(ROOT).as_posix(),"unpublished") for d in ("research/branch253","results/253","src/boostpaths/branch_paths")
            for p in (ROOT/d).rglob("*") if p.is_file() and p.suffix.lower() in (".py",".md",".csv",".json",".jsonl")]
    for rel,kind in paths:
        f=ROOT/rel
        data=f.read_bytes()
        if b"\x00" in data[:512]:
            continue
        data=data.decode("utf-8",errors="ignore").lower().encode()
        for term in {m[0].decode() for m in pattern.finditer(data)}:
            hits[combined[term],term].add(rel if kind=="snapshot" else "untracked 253")
    # Also look for removed identifiers, keeping only the number of matching revisions.
    output=[]
    for key,terms in spec.items():
        grep="|".join(re.escape(term) for term in terms)
        log=subprocess.check_output(["git","log",BASE,"--format=%H","--regexp-ignore-case",
             "-G",grep,"--","*.py","*.md","*.csv","*.json"],cwd=ROOT).splitlines()
        for t in terms:
            matches=sorted(hits[key,t.lower()])
            output.append(dict(source=key,term=t,files=len(matches),examples=" ".join(matches[:4]),
                               revisions_any_term=len(log)))
    write(OUT/"novelty.csv",output)
    print({k:sum(r["files"] for r in output if r["source"]==k) for k in spec})


if __name__=="__main__":
    search()
