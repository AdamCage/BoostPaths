"""Build a citation-checked catalogue. Editorial sources are the review files."""
import csv
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import html
import json
import re
from graphlib import TopologicalSorter
from .inventory import BASE, HERE, IDS, OUT, ROOT, write

TYPES={"inherits","ablation_of","replicates","reuses_data","contradicts","replaces"}
COVERAGE={"reviewed","partial","reserved","missing"}
ENTRY="id title role status family mechanism result limit decision design api refs methods sources links".split()


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def get_records():
    return sorted([json.loads(l) for f in (HERE/"reviews").glob("*.jsonl")
                   for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip()],key=lambda s:s["id"])


def key(prefix, name):
    return prefix+"-"+hashlib.sha256(name.encode()).hexdigest()[:14]


def validate(cards,tree=None):
    if sorted(x["id"] for x in cards)!=IDS:
        raise ValueError(f"Bad IDs {Counter(x['id'] for x in cards)-Counter(IDS)}, missing {set(IDS)-{x['id'] for x in cards}}")
    tree=tree or {r["path"] for r in read_csv(OUT/"tree.csv")}
    graph=TopologicalSorter()
    line_counts={}
    for c in cards:
        i=c["id"]
        if not set(ENTRY)<=set(c) or c["status"] not in COVERAGE or not c["refs"]:
            raise ValueError(f"Bad card {i}")
        if c["status"]=="reviewed":
            if not all(len(c[k].strip())>=6 for k in ("mechanism","result","limit","decision")):
                raise ValueError(f"No substance {i}")
        elif not c.get("missing"):
            raise ValueError(f"Missing explanation {i}")
        for ref in c["refs"]:
            path,sep,n=ref.rpartition(":")
            if path not in tree or not sep or not n.isdigit():
                raise ValueError((i,ref))
            if path not in line_counts:
                with (ROOT/path).open("rb") as f:
                    line_counts[path]=sum(1 for _ in f)
            if not 1<=int(n)<=line_counts[path]:
                raise ValueError((i,ref,line_counts[path]))
        for typ,p in c["links"]:
            if typ not in TYPES or p not in IDS or i==p:
                raise ValueError((i,typ,p))
            if typ=="inherits":
                graph.add(i,p)
    tuple(graph.static_order())


def display(cards):
    esc=html.escape
    def line(c):
        return '<article id="s'+c["id"]+'" data-family="'+esc(c["family"])+'" data-status="'+c["status"]+'">'+(
            '<small>'+esc(" · ".join([c["family"],c["role"],c["status"]]))+'</small><h2>'+esc(c["id"]+"  "+c["title"])+'</h2>'+
            "".join(f'<p><b>{label}</b> {esc(c[field])}</p>' for field,label in
              [("mechanism","Идея"),("design","Проверка"),("result","Результат"),("limit","Ограничение"),
               ("decision","Решение"),("api","Реализация")])+
            '<details><summary>Источники и варианты</summary>'+esc(", ".join(c["methods"]))+
            '<p>'+esc(", ".join(c["sources"]))+'</p></details><div>'+
            " ".join('<a href="#s'+j+'">'+t+" "+j+'</a>' for t,j in c["links"])+'</div>'+
            " ".join('<a href="https://github.com/AdamCage/BoostPaths/blob/'+BASE+'/'+esc(s.rsplit(":",1)[0])+
                '#L'+s.rsplit(":",1)[1]+'">'+esc(s)+'</a>' for s in c["refs"])+'</article>')
    return """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BoostPaths · 001–265</title>
<style>body{margin:auto;padding:2vw;max-width:980px;background:#f1f5f4;color:#142e36;font:16px/1.5 system-ui}
article,header{background:white;padding:1.6em;margin:1.2em auto;border-left:4px solid #22806e;scroll-margin-top:6em}
header{position:sticky;top:0;padding:1em}select,input{font:inherit;max-width:100%;margin-right:1em}
a{color:#17695f;font-size:13px;margin-right:.6em;overflow-wrap:anywhere}h2{font-size:21px;margin:.2em 0}
small,b{color:#216454}p{margin:.5em 0}article:target{border-color:#e98543}</style>
<h1>BoostPaths · исторический реестр</h1>
<p>001–265 · Срез 1288387 · <a href="studies.csv">CSV</a> <a href="lineage.csv">Граф</a></p>
<header><input id="q" placeholder="Поиск по тексту"><select id="families"><option value="">Все линии</option>"""+(
        "".join(f"<option>{esc(k)}</option>" for k in sorted({c["family"] for c in cards})))+"""
</select><select id="statusFilter"><option value="">Все статусы</option>"""+(
        "".join(f"<option>{k}</option>" for k in sorted(COVERAGE)))+"""
</select><output id="count"></output></header><main>"""+''.join(map(line,cards))+"""</main>
<script>const cards=Array.from(document.querySelectorAll('article'));
function filter(){let n=0;for(let a of cards){a.hidden=!!((families.value&&a.dataset.family!==families.value)||
(statusFilter.value&&a.dataset.status!==statusFilter.value)||!a.textContent.toLowerCase().includes(q.value.toLowerCase()));if(!a.hidden)n++}count.value=n+' / '+cards.length}
document.oninput=filter;window.onhashchange=()=>{q.value=families.value=statusFilter.value='';filter();document.querySelector(location.hash)?.scrollIntoView()};filter()</script></html>"""


def build():
    cards=get_records()
    validate(cards)
    changes={r["path"]:r["commits"].split() for r in read_csv(OUT/"changes.csv")}
    history={r["commit"]:r for r in read_csv(OUT/"history.csv")}
    inventory={r["id"]:r for r in map(json.loads,(OUT/"inventory.jsonl").read_text(encoding="utf-8").splitlines())}
    tables=defaultdict(list)
    methods={}
    for c in cards:
        i=c["id"]
        commits=inventory[i]["commits"]
        # Pick the earliest *published* numbered result. A preregistration
        # touching the protocol can predate the result by several commits.
        # 013–020 were committed in three blocks, with no tag of their own.
        # The cross-series review in 059 is not their publication.
        c["commit"]=next((h for h in reversed(commits) if history[h]["tags"] or
                         "013"<=i<="020"),"")
        c["release"]=history[c["commit"]]["tags"] if c["commit"] else ""
        if c["status"]=="reviewed" and not c["commit"]:
            raise ValueError(f"No historical commit for {i}")
        c["snapshot"]=BASE
        c["origin"]="historical"
        c["evidence_id"]="e"+i
        c["mechanism_id"]="k"+i
        for method in dict.fromkeys(c["methods"]):
            if not method:
                raise ValueError(i)
            # Unqualified modes are scoped to a study, never joined by a short key.
            identity=method if "Boost" in method or method.lower() in ("catboost","lightgbm","xgboost") else i+"/"+method
            mid=key("m",identity)
            methods[mid]=dict(method_id=mid,name=method,scope="named" if identity==method else i)
            tables["variants"].append(dict(variant_id=key("v",i+"/"+method),study=i,method_id=mid,
                                           label=method,api_context=c["api"],evidence_id="e"+i))
        tables["mechanisms"].append(dict(mechanism_id="k"+i,study=i,family=c["family"],
                                         mechanism=c["mechanism"],evidence_id="e"+i))
        for ref in dict.fromkeys(c["refs"]):
            tables["evidence"].append(dict(evidence_id="e"+i,study=i,reference=ref,
                origin="historical",result=c["result"],limit=c["limit"],snapshot=BASE))
        for s in dict.fromkeys(c["sources"]):
            tables["sources"].append(dict(study=i,source_key=key("s",s),source=s,evidence_id="e"+i))
        for typ,p in c["links"]:
            tables["lineage"].append(dict(study=i,parent=p,relation=typ,evidence_id="e"+i,reference=c["refs"][0]))
    tables["methods"]=sorted(methods.values(),key=lambda m:m["method_id"])
    tables["studies"]=[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v
                      for k,v in c.items() if k in ENTRY+["commit","release","snapshot","origin","evidence_id","mechanism_id","missing"]}
                      for c in cards]
    for row in tables["studies"]:
        row.setdefault("missing","")
    for name,rows in tables.items():
        write(OUT/(name+".csv"),rows)
    (OUT/"studies.jsonl").write_text("".join(json.dumps(c,ensure_ascii=False)+"\n" for c in cards),
                                    encoding="utf-8",newline="\n")
    (OUT/"catalog.html").write_text(display(cards),encoding="utf-8",newline="\n")
    print(Counter(c["status"] for c in cards),len({c["family"] for c in cards if c["status"]=="reviewed"}))
    print({k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    build()
