"""Rebuild or audit the offline 115 mechanism viewer without changing any archive.

Run python -m research.joint115.report --build or --check in the project
environment. Node.js is required when verifying the report, never when viewing it.
"""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import subprocess

from research.joint115 import run
import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "results"
DEST = ROOT / "115" / "PredicateSearch.html"


def _example(record):
    width, seed, u = (record[k] for k in ("width", "seed", "u"))
    x, y, test, p, cols = run.design(width, seed, u)
    if run.digest(x, y, test, p, cols) != record["data_hash"]:
        raise ValueError("Changed illustration inputs")
    model = run.estimator("joint", seed).fit(x, y)
    raw = model.decision_function(test)
    if run.digest(raw) != record["raw_hash"]:
        raise ValueError("Could not reproduce the archived first-seed model")
    if np.any(model.center_ != 0.) or np.any(model.scale_ != 1.):
        raise ValueError("Examples must be standardized signs")
    trees = []
    for tree in model.estimators_:
        nodes = []
        for j in range(2):
            width_j = int(tree.arity[j])
            nodes.append(dict(kind=int(tree.kind[j]), cols=tree.columns[j, :width_j].tolist(),
                              w=tree.weights[j, :width_j].tolist(), cut=float(tree.cuts[j])))
        if any(not np.array_equal(part[1], part[2]) for part in
               (tree.kind, tree.arity, tree.columns, tree.weights, tree.cuts)):
            raise ValueError("Expected a shared second predicate")
        values = (tree.leaves[3:] if tree.kind[1] else tree.leaves[1:3] if tree.kind[0]
                  else tree.leaves[:1])
        trees.append(dict(nodes=nodes, leaves=values.tolist()))
    if (len(trees) != 16 or trees[0]["nodes"][0]["kind"] == 0
            or any(t["kind"] not in (0, 4, 5) for t in trees[0]["nodes"])):
        raise ValueError("Changed first-tree family")
    first = set().union(*(node["cols"] for node in trees[0]["nodes"]))
    if (first == set(cols)) != record["accepted"]:
        raise ValueError("Changed first-step support")
    if run.covers(model.initial_pair_, cols) != record["nominated"] or (
            run.covers(model.initial_supports_, cols) != record["offered"]):
        raise ValueError("Changed availability or nomination")
    sample = dict(width=width, seed=seed, u=u, cols=cols.tolist(),
                  background=test[0].astype(int).tolist(), base=model.intercept_, trees=trees,
                  offered=len(model.initial_supports_), cover=record["accepted"],
                  guided=[[int(j) for j in v] for v in model.proposals_],
                  nominees=[[int(j) for j in v if j >= 0] for v in model.initial_pair_])
    # Validation only. Compare every JS tree route with the saved Python refit.
    check = np.column_stack([test, p, model.estimators_[0].predict_standardized(test), raw])
    return sample, check.astype("<f8").tobytes()


def _archive():
    path = ROOT / "115"
    rows = list(map(json.loads, (path / "runs.jsonl").read_bytes().splitlines()))
    tables = run.tables(rows)
    for name, table in tables.items():
        expected = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if expected != (path / f"{name}.csv").read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"Stale {name} table")
    index = {}
    for w in run.WIDTHS:
        for i, u in enumerate(run.source.U):
            panel = {}
            for name in run.ARMS:
                r = [r for r in rows if (r["model"], r["width"], r["u"]) == (name, w, u)]
                if any((v[k] is None) != (name == "geometry")
                       for v in r for k in ("offered", "nominated")):
                    raise ValueError("Missing or fabricated search measurements")
                seq = [v["risk"] for v in r]
                counts = [None if r[0][k] is None else sum(v[k] for v in r)
                          for k in ("offered", "nominated", "accepted", "ever")]
                counts.append(sum(v["risk"] < v["bound"]-1e-10 for v in r))
                panel[name] = dict(risks=seq, mean=sum(seq)/len(seq), counts=counts,
                                   cpu=sum(v["cpu"] for v in r)/len(r))
            index[f"{w}-{i}"] = dict(models=panel, bound=r[0]["bound"], bayes=r[0]["bayes"])
    checks = []
    for r in rows:
        if r["seed"] == run.SEEDS[0] and r["model"] == "joint":
            key = f'{r["width"]}-{list(run.source.U).index(r["u"])}'
            index[key]["sample"], data = _example(r)
            checks.append(data)
    if len(index) != len(checks) or len(checks) != 9:
        raise ValueError("Missing illustration")
    return index, b"".join(checks)


def _observed():
    path = ROOT / "116"

    def read(name):
        return list(csv.DictReader(StringIO((path/name).read_text(encoding="utf-8"))))

    means = read("means.csv")
    raw = read("tasks.csv")
    tasks = {}
    for row in raw:
        variants = tasks.setdefault(row["task"], {})
        if row["model"] in variants:
            raise ValueError("Duplicate 116 variant")
        variants[row["model"]] = float(row["logloss"])
    if len(tasks) != 26 or len(means) != 12 or len(raw) != 26*12:
        raise ValueError("Incomplete panel 116")
    for row in means:
        k = row["model"]
        mean = np.mean([r[k] for r in tasks.values()])
        wins = sum(r[k] < r["joint"]-1e-12 for r in tasks.values())
        if abs(mean-float(row["logloss"])) > 1e-10 or wins != int(row["wins_vs_joint"]):
            raise ValueError("Inconsistent 116 summary")
    return tasks


KERNEL = r"""
function truth(s,x){
 const times=(v,j)=>v*x[j],a=s.cols.slice(0,4).reduce(times,1),b=s.cols.slice(4).reduce(times,1);
 return {a,b,p:.5+s.u*a+(.4-s.u)*a*b};
}
function predicate(n,x){
 const a=x[n.cols[0]],b=x[n.cols[1]];
 if(n.kind===1)return a;
 if(n.kind===2)return n.w[0]*a+n.w[1]*b;
 if(n.kind===3)return a*a+b*b;
 if(n.kind===4)return a*b;
 if(n.kind===5)return n.cols.reduce((v,j)=>v*x[j],1);
 throw Error('Unexpected condition');
}
function predict(s,x){
 let f=s.base,delta=0,leaf=0;
 for(let j=0;j<s.trees.length;j++){
  const t=s.trees[j];let i=0;
  for(const n of t.nodes)if(n.kind)i=i*2+Number(predicate(n,x)>n.cut);
  f+=t.leaves[i];
  if(j===0){delta=t.leaves[i];leaf=i}
 }
 return {f,leaf,delta};
}
"""


def render():
    panels, checks = _archive()
    payload = json.dumps(dict(panels=panels, observed=_observed()), separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    html = HTML.replace("@DATA@", payload.replace("<", r"\u003c")).replace("@KERNEL@", KERNEL)
    validator = KERNEL + r"""
const b=require("fs").readFileSync(0),j=b.indexOf(10),d=JSON.parse(b.subarray(0,j));
const raw=new Float64Array(b.buffer.slice(b.byteOffset+j+1,b.byteOffset+b.length));
let offset=0,rows=0;
for(const {sample:s} of Object.values(d.panels)){
 for(let i=0;i<(s.width===12?4096:8192);i++){
  const row=raw.subarray(offset,offset+s.width+3),r=predict(s,row),p=truth(s,row).p;
  if(r.f!==row[s.width+2]||r.delta!==row[s.width+1]||Math.abs(p-row[s.width])>1e-14)
   throw Error('JS / Python disagreement: '+s.width+' / '+s.u+' / '+i);
  offset+=s.width+3;rows++;
 }
}
if(offset!==raw.length||rows!==61440)throw Error('Missing rows');
"""
    js = html.split("<script>")[1].split("</script>")[0]
    subprocess.run(["node", "--check"], input=js.encode(), check=True)
    subprocess.run(["node", "-e", validator], input=payload.encode()+b"\n"+checks, check=True)
    # Exercise the selectors in Node without requiring a browser or external libraries.
    stub = r"""
const fieldsByID={},assert=require("node:assert/strict");
const document={getElementById:k=>fieldsByID[k]??={value:k==='ref'?'prior':'',focus:()=>{}}};
"""
    controls = r"""
for (const width of widths)for (const idx of [0,1,2]){
 selectMode(width,idx);
 for(let a of [-1,1])for(let b of [-1,1]){
  cell(a,b);
  assert.equal(truth(s,x).a,a);
  assert.equal(truth(s,x).b,b);
  for(const key of ['signals','conditions','leaves','probs','map','riskrows','counts','metrics']){
   assert($(key).innerHTML.length>0 && !/undefined|NaN|Infinity/.test($(key).innerHTML));
  }
  for(const key of ['leaves','probs']){
   assert.equal(($(key).innerHTML.match(/class="active"/g)||[]).length,1);
  }
  assert.equal(($('counts').innerHTML.match(/>—</g)||[]).length,2);
  assert.equal(($('counts').innerHTML.match(/<tr/g)||[]).length,7);
 }
 for(let j=0;j<w;j++)flip(j);
}
for(const r in refs){
 $('ref').value=r;real();
 assert.equal(($('actual').innerHTML.match(/class="delta"/g)||[]).length,26);
}
"""
    subprocess.run(["node"], input=(stub+js+controls).encode(), check=True)
    return html.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = render()
    if args.build:
        DEST.write_bytes(blob)
    elif DEST.read_bytes() != blob:
        raise ValueError("Stale report")
    print("115/116 checked. Nine models matched archives and JS agreed on 61440 rows.")


HTML = r"""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Поиск двух условий · BoostPaths 115</title>
<style>
:root{--ink:#172838;--dim:#516679;--line:#d5dee3;--pale:#f2f6f7;--green:#00695d;--aqua:#d6f1e7;--blue:#354ea0;--ice:#e7edff;--rust:#a43c20;--sand:#feeadc;--mono:Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f5f7f7;font:15px/1.49 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main,nav{max-width:1180px;padding:0 24px;margin:auto}
header{background:#162d40;color:white}
nav,.flex,.choices,.switch,.signs,.row,.foot,.heading{display:flex;align-items:center}
nav{height:44px;font-size:13px;gap:18px}
nav strong{margin-right:auto;letter-spacing:.07em}
nav a{color:#d7e8f4;text-decoration:none}
a{color:var(--blue);text-underline-offset:3px}
a:hover{text-decoration:underline}
section,article,.card{scroll-margin-top:16px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(26px,3vw,39px);line-height:1.13;letter-spacing:-.043em;font-weight:650}
h2{font-size:24px;line-height:1.22;letter-spacing:-.026em}
h3{font-size:19px;letter-spacing:-.013em}
p+p{margin-top:8px}
.hero{margin:23px 0 16px}
.hero p{margin-top:6px;color:var(--dim);font-size:16px}
small,.small,.muted,summary,th{font-size:13px;color:var(--dim)}
b,strong{font-weight:650}
.tag{color:var(--green);font-size:11px;letter-spacing:.11em;text-transform:uppercase;font-weight:bold}
.choices,.flex,.heading,.foot{justify-content:space-between;gap:12px;flex-wrap:wrap}
.ctrl{display:flex;align-items:center;gap:10px;font-size:14px;font-weight:600}
.switch{border-radius:8px;background:#dfe7ea;gap:1px;padding:3px}
button,select{cursor:pointer;font:inherit;color:inherit;font-weight:600;border:1px solid var(--line);border-radius:7px;background:white;min-height:34px;padding:5px 12px}
button:hover,select:hover{box-shadow:0 0 0 2px #52768f}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #e09730;outline-offset:3px}
.switch button{border:0;background:transparent;min-height:30px;min-width:50px;border-radius:6px}
.switch button[aria-pressed=true]{color:white;background:#19394e}
.choices{margin-bottom:13px;justify-content:flex-start;gap:20px}
.choices .tag{margin-left:auto}
.deck{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 20px}
.spread{display:flex;flex-direction:column;justify-content:space-between;gap:11px}
.formula{font:600 16px/1.5 var(--mono);letter-spacing:-.04em;margin-top:3px}
.signs{gap:7px;min-height:46px;flex-wrap:wrap}
.signs+.signs{margin-top:6px}
.symbol{font:600 18px var(--mono);width:18px}
.sign{display:flex;align-items:center;justify-content:space-evenly;flex:1;min-width:40px;padding:5px 4px;gap:3px;font:600 19px/1.1 var(--mono);min-height:43px}
.sign span{font-size:13px;font-weight:normal}
.pos{background:var(--aqua);color:var(--green);border-color:#b4dbce}
.neg{background:var(--ice);color:var(--blue);border-color:#cdd8f8}
.product{font:600 17px var(--mono);min-width:43px;text-align:right}
.reset{font-size:12px;min-height:26px;padding:3px 8px;color:var(--dim)}
.matrix{display:grid;gap:4px;text-align:center;align-items:center;font:600 15px var(--mono)}
.matrix span{font:13px "Segoe UI",sans-serif;color:var(--dim);padding:3px}
.matrix b,.matrix button{min-height:34px;border-radius:6px;display:grid;place-items:center;background:var(--pale);border:1px solid transparent;padding:4px}
.matrix .active{color:white;background:#20485d}
.node{display:grid;grid-template-columns:35px 1fr auto;align-items:center;gap:6px;min-height:46px;border:1px solid var(--line);border-radius:8px;padding:5px 10px}
.node+.node{margin-top:6px}
.node code{font:600 15px/1.4 var(--mono)}
.badge{font-size:12px;padding:3px 8px;border-radius:6px;font-weight:600}
.warn{color:var(--rust);background:var(--sand)}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);margin:14px 0 0;background:#173248;border-radius:12px;padding:14px 0;color:#e3edf3;text-align:center}
.metrics div+div{border-left:1px solid #416073}
.metrics b{font:600 23px/1.3 var(--mono);color:#fff;display:inline-block;vertical-align:middle;margin-left:12px}
.metrics b.true{color:#97efd9}
.info{padding:10px 0;font-size:14px;color:var(--dim)}
.part{margin-top:26px}
.heading{margin-bottom:13px}
.heading .tag{margin-bottom:4px}
.lead{margin:6px 0 13px;color:var(--dim)}
.law{display:grid;grid-template-columns:1.2fr 1fr;gap:30px;align-items:center}
.law p{font-size:14px}
.law p+p{color:var(--dim)}
.modes{display:grid;grid-template-columns:auto repeat(3,1fr);gap:4px;align-items:center;text-align:center}
.modes span{font-size:13px;color:var(--dim);font-weight:600}
.modes button{padding:3px 4px;font:600 15px var(--mono);height:37px}
.modes [aria-pressed=true]{border:2px solid #142e43}
.modes button:hover{border-color:var(--blue)}
.legend{display:flex;flex-wrap:wrap;gap:10px 18px;color:var(--dim);font-size:13px;margin:6px 0 12px}
.key:before{content:"";display:inline-block;margin-right:6px;vertical-align:middle;width:11px;height:11px;background:var(--k);border-radius:3px}
.key.dot:before{border-radius:50%;width:7px;height:7px}
.key.line:before{height:14px;width:2px}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:right;white-space:nowrap}
.wrap{overflow:auto}
th,td{font-variant-numeric:tabular-nums;padding:7px 10px;border-bottom:1px solid #e4e9ec}
th{font-weight:600;white-space:normal;vertical-align:bottom}
td:first-child,th:first-child{text-align:left}
tbody tr:last-child td{border-bottom:0}
tr.focus td{background:#eef9f4}
td.num,.number{font:14px var(--mono)}
td:nth-child(2).graphic,th.graphic{width:54%;padding:0 9px;min-width:240px}
.plot{position:relative;height:34px}
.plot i,.plot em,.plot b,.plot span{position:absolute;display:block}
.plot i{top:0;bottom:0;border-left:1px dashed var(--line)}
.plot i.mark{border-left:2px solid var(--k)}
.plot em{width:6px;height:6px;border-radius:50%;background:#738593;opacity:.62;transform:translate(-50%,-50%)}
.plot b{width:10px;height:10px;background:var(--green);border:1px solid white;transform:translate(-50%,-50%) rotate(45deg);top:50%}
.plot span{font:12px var(--mono);top:10px;transform:translateX(-50%)}
.bars th,.bars td{text-align:center}
.bars td:first-child,.bars th:first-child{text-align:left}
.bars th{min-width:85px}
.bar{border-radius:5px;background:linear-gradient(90deg,var(--aqua) var(--pct),#f1f5f6 var(--pct));padding:4px;font:600 14px var(--mono)}
.bar.hit{background:linear-gradient(90deg,#c8d5fa var(--pct),#f1f5f6 var(--pct))}
details{border-top:1px solid var(--line);margin-top:14px;padding-top:12px}
summary{font-size:14px;font-weight:600;cursor:pointer;color:var(--blue)}
dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 13px;margin:12px 0;font-size:14px}
dt{font-weight:650}
dd{margin:0}
.separate{border-top:4px solid #445f87}
#study{background:var(--pale);border-radius:8px;padding:12px 15px;margin-top:12px}
#study b{white-space:nowrap}
#actual{display:grid;gap:5px 12px;grid-template-columns:auto 1fr auto;align-items:center;font-size:14px;margin-top:10px}
#actual .delta{position:relative;height:16px;background:linear-gradient(90deg,#f3f6f7 49.8%,#516679 49.8%,#516679 50.2%,#f3f6f7 50.2%)}
#actual .delta b{background:var(--k);width:var(--v);height:100%;position:absolute}
.foot{padding:22px 0 38px;font-size:13px;color:var(--dim);justify-content:flex-start;gap:10px 18px}
@media(max-width:930px){
 .metrics b{display:block;margin-left:0}
 .choices .tag{display:none}
 .deck{gap:10px}
 .card{padding:14px}
 .sign{flex-direction:column}
 .node code{font-size:14px}
 .formula{font-size:14px}
 .law{gap:15px}
}
@media(max-width:750px){
 main,nav{padding:0 12px}
 nav{gap:10px;font-size:12px}
 .hero p{font-size:14px}
 .deck,.law{grid-template-columns:1fr}
 .choices{gap:8px}
 .ctrl{min-width:260px;justify-content:space-between}
 .metrics{font-size:12px}
 .metrics b{font-size:19px}
 .row{flex-wrap:wrap}
 .signs{gap:4px}
 .formula{font-size:clamp(12px,3.8vw,16px)}
 .product{font-size:15px;min-width:38px}
 .signs .symbol{font-size:15px}
 .sign span{font-size:12px}
 .part{margin-top:17px}
 .heading h2{font-size:22px}
 .hero{margin:17px 0 13px}
 .foot{gap:10px}
 .wrap{margin:0 -6px}
 th,td{padding:6px}
 .wrap td:first-child,.wrap th:first-child{position:sticky;left:0;background:white;z-index:2}
 .wrap tr.focus td:first-child{background:#eef9f4}
 .bars th{min-width:78px}
 #actual{font-size:12px;gap:4px 6px}
 #actual .number{font-size:12px}
 select{font-size:13px;width:100%}
}
</style></head>
<body>
<header><nav><strong>BOOSTPATHS / 115</strong><a href="#mechanism">Условия</a><a href="#risks">Риск</a><a href="#real">116</a></nav></header>
<main>
<section id="mechanism">
 <div class="hero"><h1>Как дерево находит пару условий</h1>
 <p>Восемь знаков скрыты среди шумовых полей. Одно условие видит четыре знака, пара может увидеть все восемь.</p></div>
 <div class="choices">
  <div class="ctrl">Столбцы<div class="switch" id="width" role="group" aria-label="Число столбцов"></div></div>
  <div class="ctrl">Сигнал <i>u</i><div class="switch" id="u" role="group" aria-label="Сила главного эффекта"></div></div>
  <span class="tag">PairedPredicateBoost · joint · 115011</span>
 </div>
 <div class="deck">
  <article class="card spread">
   <div><div class="flex"><h3>Истинная зависимость</h3><button class="reset" onclick="reset()">Сбросить знаки</button></div>
   <div class="formula" id="law"></div></div>
   <div id="signals"></div>
   <div><div class="small">Вероятность класса 1 для каждой пары знаков</div><div id="probs"></div></div>
   <p class="small">Нажмите на знак или вероятность. Отсчёт столбцов с нуля. A и B равны произведениям своих четырёх знаков.</p>
  </article>
  <article class="card spread">
   <div><div class="flex"><h3>Первое дерево joint</h3><span id="found"></span></div>
   <div id="route" class="small"></div></div>
   <div id="conditions"></div>
   <div><div class="small">Вклад выбранного листа в логит, ΔF</div><div id="leaves"></div></div>
   <p id="pairnote" class="small"></p>
  </article>
 </div>
 <div class="metrics" id="metrics" aria-live="polite"></div>
 <p class="info" id="effect" aria-live="polite"></p>
 <details style="margin-top:0"><summary>Как получены условия и вероятности этого примера</summary>
  <p class="info" id="brief"></p>
  <dl id="selection"></dl>
  <p class="small">В скобках перечислены номера столбцов, порядок полей в произведении роли не играет. Порядок предварительного поиска и порядок в дереве могут различаться. В совместном отборе также участвуют одиночные условия. Для вероятности применяем сигмоиду к сумме логитов.</p>
 </details>
</section>
<section class="part card law" id="modes">
 <div><div class="tag">Все девять режимов · joint</div>
 <h2>Когда поиск срабатывает</h2>
 <p class="lead">В ячейке — число повторов с риском ниже теоретического порога. Выберите ячейку, чтобы сменить режим.</p>
 <p>При 12 полях в списке есть все 495 четвёрок. При 32 и 100 полях алгоритм сначала ищет одну четвёрку, затем переворачивает метки в одной ветви и ищет вторую. Без собственного сигнала у A первый поиск не находит опору.</p></div>
 <div class="modes" id="map"></div>
</section>
<section id="risks" class="part card">
 <div class="heading"><div><div class="tag" id="riskmode"></div><h2>Логистический риск</h2></div><a class="small" href="#mechanism">К условиям ↑</a></div>
 <div class="legend"><span class="key dot" style="--k:#738593">16 отдельных обучений</span><span class="key" style="--k:#00695d">Среднее</span><span class="key line" style="--k:#354ea0" id="bayes"></span><span class="key line" style="--k:#a43c20" id="bound"></span></div>
 <div class="wrap"><table aria-label="Риск по повторам и среднее время CPU"><thead><tr><th>Метод</th><th class="graphic" id="axis"></th><th>Среднее ↓</th><th>CPU, с</th></tr></thead><tbody id="riskrows"></tbody></table></div>
 <p class="info" id="finding"></p>
 <p class="small">Риск усреднён по истинным вероятностям для всех 256 сочетаний важных знаков. Для 12 столбцов фон перебран полностью. Для 32 и 100 взяты 32 случайных фона, поэтому остаётся ошибка Монте-Карло. CPU — среднее время обучения. Число шагов одинаковое, объём поиска различается. При ширине 100 первичный отбор joint просматривает до 7 243 185 четвёрок до сравнения пар из короткого списка.</p>
</section>
<section class="part card">
 <div class="heading"><div><div class="tag" id="freqmode"></div><h2>Как часто нашлись все восемь полей</h2></div><a class="small" href="#modes">Сменить режим ↑</a></div>
 <div class="wrap"><table class="bars" aria-label="Частота этапов поиска и преодоления порога из 16 повторов"><thead><tr><th>Метод</th><th>В списке</th><th>Номинация</th><th>1-е дерево</th><th>Любое дерево</th><th>Риск ниже порога</th></tr></thead><tbody id="counts"></tbody></table></div>
 <p class="info">У GeometryBoost наличие пары в списке и номинация не измерялись. Прочерк означает отсутствие измерения.</p>
 <p class="small">Первые три столбца относятся к шагу 1. Сначала две непересекающиеся четвёрки есть среди кандидатов, затем их пара побеждает в своём семействе, затем модель принимает её. В четвёртом столбце достаточно одного дерева с путём через все восемь полей за 16 шагов. Во всех случаях засчитывается любое разбиение нужных полей на две четвёрки, даже если оно отличается от A и B.</p>
 <details><summary>Чем различаются семь стратегий</summary>
 <dl><dt>joint</dt><dd>Оба условия подбираются совместно. Одно второе условие применяется в обеих ветвях. Возможен и один разрез.</dd>
 <dt>blind</dt><dd>Без предварительного поиска четвёрок по отклику. На ширине 12 прогнозы совпадают с joint побитно.</dd>
 <dt>greedy</dt><dd>В пару обязательно входит победитель среди одиночных условий первичного отбора.</dd>
 <dt>contrast</dt><dd>Номинация по взаимодействию после удаления главных эффектов. Окончательный отбор прежний.</dd>
 <dt>reuse</dt><dd>Кандидаты сравниваются на тех же строках, что использовались для поиска.</dd>
 <dt>axis</dt><dd>Совместно подбираются только пороги по отдельным полям.</dd>
 <dt>GeometryBoost</dt><dd>Исходный алгоритм глубины 2 из серии 112.</dd></dl>
 </details>
 <details><summary>Как читать теоретический порог и воспроизвести опыт</summary>
 <p class="info">Если каждое слагаемое в сумме логитов пропускает хотя бы один существенный знак, риск не может быть ниже H(0,5 + u), где H — бинарная энтропия в натуральных единицах. Пересечение порога более чем на 10⁻¹⁰ доказывает, что такое ограничение не выполняется. Обратный вывод неверен. Порог относится к этому закону и этой форме предсказания.</p>
 <p class="small">Семена 115011–115026. В каждом опыте 4 096 учебных строк, независимо перемешанные сбалансированные столбцы ±1, случайные метки. У семи методов общие данные и 16 шагов с темпом 0,20 и L2 = 3. Сверху показан один повтор 115011. Знаки фоновых полей соответствуют первому тестовому вектору, пока вы их не меняете. Прогнозы девяти переобученных моделей проверены по архивным SHA-256.</p>
 </details>
</section>
<section class="part card separate" id="real">
 <div class="heading"><div><div class="tag">116 · отдельный опыт на знакомых данных</div><h2>Что изменилось на 26 реальных задачах</h2></div></div>
 <p>В первом варианте шестипутевой модели joint средняя Log Loss выше, чем у исходного CompactBoostSix. Вместе с поиском в четвёртой траектории менялись веса, сглаживание и шестая траектория. Вариант compact возвращает только прежнюю четвёртую траекторию.</p>
 <div class="flex" style="margin-top:14px"><label for="ref"><b>С чем сравнить шестёрку joint</b></label><select id="ref" onchange="real()"></select></div>
 <div id="study" aria-live="polite"></div>
 <details><summary>Разности по всем задачам, от выигрыша joint к проигрышу</summary>
 <div class="legend" style="margin-top:10px"><span class="key" style="--k:#00695d">← лучше joint</span><span class="key" style="--k:#a43c20">хуже joint →</span></div><div id="actual"></div></details>
 <p class="info">Это подбор режима на первом разбиении панели 100, семя 100011. Каждая задача имеет одинаковый вес. Траектории частично общие, время вариантов не сравнивается. Результат 115 показывает возможность механизма в заданном законе и не устанавливает преимущества на реальных таблицах.</p>
</section>
<footer class="foot"><strong>Материалы проекта</strong>
<a href="../../research/115.md">Обзор 115</a><a href="../../research/joint115/plan.md">План 115</a><a href="../../research/depth112/theory.md">Граница риска</a><a href="means.csv">Средние 115</a><a href="fits.csv">Все запуски 115</a><a href="../../research/six116/plan.md">План 116</a><a href="../116/tasks.csv">Результаты 116</a>
</footer></main>
<script>
const DATA=@DATA@;
@KERNEL@
const $=id=>document.getElementById(id);
const show=(id,v)=>$(id).innerHTML=v;
const write=(id,v)=>$(id).textContent=v;
const fmt=(n,d=4)=>n.toFixed(d).replace('.',',').replace('-','−');
const signed=(n,d)=>(n>0?'+':'')+fmt(n,d);
const pct=(n,d=0)=>fmt(n*100,d)+' %';
const sign=v=>v>0?'+1':'−1';
const sigmoid=f=>1/(1+Math.exp(-f));
const mean=v=>v.reduce((a,b)=>a+b,0)/v.length;
const widths=[12,32,100], us=['0','0,08','0,20'];
const methods=['joint','blind','greedy','contrast','reuse','axis','geometry'];
const label=k=>k==='geometry'?'GeometryBoost':k;
let w,ui,panel,s,x;

function selectMode(width,idx){
 w=width;ui=idx;panel=DATA.panels[w+'-'+ui];s=panel.sample;
 show('width',widths.map(v=>'<button aria-pressed="'+(v===w)+'" onclick="selectMode('+v+',ui)">'+v+'</button>').join(''));
 show('u',us.map((v,i)=>'<button aria-pressed="'+(i===ui)+'" onclick="selectMode(w,'+i+')">'+v+'</button>').join(''));
 let map='<span>Поля / u</span>'+us.map(u=>'<span>'+u+'</span>').join('');
 for(const width of widths){
  map+='<span>'+width+'</span>';
  for(const [i,u] of us.entries()){
   const n=DATA.panels[width+'-'+i].models.joint.counts[4];
   map+='<button class="'+(n?'pos':'warn')+'" aria-label="'+width+' полей, u = '+u+', '+n+' из 16" aria-pressed="'+(w===width&&ui===i)+'" onclick="selectMode('+width+','+i+')">'+n+' / 16</button>';
  }
 }
 show('map',map);
 write('law','p = 0,50 + '+fmt(s.u,2)+' A + '+fmt(.4-s.u,2)+' AB');
 show('found','<span class="badge '+(s.cover?'pos':'warn')+'">'+(s.cover?'Все 8 полей':'Неполное покрытие')+'</span>');
 const both=s.trees[0].nodes[1].kind!==0;
 write('route','Семя 115011 · '+s.offered+' четвёрок в списке · '+(both?'два условия':'одно условие'));
 write('brief',ui===0?
  'При u = 0 каждая четвёрка по отдельности даёт вероятность 50 %. Любое из 35 разбиений восьми важнейших полей на две четвёрки сохраняет произведение AB.':
  'Если известен только A, вероятность меняется от '+pct(.5-s.u)+' до '+pct(.5+s.u)+'. Если известен только B, она равна 50 %. Вместе знаки A и B позволяют различить случаи с вероятностями 10 % и 90 %.');
 reset();stats();
}

function reset(){
 x=s.background.slice();
 for(const j of s.cols)x[j]=1;
 x[s.cols[0]]=-1;x[s.cols[1]]=-1;x[s.cols[5]]=-1;
 paint();
}
function flip(j){
 x[j]*=-1;paint();
 const el=$('f'+j);if(el)el.focus({preventScroll:true});
}
function cell(a,b){
 const t=truth(s,x);
 if(a!==t.a)x[s.cols[0]]*=-1;
 if(b!==t.b)x[s.cols[4]]*=-1;
 paint();
 $('p'+(a>0?1:0)+(b>0?1:0))?.focus({preventScroll:true});
}
function fields(ids,name,v){
 return '<div class="signs"><span class="symbol">'+name+'</span>'+
 ids.map(j=>'<button class="sign '+(x[j]>0?'pos':'neg')+'" id="f'+j+'" aria-label="Изменить x'+j+', сейчас '+sign(x[j])+'" onclick="flip('+j+')"><span>x'+j+'</span>'+sign(x[j])+'</button>').join('')+
 (v===undefined?'':'<span class="product">= '+sign(v)+'</span>')+'</div>';
}
function product(cols){
 return cols.map(j=>'x'+j).join(' · ');
}
function role(cols){
 const same=(a,b)=>a.length===b.length&&a.every(j=>b.includes(j));
 return same(cols,s.cols.slice(0,4))?'A':same(cols,s.cols.slice(4))?'B':'';
}
function condition(n,i){
 const answer=predicate(n,x)>n.cut,as=role(n.cols);
 const cut=Number.isInteger(n.cut)?fmt(n.cut,0):String(n.cut).replace('.',',').replace('-','−');
 return '<div class="node"><b>Q'+(i+1)+'</b><code>'+(as?as+' = ':'')+product(n.cols)+' &gt; '+cut+'</code><span class="badge '+(answer?'pos':'neg')+'">'+(answer?'Да':'Нет')+'</span></div>';
}
function matrix(first,second,cells,selected,truthTable){
 const single=cells.length===2,levels=truthTable?['−1','+1']:['Нет','Да'];
 let out='<div class="matrix" style="grid-template-columns:1fr repeat('+(single?1:2)+',1.25fr)"><span>'+(single?'':'↓ '+first+' / '+second+' →')+'</span>'+
 (single?'<span>Лист</span>':levels.map(z=>'<span>'+second+' '+z+'</span>').join(''));
 for(let i=0;i<cells.length;i++){
  const row=single?i:Math.floor(i/2),col=i%2,active=i===selected?' class="active"':'';
  if(single||!col)out+='<span>'+first+' '+levels[row]+'</span>';
  out+=truthTable?'<button id="p'+row+col+'" aria-label="A '+levels[row]+', B '+levels[col]+', '+pct(cells[i])+'" aria-pressed="'+(selected===i)+'" onclick="cell('+(row?1:-1)+','+(col?1:-1)+')"'+active+'>'+pct(cells[i])+'</button>':'<b'+active+'>'+signed(cells[i],4)+'</b>';
 }
 return out+'</div>';
}
function paint(){
 const t=truth(s,x),out=predict(s,x),first=s.trees[0],nodes=first.nodes.filter(n=>n.kind);
 const ordered=a=>a.slice().sort((i,j)=>i-j);
 show('signals',fields(ordered(s.cols.slice(0,4)),'A',t.a)+fields(ordered(s.cols.slice(4)),'B',t.b));
 const values=[-1,1].flatMap(a=>[-1,1].map(b=>.5+s.u*a+(.4-s.u)*a*b));
 show('probs',matrix('A','B',values,Number(t.a>0)*2+Number(t.b>0),true));
 const outside=Array.from(new Set(nodes.flatMap(n=>n.cols).filter(j=>!s.cols.includes(j))));
 show('conditions',nodes.map(condition).join('')+(outside.length?'<div style="margin-top:7px" class="small">Дополнительные шумовые поля дерева</div>'+fields(outside,''):''));
 show('leaves',matrix('Q1','Q2',first.leaves,out.leaf,false));
 let note=nodes.length===1?'На первом шаге принято одно условие. В таблице показаны оба листа.':
  'Q1 выбирает строку, Q2 — столбец. Условие Q2 одинаково в обеих ветвях.';
 if(s.cover&&!role(nodes[0].cols))note+=' Дерево сгруппировало знаки иначе, сохранив AB.';
 if(!s.cover)note+=' Эта комбинация не охватывает все восемь важных полей.';
 write('pairnote',note);
 show('metrics','<div>Истинная p <b class="true">'+pct(t.p,1)+'</b></div><div>После 1 шага <b>'+pct(sigmoid(s.base+out.delta),1)+'</b></div><div>После 16 шагов <b>'+pct(sigmoid(out.f),1)+'</b></div>');
 const j=s.cols[4],other=x.slice();other[j]*=-1;
 const diff=truth(s,other).p-t.p,learned=sigmoid(predict(s,other).f)-sigmoid(out.f);
 show('effect','При A = <b>'+sign(t.a)+'</b> смена знака x'+j+' меняет B с '+sign(t.b)+' на '+sign(-t.b)+'. Истинное изменение вероятности <b>'+signed(diff*100,1)+' п. п.</b>, прогноз после 16 шагов меняется на <b>'+signed(learned*100,1)+' п. п.</b> <button class="reset" onclick="flip('+j+')">Сменить x'+j+'</button>');
 const supports=sets=>sets.map(ids=>'('+ids.join(', ')+')').join(' и ');
 const screened=s.guided.length?supports(s.guided):'Все 495 четвёрок без дополнительного поиска';
 show('selection','<dt>Первичный поиск</dt><dd>'+screened+'</dd><dt>Номинация пары</dt><dd>'+supports(s.nominees)+'</dd>'+
 '<dt>Принято</dt><dd>'+supports(nodes.map(n=>n.cols))+'</dd>'+
 '<dt>Логит после шага 1</dt><dd>F₀ + ΔF = '+fmt(s.base+out.delta,6)+' при F₀ = '+fmt(s.base,6)+'</dd>'+
 '<dt>После 16 шагов</dt><dd>F = '+fmt(out.f,6)+'</dd>');
}

function stats(){
 const models=panel.models,mode=w+' столбцов · u = '+us[ui]+' · 16 повторов';
 write('riskmode',mode);
 write('freqmode',mode);
 write('bayes','Риск Байеса '+fmt(panel.bayes));
 write('bound','Порог H(0,5 + u) = '+fmt(panel.bound));
 const pos=v=>100*(v-.29)/.42;
 const ticks=[.30,.40,.50,.60,.70];
 show('axis','<div class="plot">'+ticks.map(v=>'<span style="left:'+pos(v)+'%">'+fmt(v,1)+'</span>').join('')+'</div>');
 const lines=ticks.map(v=>'<i style="left:'+pos(v)+'%"></i>').join('')+
 '<i class="mark" style="--k:#354ea0;left:'+pos(panel.bayes)+'%"></i><i class="mark" style="--k:#a43c20;left:'+pos(panel.bound)+'%"></i>';
 const start=k=>'<tr'+(k==='joint'?' class="focus"':'')+'><td><strong>'+label(k)+'</strong></td>';
 let risks='',counts='';
 for(const k of methods){
  const r=models[k];
  const dots=r.risks.map((v,i)=>'<em title="Семя '+(115011+i)+' · '+fmt(v,6)+'" style="left:'+pos(v)+'%;top:'+(16+(i%6)*13.6)+'%"></em>').join('');
  risks+=start(k)+'<td class="graphic"><div class="plot">'+lines+dots+'<b title="Среднее '+fmt(r.mean,6)+'" style="left:'+pos(r.mean)+'%"></b></div></td><td class="num">'+fmt(r.mean,6)+'</td><td class="num">'+fmt(r.cpu,3)+'</td></tr>';
  counts+=start(k)+r.counts.map((v,i)=>v===null?'<td title="Не измерялось">—</td>':'<td><div class="bar'+(i===4?' hit':'')+'" style="--pct:'+(100*v/16)+'%">'+v+'</div></td>').join('')+'</tr>';
 }
 show('riskrows',risks);show('counts',counts);
 const wins=k=>models[k].counts[4]+' из 16';
 const best=methods.reduce((a,b)=>models[a].mean<models[b].mean?a:b);
 write('finding','Число повторов с риском ниже порога у joint — '+wins('joint')+', у greedy — '+wins('greedy')+', у blind — '+wins('blind')+'. Минимальное среднее в этом режиме у '+label(best)+' ('+fmt(models[best].mean,6)+').');
}
const refs={
 prior:'CompactBoostSix · исходный',
 compact:'compact · прежняя 4-я траектория',
 axis:'axis · обычные пороги',
 greedy:'greedy · ограниченная пара',
 contrast:'contrast · взаимодействие',
 nofocus:'nofocus · прежняя 6-я траектория',
 raw:'raw · без температуры и сглаживания',
 cool:'cool · без температуры',
 unsmoothed:'unsmoothed · без сглаживания',
 warm:'warm · температура 4',
 stronger:'stronger · сглаживание 0,25'
};
function real(){
 const k=$('ref').value;
 const observed=Object.entries(DATA.observed).map(([name,v])=>({name,a:v.joint,b:v[k],d:v.joint-v[k]})).sort((a,b)=>a.d-b.d);
 const m=key=>mean(observed.map(r=>r[key]));
 const good=observed.filter(r=>r.d< -1e-12).length,bad=observed.filter(r=>r.d>1e-12).length;
 show('study','Средняя Log Loss у joint <b>'+fmt(m('a'),6)+'</b>, у '+k+' <b>'+fmt(m('b'),6)+'</b>. Разность joint − '+k+' <b style="color:var('+(m('d')>0?'--rust':'--green')+')">'+signed(m('d'),6)+'</b>. Выигрыши joint <b>'+good+'</b>, проигрыши <b>'+bad+'</b>, ничьи <b>'+(26-good-bad)+'</b>.');
 const peak=Math.max(...observed.map(v=>Math.abs(v.d)));
 show('actual',observed.map(r=>'<span>'+r.name+'</span><div class="delta" title="joint '+fmt(r.a,6)+' · '+k+' '+fmt(r.b,6)+'"><b style="--v:'+(50*Math.abs(r.d)/peak)+'%;'+(r.d>0?'left:50%;--k:#a43c20':'right:50%;--k:#00695d')+'"></b></div><span class="number">'+signed(r.d,6)+'</span>').join(''));
}
show('ref',Object.entries(refs).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join(''));
selectMode(100,1);real();
</script></body></html>"""


if __name__ == "__main__":
    main()
