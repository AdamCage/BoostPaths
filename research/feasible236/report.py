"""Stand-alone results for the search with design constraints."""
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.official233.report import STYLE, table


OUT = ROOT/"results/236"
MODES = {"conditional":"Two tests (235)","repair":"Feasible Newton",
         "contrast":"Two deviances","multi":"Three grids"}
NAMES = {**MODES,"pure":"Original path (232)","catboost":"CatBoost",
         "lightgbm":"LightGBM","xgboost":"XGBoost"}
LAWS = {"center":"Centered","right":"All +0.45","left":"All −0.45",
        "random":"Separate shifts","additive":"Additive","null":"No signal"}


def data(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def signed(v):
    if v==0:
        return "0"
    digits = 9 if abs(v)<5.e-7 else 6
    return f"{v:+.{digits}f}".replace("-","−")


def comparisons():
    e = {r["rival"]:r for r in data("effects") if r["metric"]=="logloss" and r["panel"]=="all"}
    score = {(r["task"],r["model"]):float(r["logloss"]) for r in data("tasks")}
    lines = []
    for k,name in NAMES.items():
        if k=="multi":
            continue
        r = e[k]
        lo,hi,d = [float(r[j]) for j in ("adjlow","adjhigh","delta")]
        m = median(x-score[t,k] for (t,a),x in score.items() if a=="multi")
        a,b = int(r["less"]),int(r["more"])
        lines.append([name,signed(d),signed(m),f"[{signed(lo)}, {signed(hi)}]",f"{a} / {108-a-b} / {b}"])
    return table(["Three grids minus","Mean","Median","Adjusted interval","W / T / L"],lines),e


def phases(phase):
    records = [r for r in data("choices") if r["phase"]==phase]
    lines = []
    orders = Counter()
    for m in MODES:
        items = [r for r in records if r["model"]==m]
        def count(k):
            return sum(int(r[k]) for r in items)
        winners = [r for r in items if int(r["accepted"])]
        orders.update((m,r["k"]) for r in winners)
        lines.append([MODES[m],str(sum(int(r["k"])>0 for r in items)),str(count("first")),
                      str(len(winners)),str(sum(int(r["selected"])>0 for r in items)),
                      str(count("selected")),str(count("after"))])
    t = table(["Method","Proposed","First pass","Both pass","Ever used","Split wins","Continued"],lines)
    breakdown = table(["Accepted by order","Two fields","Three fields","Four fields"],
                      [[title,*[str(orders[m,str(k)]) for k in (2,3,4)]] for m,title in MODES.items()])
    return f'<section class="{phase}">{t}{breakdown}</section>'


def overview(panel):
    records = {r["model"]:r for r in data("means") if r["panel"]==panel}
    lines = []
    for m,name in NAMES.items():
        row = [name]
        for field in ("logloss","auc","brier","fraction90","top3","mask_win"):
            v = float(records[m][field])
            best = min if field in ("logloss","brier","fraction90") else max
            text = f"{v:.6f}" if field=="logloss" else f"{v:.4f}"
            top = best(float(r[field]) for r in records.values())
            row.append(f"<strong>{text}</strong>" if v==top else text)
        lines.append(row)
    summary = table(["Method","Loss ↓","AUC ↑","Brier ↓","Share ↓","Top 3 ↑","Masking ↑"],lines)
    return f'<section class="{panel}">{summary}</section>'


def recoveries():
    runs = [json.loads(s) for s in (OUT/"synthetic.jsonl").read_bytes().splitlines()]
    result = []
    for m in ("conditional","multi"):
        block = []
        for key in list(LAWS)[:4]:
            selected = [r for r in runs if r["law"]==key and r["model"]==m]
            marks = []
            for r in selected:
                label = "found" if r["hit"] else "other" if r["accepted"] else "miss"
                tip = str(r["seed"])+" · "+label
                marks.append(f'<i class="{label}" title="{escape(tip)}"></i>')
            hits = sum(r["hit"] for r in selected)
            block.append(f'<div class="strip"><span>{LAWS[key]}</span><div>{"".join(marks)}</div>'
                         f'<b>{hits}/16</b></div>')
        result.append(f'<div><h3>{MODES[m]}</h3>{"".join(block)}</div>')
    return '<div class="map">'+"".join(result)+'</div>'


def laws():
    scores = {(r["law"],r["model"]):r for r in data("laws")}
    out = []
    for law,name in LAWS.items():
        lines = []
        for mode,caption in MODES.items():
            r = scores[law,mode]
            hits = str(round(float(r["hit"])*16)) if law not in ("additive","null") else "—"
            lines.append([caption,str(round(float(r["accepted"])*16)),hits,
                          *[f"{float(r[k]):.5f}" for k in ("risk","error","native_error","cpu")]])
        t = table([name,"Passed","Recovered","Risk ↓","L1 · 6 ↓","L1 · 128 ↓","CPU s"],lines)
        out.append(f'<details><summary>{name}</summary>{t}</details>')
    return "".join(out)


def render():
    t,e = comparisons()
    d = signed(float(e["conditional"]["delta"]))
    n = sum(float(r["adjhigh"])<0 for r in e.values())
    panels = "".join(overview(k) for k in ("all","develop","transfer"))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which thresholds can be tested? · BoostPaths 236</title>
<style>{STYLE}{EXTRA}</style>
<body><header><span>BOOSTPATHS &nbsp; / &nbsp; 236</span><span>SEARCH &amp; VALIDATION</span></header>
<main><h1>Which thresholds can be tested?</h1>
<p class="intro">Starting from three grids improved recovery when all four hidden thresholds
moved together. With independent shifts the original and new searches each recovered five
sets of fields out of 16.</p>
<p>The search now checks cell counts before proposing a split. It can move thresholds to
find a table where an interaction test could succeed. Only the single winning combination
is checked against the confirmation labels.</p>
<h2>Did the search find all four fields?</h2>
<p>Each square represents one final fit. The columns follow the same 16 seeds in both panels.</p>
{recoveries()}
<div class="legend"><span><i class="found"></i>Exact set</span><span><i class="other"></i>Different set</span>
<span><i class="miss"></i>No admission</span></div>
<p>The synthetic logit equals 1.5 times the product of four signs. The other 124 columns carry
no signal. The separate shifts are uniform between −0.65 and 0.65. Recovery measures the set
of fields, regardless of small errors in their cut values.</p>
<h2>Primary comparison on 108 real tasks</h2>
<div class="stats"><div><small>Mean loss change vs. 235</small><b>{d}</b></div>
<div><small>Lower loss vs. CatBoost</small><b>{e["catboost"]["less"]} / 108</b></div>
<div><small>Adjusted upper bounds below zero</small><b>{n} / 7</b></div></div>
{t}
<p>Negative differences favor three grids. W / T / L counts wins, ties and losses after averaging
two fits for each source. The paired t intervals use Bonferroni correction for seven comparisons.
The original path and library scores are archived measurements on the same splits.</p>
<div role="group" aria-label="Real data panel">
<input id="all" type="radio" name="panel" checked><label for="all">All tasks</label>
<input id="develop" type="radio" name="panel"><label for="develop">Development</label>
<input id="transfer" type="radio" name="panel"><label for="transfer">Transfer</label>
{panels}</div>
<p>Share is the fraction of groups accounting for 90% of attribution magnitude. Top 3
measures overlap across fits. Masking measures the effect of replacing highly ranked
groups relative to random triples. These measures describe model behavior.</p>
<h2>From proposal to split</h2>
<div role="group" aria-label="Search stage">
<input id="full" type="radio" name="stage" checked><label for="full">Final refits</label>
<input id="inner" type="radio" name="stage"><label for="inner">Validation stage</label>
{phases("full")}{phases("inner")}</div>
<p>Counts up to “Ever used” refer to 216 fits. Split wins count boosting rounds in which
the product beat an ordinary threshold. Continued counts wins with at least one later test.</p>
<details><summary>What changes across the four searches?</summary>
<p>The first method checks association and highest-order interaction only after threshold search.
Feasible Newton adds a support condition during search. Two deviances also changes the ranking
to the weaker evidence for association or interaction. Three grids starts near 50%, 30% and 70%
of the bin scale. Every method uses 160 signature trials and up to 24 threshold refinements.
Three grids scans pairs three times. Processor time can differ.</p></details>
<h2>Synthetic results by law</h2>
<p>All 16 seeds are included. Risk is expected log loss at known probabilities. L1 compares
contributions with the generating function, either for six groups or 128 individual fields.
Reported processor time covers fitting. The six laws share feature matrices within seeds.</p>
{laws()}
<footer>BoostPaths 236 · 216 real-data jobs and 384 synthetic fits. All real tasks have been
evaluated previously. This comparison does not establish performance on fresh external data
or at equal processor time.</footer></main></body></html>
""".encode()


EXTRA = """
#full:checked~.full,#inner:checked~.inner,#all:checked~.all,
#develop:checked~.develop,#transfer:checked~.transfer{display:block}
label{display:inline-block;padding:6px 0}
.map{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:26px}
.map>div{background:white;padding:13px 15px;border-top:2px solid var(--teal)}
.map h3{margin:0 0 12px}.strip{display:grid;grid-template-columns:115px 1fr 48px;align-items:center;
gap:7px;margin:9px 0;font-size:15px}.strip b{text-align:right}
.strip div{display:grid;grid-template-columns:repeat(16,1fr);gap:3px}
.strip i{display:block;height:19px}
.legend{display:flex;flex-wrap:wrap;gap:6px 24px;font-size:15px;margin:12px 0 18px}
.legend i{display:inline-block;width:14px;height:14px;margin-right:6px;vertical-align:-2px}
.found{background:var(--teal)}.miss{background:#d9e1e4}.other{background:#c56434}
@media(max-width:930px){.map{grid-template-columns:1fr;gap:12px}.strip i{height:16px}}
@media(max-width:480px){.strip{grid-template-columns:96px 1fr 39px;font-size:13px}.strip div{gap:2px}
.map>div{padding:10px 6px}}
@media print{.map,tr{break-inside:avoid}.map,.legend{print-color-adjust:exact}section{break-before:auto}}
"""


if __name__=="__main__":
    path = OUT/"Feasible.html"
    body = render()
    if not path.exists():
        with path.open("xb") as file:
            file.write(body)
    if path.read_bytes()!=body:
        raise ValueError("Archived HTML differs")
    print("236 verified Feasible.html",len(body),"bytes")
