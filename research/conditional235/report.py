"""Results and a post hoc audit of interaction support, readable offline."""
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.official233.report import STYLE, table

OUT = ROOT/"results/235"
NAMES = {"conditional":"Two tests", "pure":"Original path", "fold":"Association only",
         "raw":"Unpooled split", "catboost":"CatBoost", "lightgbm":"LightGBM", "xgboost":"XGBoost"}
LABELS = {"empty":"Missing cells", "small":"Insufficient counts", "fixed":"Only one possible table",
          "coarse":"Threshold unreachable", "weak":"Observed effect too weak",
          "admitted":"Passed, unused", "used":"Used in a tree"}


def data(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def signed(v):
    return f"{v:+.6f}".replace("-","−")


def phases(phase,source):
    rows = [r for r in source if r["phase"]==phase]
    freq = Counter(r["category"] for r in rows)
    first = len(rows)-freq["association"]-freq["missing"]
    possible = first-sum(freq[k] for k in ("empty","small","fixed","coarse"))
    marked = freq["used"]+freq["admitted"]
    title = "Final refits" if phase=="full" else "Validation stage"
    chart = []
    for key,label in LABELS.items():
        n = freq[key]
        if n>0:
            chart.append(f'<div class="count {key}"><span>{label}</span>'
                         f'<div><i style="width:{n/first*100:.3f}%"></i></div><b>{n}</b></div>')
    breakdown = []
    for k in (2,3,4):
        c = Counter(r["category"] for r in rows if int(r["order"])==k)
        admitted = sum(c.values())-c["association"]
        endpoint = sum(c[a] for a in ("weak","admitted","used"))
        breakdown.append([str(k),str(sum(c.values())),str(admitted),str(c["empty"]),str(endpoint),
                          str(c["admitted"]+c["used"])])
    by_order = table(["Order","Proposed","First pass","Missing cells","Feasible","Both pass"],breakdown)
    return f"""<section class="{phase}">
    <h3>{title}</h3>
    <div class="stats"><div><small>Passed association</small><b>{first} / {len(rows)}</b></div>
    <div><small>Feasible at observed margins</small><b>{possible} / {first}</b></div>
    <div><small>Passed both tests</small><b>{marked} / {first}</b></div></div>
    <p>Each of the {first} candidates passing the first test appears in exactly one category.</p>
    <div class="counts">{"".join(chart)}</div>{by_order}
    </section>"""


def intervals():
    effects = {r["rival"]:r for r in data("effects") if r["metric"]=="logloss" and r["panel"]=="all"}
    lines = []
    for k,name in NAMES.items():
        if k=="conditional":
            continue
        r = effects[k]
        lo,hi,d = [float(r[j]) for j in ("adjlow","adjhigh","delta")]
        left = 50+lo/.00022
        width = (hi-lo)/.00022
        mark = 50+d/.00022
        bar = (f'<div class="interval"><i style="left:{left:.4f}%;width:{width:.4f}%"></i>'
               f'<b style="left:{mark:.4f}%"></b></div>')
        a,b = int(r["less"]),int(r["more"])
        lines.append([name,signed(d),bar,f"[{signed(lo)}, {signed(hi)}]",f"{a} / {108-a-b} / {b}"])
    return table(["Two tests minus","Mean","← lower  ·  0  ·  higher →","Adjusted interval","W / T / L"],lines)


def panels(key,caption):
    rec = {r["model"]:r for r in data("means") if r["panel"]==key}
    lines = []
    for k,name in NAMES.items():
        row = [name]
        for field in ("logloss","auc","brier","fraction90","top3","mask_win"):
            v = float(rec[k][field])
            best = min if field in ("logloss","brier","fraction90") else max
            text = f"{v:.6f}" if field=="logloss" else f"{v:.4f}"
            top = best(float(r[field]) for r in rec.values())
            row.append(f"<strong>{text}</strong>" if v==top else text)
        lines.append(row)
    summary = table(["Method","Loss ↓","AUC ↑","Brier ↓","Share ↓","Top 3 ↑","Masking ↑"],lines)
    return f'<section class="{key}"><h3>{caption}</h3>{summary}</section>'


def changed():
    records = {(r["task"],r["model"]):float(r["logloss"]) for r in data("tasks")}
    diffs = [(v-records[t,"pure"],t) for (t,m),v in records.items() if m=="conditional"]
    lines = []
    for d,t in sorted(diffs):
        if abs(d)>1e-12:
            lines.append([escape(t),f'{records[t,"pure"]:.6f}',f'{records[t,"conditional"]:.6f}',signed(d)])
    return table(["Source","Original path","Two tests","Difference"],lines)


def synthetic():
    rows = [json.loads(s) for s in (OUT/"screens.jsonl").read_bytes().splitlines()]
    previous = [json.loads(s) for s in (OUT.parent/"234/runs.jsonl").read_bytes().splitlines()]
    lines = []
    for key,name in zip(("five","pair","shift","additive","null"),
                        ("Four signs + modifier","Two signs + modifier","Shifted cuts","Additive","Noise"),strict=True):
        row = [name]
        for phase in ("inner","full"):
            row.append(str(sum(r["trace"][phase]["screen"]["passed"] for r in previous
                               if r["model"]=="fold" and r["case"]==key)))
            row.append(str(sum(r["passed"] for r in rows if r["case"]==key and r["phase"]==phase)))
        lines.append(row)
    return table(["Law","Inner · first","Inner · both","Full · first","Full · both"],lines)


def render():
    support = data("support")
    final = phases("full",support)
    inner = phases("inner",support)
    panels_html = "".join(panels(*v) for v in (("all","All 108 tasks"),("develop","Development panel"),
                                               ("transfer","Historical transfer panel")))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>When can a tree confirm an interaction? · BoostPaths 235</title>
<style>{STYLE}{EXTRA}</style>
<body><header><span>BOOSTPATHS &nbsp; / &nbsp; 235</span><span>INTERACTION TESTS</span></header>
<main><h1>When can a tree confirm an interaction?</h1>
<p class="intro">Compared with the original path, the two-test model changed log loss on
10 of 108 previously evaluated tasks. Five improved and five got worse.
All six adjusted intervals include zero.</p>
<p>The search proposes one product of two to four signs for a boosting path. A first test checks
association with the target. A second asks whether the binary table contains a highest-order
logit interaction after allowing all lower orders. Both use the same confirmation rows, held apart from the search.</p>
<h2>Where did the proposals go?</h2>
<p>Two splits per source give 216 fits. An interaction is first proposed during validation,
then selected afresh during final fitting. Switch between those two stages.</p>
<div role="group" aria-label="Fitting stage">
<input id="full" type="radio" name="stage" checked><label for="full">Final refits</label>
<input id="inner" type="radio" name="stage"><label for="inner">Validation stage</label>
{final}{inner}</div>
<p>In every final four-field proposal that passed the first test, at least one of the
16 cells was empty. Even perfect parity cannot pass the conditional test on that design.</p>
<details><summary>What makes a decision feasible?</summary>
<p>The analysis of support was added after the protocol was fixed. It did not affect training.
Even with all cells present, holding lower-order counts fixed can leave only one possible table.
Sometimes several tables remain but none can pass both tests. We checked the most favorable
endpoint using integer counts.</p>
<p>At a one-sided threshold of 0.005 the smallest possible confirmation sizes are 13, 16 and
24 rows for two, three and four fields, respectively. These lower bounds assume the best
cell counts and labels. They say nothing about typical power.</p></details>
<h2>Do predictions improve?</h2>
<p>Paired log loss differences across 108 sources. Negative values favor the two-test model.
The dot marks the mean and the segment spans the two-sided interval with Bonferroni correction
for six comparisons. The vertical line is zero.</p>
{intervals()}
<p>W / T / L counts wins, ties and losses. The mean is lower than CatBoost’s,
but CatBoost wins on 62 tasks. Both measurements use the same test splits.</p>
<details><summary>All changes from the original path</summary>{changed()}</details>
<h2>Prediction and interpretation</h2>
<div role="group" aria-label="Source panel">
<input id="all" type="radio" name="panel" checked><label for="all">All</label>
<input id="develop" type="radio" name="panel"><label for="develop">Development</label>
<input id="transfer" type="radio" name="panel"><label for="transfer">Transfer</label>
{panels_html}</div>
<p>Share measures the fraction of groups accounting for 90% of absolute attribution mass.
Top 3 measures overlap across fits. Masking compares the effects of replacing highly ranked
groups with replacing random groups. These are descriptive diagnostics of model behavior.</p>
<h2>What did the second test fix?</h2>
<p>Each entry counts accepted proposals out of 16 on previously generated data from study 234.
All admissions on the additive law disappear while centered products survive.
The test cannot retrieve a signal missed by the search.</p>
{synthetic()}
<footer>BoostPaths 235 · Four path variants fitted on identical splits · Library results from
study 232 · Six paths of up to 768 rounds · Previously examined sources · No fresh external validation
or comparison on equal processor time.</footer></main></body></html>
""".encode()


EXTRA = """
#full:checked~.full,#inner:checked~.inner,#all:checked~.all,
#develop:checked~.develop,#transfer:checked~.transfer{display:block}
label{display:inline-block;padding:6px 0}
.stats{border-bottom:1px solid var(--line)}
.counts{padding:10px 0 12px;background:white}
.count{display:grid;grid-template-columns:235px 1fr 54px;gap:8px;align-items:center;font-size:16px;margin:6px 14px}
.count div{background:#edf1f1}.count i{display:block;height:16px;background:#627b8a}
.count b{text-align:right}.empty i,.small i{background:var(--rust)}
.used i,.admitted i{background:var(--teal)}.used{color:var(--teal);font-weight:bold}
.interval{position:relative;min-width:195px;height:24px;
background:linear-gradient(90deg,transparent 49.7%,#7f9097 49.7%,#7f9097 50.3%,transparent 50.3%)}
.interval i,.interval b{position:absolute;background:var(--teal);top:11px;height:2px}
.interval b{width:9px;height:9px;top:7px;transform:translateX(-50%);border-radius:100%}
@media(max-width:720px){.count{grid-template-columns:153px 1fr 30px;margin:5px;font-size:13px}}
@media print{.counts,tr{break-inside:avoid}.counts,.interval{print-color-adjust:exact}section{break-before:auto}}
"""


if __name__=="__main__":
    path = OUT/"Conditional.html"
    body = render()
    if not path.exists():
        with path.open("xb") as file:
            file.write(body)
    if path.read_bytes()!=body:
        raise ValueError("Archived HTML differs")
    print("235 verified Conditional.html",len(body),"bytes")
