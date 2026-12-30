"""Study 240. A standalone illustration and audited model comparisons."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.official233.report import STYLE, table

OUT = ROOT / "results/240"
MODELS = {"axis":"Original", "shrink":"Both paths", "lattice":"Fourth only",
          "diagonal":"Diagonal", "cube":"Neighbors",
          "catboost":"CatBoost", "lightgbm":"LightGBM", "xgboost":"XGBoost"}
TASKS = {"jannis":"Jannis", "fires":"Fires", "trees":"Trees"}
DEMO = """<h2>One update on a two-bit table</h2>
<p>Choose an accepted correction pattern. Each cell has the same curvature mass H in this example.
The two neighbors of a cell differ from it in exactly one bit. Start with one synchronous step,
then project each value onto the segment from zero to the original correction.</p>
<div class="controls">
<label>Pattern <select id="pattern">
<option value="parity">XOR</option><option value="axis">Single threshold</option>
<option value="mixed">Unequal sizes</option><option value="constant">Constant</option>
<option value="hole">One rollback</option></select></label>
<label>H = <output id="mass">12</output>
<input id="h" type="range" min="1" max="48" step="1" value="12"></label>
</div>
<div class="grids" id="grids"></div>
<p id="message" aria-live="polite"></p>
<details><summary>How to read the example</summary>
<p>Rows and columns are the two binary tests. All numbers are corrections in logit units after
applying the learning rate. Edge energy sums squared differences along the four sides of the square.
Its reduction need not improve held-out performance. The controls change this example only.</p>
<p>The middle grid uses H times the accepted value divided by H + 8. The right grid adds
four times the two neighboring values to the numerator, then clips to the permitted segment.
All zero corrections stay zero. On pure XOR the retained multiplier is max(0, (H − 8)/(H + 8)).</p></details>
<script>
"use strict";
const el=id=>document.getElementById(id);
const patterns={parity:[.2,-.2,-.2,.2],axis:[.2,.2,-.2,-.2],mixed:[.3,.14,-.2,.025],
                constant:[.2,.2,.2,.2],hole:[.18,.2,.2,0]};
const edges=[[0,1],[0,2],[1,3],[2,3]];
function energy(x){return edges.reduce((a,[i,j])=>a+(x[i]-x[j])**2,0)}
function grid(label,x){
 let dom='<div><b>'+label+'</b><div class="cells">';
 for (const v of x)dom+='<div class="'+(v>0?'plus':v<0?'minus':'zero')+'">'+
 (v>0?'+':'')+v.toFixed(3)+'</div>';
 return dom+'</div><small>Energy '+energy(x).toFixed(5)+'</small></div>';
}
function change(){
 const h=Number(el('h').value),r=patterns[el('pattern').value];
 el('mass').textContent=h;
 const diag=r.map(v=>h*v/(h+8));
 const cube=r.map((v,i)=>{
   const q=(h*v+4*(r[i^1]+r[i^2]))/(h+8);
   return Math.min(Math.max(0,v),Math.max(Math.min(0,v),q));
 });
 el('grids').innerHTML=grid('Accepted',r)+grid('Diagonal',diag)+grid('Neighbors',cube);
 const bound=.5*h*r.reduce((s,v,i)=>s+(v-cube[i])**2,0);
 el('message').textContent='The neighbor step reduced energy by '+(energy(r)-energy(cube)).toFixed(5)
 +'. The guaranteed minimum reduction is '+bound.toFixed(5)+'.';
}
el('h').addEventListener('input',change);
el('pattern').addEventListener('change',change);
change();
</script>"""
CSS = """.grids{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:24px}
.grids small{font-weight:600}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
.controls input{vertical-align:middle;accent-color:var(--teal)}select{font:inherit;color:var(--ink);padding:4px}
.cells{display:grid;grid-template-columns:repeat(2,1fr);gap:3px;margin:9px 0}
.cells div{text-align:center;padding:13px 0;font-weight:600;font-size:19px}
.plus{background:#d9efe8;color:var(--teal)}.minus{background:#f9e3da;color:var(--rust)}.zero{background:#e8eeed}
@media(max-width:680px){.grids{gap:8px}.cells{gap:1px}.cells div{font-size:clamp(10px,3vw,16px);padding:14px 0}
.grids small{font-size:12px}.grids b{font-size:14px}table{font-size:12px}th,td{padding:7px 5px}}"""


def read(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def comparison(rows, header, names):
    body = []
    for model,label in MODELS.items():
        fields = [label]
        for col in names:
            score = float(rows[model,col]["logloss"])
            best = min(float(rows[m,col]["logloss"]) for m in MODELS)
            cell = f"{score:.6f}"
            fields.append("<strong>"+cell+"</strong>" if score==best else cell)
        body.append(fields)
    return table(["Log loss",*header],body)


def render():
    means = {(z["model"],z["panel"]):z for z in read("means")}
    shift = {(z["model"],z["task"]):z for z in read("shift")}
    effects = [r for r in read("effects") if r["metric"]=="logloss" and r["panel"]=="all"]
    top = min(MODELS,key=lambda m:float(means[m,"all"]["logloss"]))
    n = sum(float(r["adjhigh"])<0 for r in effects)
    diff = {(r["model"],r["rival"]):r for r in effects}
    def delta(m):
        return f'{float(diff["cube",m]["delta"]):+.6f}'
    gap = []
    for r in effects:
        gap.append([MODELS[r["model"]],MODELS[r["rival"]],r["less"]+"/"+r["more"],
                    *(f"{float(r[k]):+.6f}" for k in ("delta","adjlow","adjhigh"))])
    contrasts = table(["Model","Rival","W / L","Difference","Lower","Upper"],gap)
    metrics = ["brier","auc","fraction90","top3","mask_win"]
    perf = table(["Method","Brier ↓","AUC ↑","Share ↓","Top 3 ↑","Mask ↑"],
                 [[label,*[f'{float(means[m,"all"][k]):.5f}' for k in metrics]]
                  for m,label in MODELS.items()])
    stats = []
    for m in ("diagonal","cube"):
        part = [r for r in read("choices") if r["model"]==m and r["phase"]=="full"
                and r["path"]=="lattice" and r["task"] not in TASKS]
        def total(k):
            return sum(float(r[k]) for r in part)
        stats.append([MODELS[m],f'{int(total("accepted")):,}',f'{int(total("survived")):,}',
                      f'{total("energy"):,.1f}',f'{total("after"):,.1f}',f'{total("cost")/2:,.1f}'])
    audit = table(["Mode","Accepted","Retained","Energy before","After","Cost / 2"],stats)
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neighboring leaf updates · BoostPaths 240</title><style>{STYLE}{CSS}</style><body>
<header><span>BOOSTPATHS</span><span>STUDY 240 · BINARY CLASSIFICATION</span></header>
<h1>Should neighboring leaves share a correction?</h1>
<p class="intro">The smallest mean log loss on 108 familiar tasks belongs to {MODELS[top]}.
The neighbor update changes mean loss by {delta("diagonal")} versus independent damping
and {delta("lattice")} versus refining the fourth path alone.</p>
<p>The original six paths provide the baseline. The “Both paths” variant revisits the leaves on paths two
and four. The remaining three variants change only the fourth path before weighting.
Both smoothing rules reuse the same leaf addresses at each step.</p>
{DEMO}
<h2>Mean test loss on 108 tasks</h2>
{comparison(means, ["All 108","Large 23","At limit 7","Other 16"],["all","large","cap","rest"])}
<p>Each task averages two fits. The 23 large tasks had at least ten thousand training rows before
subsampling. On seven, an earlier model gave more than half of its average weight to paths
that evaluated all 768 rounds. The other sixteen complete the large subset.</p>
<h3>Paired task differences</h3>
<p>Subtract the rival from the first method. Negative values favor the first method.
Bonferroni-adjusted intervals for log loss have an upper endpoint below zero in {n} of 10 comparisons.
All tasks have been used in earlier studies.</p>{contrasts}
<details><summary>Energy and retention of corrections</summary>{audit}
<p>Sums cover fourth-path tables from 216 full refits per variant. The guarantee applies to each
neighbor step on its own table. After the first update the variants may select different structures
and different path lengths. Totals across variants therefore describe different sets of corrections.</p></details>
<details><summary>Probabilities and feature contributions</summary>{perf}
<p>Share measures the fraction of features covering 90% of absolute attribution. Top 3 compares
two fits. Mask compares replacing the leading triple to replacing random triples.</p></details>
<h2>Three additional sources</h2>
{comparison(shift, list(TASKS.values()),list(TASKS))}
<p>Fires and Trees denote CanadaFiresD and aztrees3. The controls use the extended library search
from Study 239. These results average held-out blocks within each task.</p>
<footer>All sources informed model development. Library scores are archived.
This study does not match training time or establish generalization to unseen sources.</footer>
</body></html>
""".encode("utf-8")


if __name__=="__main__":
    path = OUT/"Cube.html"
    if sys.argv[1:]==["--write"] and not path.exists():
        path.write_bytes(render())
    if sys.argv[1:] not in ([],["--write"]) or path.read_bytes()!=render():
        raise SystemExit("240 report mismatch")
