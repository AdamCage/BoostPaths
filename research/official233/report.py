"""Self-contained empirical supplement. Uses no browser scripts or network resources."""
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean
import sys

OUT = Path(__file__).resolve().parents[2]/"results/233"
TASKS = {"dota":"Dota 2", "scania":"Scania APS", "cellquality":"Cell segmentation"}
NAMES = {"pure":"SubspacePathBoost", "catboost":"CatBoost", "lightgbm":"LightGBM", "xgboost":"XGBoost"}
LABELS = {"logloss":"Log loss ↓", "brier":"Brier ↓", "auc":"ROC AUC ↑",
          "fraction90":"Fraction for 90% ↓", "top3":"Top 3 overlap ↑", "mask_win":"Masking score ↑"}
EXPLAIN = ("fraction90","top3","mask_win")


def data(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers,lines):
    top = "".join(f"<th scope=col>{escape(h)}</th>" for h in headers)
    body = []
    for line in lines:
        cells = "".join("<td>"+v+"</td>" for v in line[1:])
        body.append(f"<tr><th scope=row>{line[0]}</th>{cells}</tr>")
    return f'<div class="scroll"><table><thead><tr>{top}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def comparison(phase,records,means,metric):
    up = metric in ("auc","top3","mask_win")
    def score(t,m):
        return float((means[phase,m] if t=="avg" else records[phase,t,m])[metric])
    lines = []
    for m in NAMES:
        cells = [NAMES[m]]
        for t in (*TASKS,"avg"):
            x = score(t,m)
            best = (max if up else min)(score(t,k) for k in NAMES)
            field = f"{x:.6f}"
            cells.append(f"<strong>{field}</strong>" if x==best else field)
        lines.append(cells)
    return table([LABELS[metric],*TASKS.values(),"Task mean"],lines)


def gaps(phase,records):
    d = {(t,m):float(records[phase,t,"pure"]["logloss"])-float(records[phase,t,m]["logloss"])
         for t in TASKS for m in NAMES if m!="pure"}
    cells = []
    for t,name in TASKS.items():
        row = [name]
        for m in list(NAMES)[1:]:
            delta = d[t,m]
            cl = "win" if delta<0. else "loss" if delta>0. else ""
            row.append(f'<span class="{cl}">{delta:+.6f}</span>')
        cells.append(row)
    wins = sum(v<0. for v in d.values())
    return wins, table(["Difference",*list(NAMES.values())[1:]],cells)


def cost_summary(phase,records,runs):
    results = []
    for m in NAMES:
        key = m if m=="pure" else phase+"_"+m
        totals = [f'{r["records"][key]["cost"]:,}' for r in runs if r["task"]=="scania"]
        row = records[phase,"scania",m]
        results.append([NAMES[m], f'{float(row["fp"]):.1f}',f'{float(row["fn"]):.1f}', *totals,
                        f'{float(row["cost"]):,.0f}'])
    return table(["Scania APS","Mean FP","Mean FN","Cost, run 1","Cost, run 2","Mean cost"],results)


def panel(phase,caption,records,means,runs):
    wins,differences = gaps(phase,records)
    leader = min(NAMES,key=lambda m:float(means[phase,m]["logloss"]))
    rank = float(means[phase,"pure"]["rank"])
    cost = cost_summary(phase,records,runs)
    explain = "".join(comparison(phase,records,means,k) for k in EXPLAIN)
    return f"""<section class="{phase}">
    <h2>{caption}</h2><div class="stats">
    <div><small>Lower loss than a library</small><b>{wins} of 9</b></div>
    <div><small>Mean rank of our model</small><b>{rank:.2f} / 4</b></div>
    <div><small>Lowest mean loss</small><b>{NAMES[leader]}</b></div></div>
    {comparison(phase,records,means,"logloss")}
    <p>Bold values mark the best score in each column. Each task carries the same weight.
    Each test set is scored twice, using two different validation splits of the training set.</p>
    <h3>Where does the difference come from?</h3>
    <p>Test log loss of SubspacePathBoost minus the library score. A negative value favors our model.</p>
    {differences}
    <details><summary>Ranking and probability errors</summary>{comparison(phase,records,means,"auc")}
    {comparison(phase,records,means,"brier")}</details>
    <details><summary>Scania costs at a fixed threshold</summary>
    <p>Predict positive if p &gt; 1/51. A false positive costs 10 units and a false negative costs 500.
    This asymmetric decision rule is evaluated separately from the primary comparison.</p>{cost}
    <p>Relative to CatBoost, the candidate incurs 228 extra false positives but avoids 5.5 false negatives
    on average. The net saving is 470 units. CatBoost is less costly on the first run.</p></details>
    <details><summary>Feature attribution diagnostics</summary>
    <p>All methods use the same permutation protocol on 32 test examples per task. The first metric
    measures the fraction of features covering 90% of absolute attribution. The second measures the
    overlap between the three leading features across fits. The third compares masking those features
    to masking random triples. These measures cannot establish human comprehension.</p>
    {explain}<p>Only one of the 32 Scania examples is positive. Feature replacements can produce
    invalid teams, impossible sensor combinations or inconsistent image measurements.</p></details>
    </section>"""


def render():
    runs = [json.loads(s) for s in (OUT/"runs.jsonl").read_bytes().splitlines()]
    records = {(r["phase"],r["task"],r["model"]):r for r in data("tasks")}
    means = {(r["phase"],r["model"]):r for r in data("means")}
    budgets = data("budget")
    won = sum(r["met"]=="True" for r in budgets)
    error = max(r["records"]["pure"]["attribution"]["group_error"] for r in runs)
    summary = table(["Source","Training rows","Test rows","Test positives","Columns"], [
        [TASKS[r["task"]],*(f'{r["meta"][k]:,}' for k in ("n_train","n_test","test_positive","features"))]
        for r in runs[::2]])
    path_weights = table(["Source","Seed","Two-bit path","Additive start","Other four paths"],[
        [TASKS[r["task"]],str(r["seed"]),f'{w[3]:.2%}',f'{w[4]:.2%}',f'{1.-w[3]-w[4]:.2%}']
        for r in runs for w in [r["records"]["pure"]["weights"]]])
    coverage = table(["Source","Seed","Active columns","Rounds","Pairs missed","Quartets missed"],[
        [TASKS[a["task"]],a["seed"],a["active"],a["rounds"],
         f'{int(a["never"])/int(a["possible"]):.2%}', f'{int(b["never"])/int(b["possible"]):.2%}']
        for a,b in zip(data("coverage")[::2],data("coverage")[1::2],strict=True)])
    times = table(["Task and seed","Library","Candidates","New in top 6","Target (s)","Credited (s)","Total (s)"],[
        [TASKS[r["task"]]+" · "+r["seed"], NAMES[r["model"]], r["trials"],r["novel"],
         *(f'{float(r[k]):.3f}' for k in ("budget","counted","actual"))] for r in budgets])
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Three held-out tests · BoostPaths 233</title><style>{STYLE}</style>
<body><header><span>BOOSTPATHS &nbsp; / &nbsp; 233</span><span>EMPIRICAL SUPPLEMENT</span></header>
<main><h1>Three held-out tests</h1>
<p class="intro">All three libraries achieved lower log loss on every test set. The result
held under both library search policies.</p>
<p>The candidate was fixed after study 232. It integrates local split orders and four-way interactions
on one of six boosting paths. Its predictions stay the same in both comparisons. Use the controls
to change the search policy for the libraries.</p>
<div class="switch" role="group" aria-label="Library search policy">
<input type="radio" name="mode" id="tuned" checked><label for="tuned">CPU budget</label>
<input type="radio" name="mode" id="fixed"><label for="fixed">First six settings</label>
{panel("tuned","Primary comparison",records,means,runs)}
{panel("fixed","Fixed search control",records,means,runs)}
</div>
<h2>How much weight did the new path receive?</h2>
<p>The trajectory with four-child transitions received less than 0.25% of the ensemble weight
on Dota 2, compared with about a quarter on Scania. These are weights used to combine logits.
They do not measure the contribution of any individual interaction to the test loss.</p>
<details><summary>Weights by run</summary>{path_weights}</details>
<details><summary>Did the same tree ever have access to all four columns?</summary>
<p>After inspecting the scores, we reconstructed the random candidate lists for path four.
Only 24 active columns were offered per round. Every pair occurred together at least once.
The table gives the fraction of all possible subsets that never occurred together in one list.</p>
{coverage}
<p>Presence on a list does not imply selection. We do not know which subsets matter on these tasks.
These counts describe the search space and cannot, by themselves, explain the performance gap.</p></details>
<h2>How much tuning did each library get?</h2>
<p><strong>{won} of 18</strong> library searches reached the target CPU time. The target includes
fitting the candidate and compiling its prediction tables. A library always evaluates at least six settings.
Only validation fits and the final six selected refits count toward its target. The last trial can overshoot.
Total CPU also includes discarded refits and search overhead.</p>
<details><summary>CPU ledger for all 18 searches</summary>{times}</details>
<h2>What the tests cover</h2>{summary}
<p>Each source has one published test set. Training portions were familiar from previous work.
Test labels were public and their counts were checked before the study. We found no identical feature profiles
across the train and test splits. Repeated participants, vehicles and image batches cannot be ruled out.</p>
<p>The reference-based Shapley values of our model reconstructed the logit with a maximum absolute
error of {error:.2e}. The shared permutation comparison above uses a separate approximation.</p>
<footer>Study 233 · The prespecified criterion requires all nine loss comparisons and all eighteen
budget checks to pass. Three sources cannot establish superiority across tabular data.</footer>
</main></body></html>
""".encode()

STYLE = """
*{box-sizing:border-box}
:root{--ink:#172e3e;--muted:#415b69;--line:#c8d7dc;--teal:#086654;--rust:#954225}
body{margin:0 auto;padding:36px 40px 48px;max-width:1070px;background:#f8f8f4;color:var(--ink);
font:17px/1.5 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}
header{display:flex;justify-content:space-between;font-size:13px;font-weight:650;letter-spacing:1.6px;
border-bottom:2px solid;color:var(--teal);padding-bottom:12px}
h1,h2,h3{font-family:Georgia,serif;font-weight:normal;line-height:1.14}
h1{font-size:clamp(38px,5vw,62px);margin:26px 0 15px}
h2{font-size:31px;margin:32px 0 14px}
h3{font-size:24px;margin:28px 0 12px}
p{margin:12px 0 18px;max-width:87ch}
.intro{font-size:22px;max-width:72ch;color:var(--teal);font-weight:600;line-height:1.35}
small{display:block;color:var(--muted);font-size:15px}
.scroll{overflow:auto;margin:12px 0}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:15px}
tr{border-bottom:1px solid var(--line);background:white}
thead tr{background:#e8eeed}
th,td{text-align:right;padding:10px 14px}
th:first-child{text-align:left}
.win,.loss{display:inline-block;min-width:106px;text-align:center;padding:4px 8px}
.win{background:#d9efe8;color:var(--teal)}.loss{background:#f9e3da;color:var(--rust)}
strong{color:var(--teal)}td strong{text-decoration:underline;text-underline-offset:3px}
input[type=radio]{accent-color:var(--teal);margin:0 6px 0 0}
label{cursor:pointer;white-space:nowrap;margin-right:20px}
input:checked+label{color:var(--teal);font-weight:650}
section{display:none}
#tuned:checked~.tuned,#fixed:checked~.fixed{display:block}
.stats{display:grid;grid-template-columns:repeat(3,1fr);padding:16px 0;border-top:1px solid var(--line)}
.stats b{font-size:clamp(20px,2.1vw,25px)}
details{border-top:1px solid var(--line);padding:14px 0}
summary{cursor:pointer;color:var(--teal);font-weight:600}
footer{padding:20px 0;margin-top:30px;font-size:15px;border-top:2px solid var(--teal);color:var(--muted)}
@media(max-width:720px){body{padding:23px 16px;font-size:16px}
.stats{grid-template-columns:1fr;gap:12px}.stats div{display:flex;align-items:center;justify-content:space-between;
flex-wrap:wrap;gap:2px 6px}.stats b{font-size:17px}
.intro{font-size:19px}header{font-size:10px;letter-spacing:1px}
label{font-size:14px;margin-right:4px}table{font-size:13px}th,td{padding:8px 9px}}
@media print{section{display:block;break-before:page}body{padding:0;font-size:12px}
thead{display:table-header-group}input,label{display:none}table{font-size:11px}th,td{padding:4px}}
"""


if __name__=="__main__":
    if len(sys.argv)!=1:
        raise SystemExit("No arguments expected")
    path = OUT/"Official.html"
    body = render()
    if not path.exists():
        with path.open("xb") as f:
            f.write(body)
    if path.read_bytes()!=body:
        raise ValueError("Archived HTML differs")
    print("233 verified Official.html",len(body),"bytes")
