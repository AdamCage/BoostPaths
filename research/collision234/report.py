"""Stand-alone research report, including all controls and paired intervals."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from research.official233.report import STYLE, table

OUT = ROOT/"results/234"
LAWS = {
    "five": ("Four signs + modifier", "abcd (1.5 + 1.25 e)", "Primary experiment. Any subset of three fields is uninformative."),
    "pair": ("Two signs + modifier", "ab (1.5 + 1.25 c)", "An easier search with a two-field product."),
    "shift": ("Shifted cuts", "1.5 abcd", "All four thresholds move from 0 to 0.45. There is no fifth term."),
    "additive": ("Additive", "0.75 (a + b + c + d)", "No interaction in the true logit. A product can still predict the response."),
    "null": ("No signal", "0", "Training labels are independent fair coin flips."),
}
NAMES = {"fold":"Folded split", "raw":"Unpooled split", "inject":"Invited axes", "local":"24-field search",
         "pure":"Original path", "catboost":"CatBoost", "lightgbm":"LightGBM", "xgboost":"XGBoost"}
MAIN = ("pure","catboost","lightgbm","xgboost")


def data(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def cell(x,digits=5):
    return f"{float(x):.{digits}f}" if x!="" else "—"


def view(case,stats,effects,choices):
    label,formula,note = LAWS[case]
    block = [r for r in choices if r["case"]==case and r["phase"]=="full"]
    def count(m,k):
        return sum(int(r[k]) for r in block if r["model"]==m)
    total = count("fold","selected")
    after = count("fold","after")
    inside = total-count("fold","root")
    scores,rows,changes = [],[],[]
    for name,title in NAMES.items():
        rec = stats[case,name]
        values = [title]
        for k in ("risk","excess","error","off","native_error","cpu"):
            x = cell(rec[k],3 if k=="cpu" else 5)
            if k in ("risk","error") and float(rec[k])==min(float(stats[case,m][k]) for m in NAMES):
                x = "<strong>"+x+"</strong>"
            values.append(x)
        scores.append(values)
        if name in ("fold","raw","inject","local"):
            recovered = str(count(name,"hit")) if case not in ("additive","null") else "—"
            rows.append([title,str(count(name,"passed")),recovered,str(count(name,"selected")),
                         str(count(name,"root")),str(count(name,"after")),str(count(name,"covered"))])
        if name!="fold":
            line = [title]
            for metric in ("risk","error"):
                r = effects[case,name,metric]
                low,high,delta = [float(r[k]) for k in ("low","high","delta")]
                flag = "win" if high<0 else "loss" if low>0 else ""
                line.extend([f'<span class="{flag}">{delta:+.5f}</span>',f"[{low:+.5f}, {high:+.5f}]",
                             r["wins"]+" / "+r["losses"]])
            changes.append(line)
    gains = table(["Method","Risk ↓","Excess","L1 ↓","Noise","L1 · 128","CPU s"],scores)
    splits = table(["Path","Passed","Recovered","Wins","At root","Continued","Covered"],rows)
    diffs = table(["Folded minus","Risk","Interval","W / L","L1","Interval","W / L"],changes)
    bayes = float(stats[case,"fold"]["bayes"])
    return f"""<section class="{case}">
    <h2>{label}</h2><p><code>{formula}</code> {note}</p>
    <div class="stats"><div><small>Bayes risk</small><b>{bayes:.5f}</b></div>
    <div><small>Folded split below the root</small><b>{inside} of {total}</b></div>
    <div><small>Further splits after a win</small><b>{after} of {total}</b></div></div>
    {gains}
    <p>Mean over 16 seeds. Risk uses known probabilities. Excess is the gap to Bayes risk.
    L1 measures the absolute error of logit contributions in the common six-player game.
    Noise is the absolute contribution of the block of 123 nuisance fields.
    The separate L1 for 128 players is available for BoostPaths only. CPU time covers fitting.</p>
    <h3>What happened during the final refits?</h3>{splits}
    <p>Passed and recovered count refits out of 16. Recovery requires the exact set of fields in the
    leading product and an independent confirmation. Wins count rounds in which the joint test
    beat the best axis. Continued counts wins with at least one later test.
    Covered counts rounds using all confirmed fields, including as separate axes.</p>
    <h3>Paired differences</h3>{diffs}
    <p>Negative values favour the folded split. Intervals use Student’s t with Bonferroni correction
    for 14 contrasts per law. W / L counts wins and losses out of 16, omitting ties.
    Only the first law was designated for the main test.</p></section>"""


def render():
    stats = {(r["case"],r["model"]):r for r in data("means")}
    effects = {(r["case"],r["rival"],r["metric"]):r for r in data("effects")}
    choices = data("choices")
    rows = [json.loads(s) for s in (OUT/"runs.jsonl").read_bytes().splitlines()]
    verifies = sum(float(effects["five",m,k]["high"])<0 for m in MAIN for k in ("risk","error"))
    gap = max(r["native_gap"] for r in rows if r["native_gap"] is not None)
    matches = sum(int(r["hit"]) for r in choices if (r["case"],r["model"],r["phase"])==("five","fold","full"))
    tabs = []
    for c,(label,_,_) in LAWS.items():
        tabs.append(f'<input type="radio" name="law" id="{c}" {"checked" if c=="five" else ""}>'
                    f'<label for="{c}">{label}</label>')
    active = ",".join(f"#{c}:checked~.{c}" for c in LAWS)
    panels = "".join(view(c,stats,effects,choices) for c in LAWS)
    bar = []
    for m in NAMES:
        v = float(stats["five",m]["excess"])
        maximum = max(float(stats["five",k]["excess"]) for k in NAMES)
        bar.append(f'<div class="bar"><span>{NAMES[m]}</span><div><i style="width:{v/maximum*100:.3f}%"></i></div>'
                   f'<span>{v:.5f}</span></div>')
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Finding four hidden thresholds · BoostPaths 234</title>
<style>{STYLE}{EXTRA}{active}{{display:block}}</style>
<body><header><span>BOOSTPATHS &nbsp; / &nbsp; 234</span><span>CONTROLLED STUDY</span></header>
<main><h1>Finding four hidden thresholds</h1>
<p class="intro">The proposed split recovered the four fields in {matches} of 16 final refits.
It cleared {verifies} of 8 requirements for lower predictive risk and more accurate explanations
against the original path and three libraries.</p>
<p>The first task hides a product of four signs among 128 independent Gaussian fields.
A fifth field changes its strength. Each of the four signs is useless by itself.
Can a tree find them and keep splitting?</p>
<h2>How much risk remains?</h2>
<p>Expected log loss above the true model on the primary task. Shorter bars are better.</p>
<div class="bars">{"".join(bar)}</div>
<p>A search matches short binary signatures and refines the thresholds. A separate sample
of training rows checks one candidate. If the test passes, the product competes with the best
single threshold at each eligible level on one of six paths.</p>
<p><strong>Folded</strong> pools patterns of the same parity for the next levels.
<strong>Unpooled</strong> keeps each pattern separate. <strong>Invited axes</strong> makes the same features
available individually. The smaller search examines only 24 fields.</p>
<h2>Explore the five laws</h2>
<div class="laws" role="group" aria-label="Synthetic law">{"".join(tabs)}{panels}</div>
<h2>How explanations were checked</h2>
<p>For every model, five named fields and a joint block of 123 other fields form six players.
We evaluate all 64 coalitions for 32 test examples and four training references, then average the
contributions across references. The oracle logit has a closed-form solution. The largest
absolute gap between exact enumeration and the fast grouped method was {gap:.2e}.</p>
<p>Grouping can hide cancellation. Knowing the true signal fields makes the comparison
possible here. It does not show that a person will understand the model or that a hidden
interaction can be identified in observational data.</p>
<footer>640 fits · 4,096 training rows, including 819 validation rows · 2,048 test rows ·
Six paths per method, up to 64 rounds each. CPU budgets differ. There are no real-world tasks
in this study. All tables include failed searches.</footer></main></body></html>
""".encode()


EXTRA = """
code{display:inline-block;background:#e4eeea;padding:5px 11px;color:var(--teal)}
.laws label{display:inline-block;padding:8px 0}
.bars{background:white;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:12px 0}
.bar{display:grid;grid-template-columns:175px 1fr 92px;align-items:center;font-size:16px;margin:6px 12px}
.bar>div{background:#edf1f1}.bar i{display:block;height:14px;background:#627b8a}
.bar span:last-child{text-align:right}.bar:first-child{color:var(--teal);font-weight:bold}
.bar:first-child i{background:var(--teal)}
@media(max-width:720px){.bar{grid-template-columns:118px 1fr 66px;margin:6px;font-size:13px}}
@media print{.laws section{display:block}.bars,tr{break-inside:avoid}.bar i{print-color-adjust:exact}}
"""


if __name__=="__main__":
    path = OUT/"Collision.html"
    body = render()
    if not path.exists():
        with path.open("xb") as f:
            f.write(body)
    if path.read_bytes()!=body:
        raise ValueError("Archived HTML differs")
    print("234 verified Collision.html",len(body),"bytes")
