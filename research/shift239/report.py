"""Self-contained interactive comparison of both search budgets and every block."""
import csv
from pathlib import Path
from statistics import mean, median
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.official233.report import STYLE, table
from research.shift239.check import BLOCKS, LIBS, START

OUT = ROOT / "results/239"
TASKS = {"jannis": "Jannis", "fires": "CanadaFiresD", "trees": "aztrees3"}
NAMES = {"shrink": "Refined", "axis": "Original", "catboost": "CatBoost",
         "lightgbm": "LightGBM", "xgboost": "XGBoost"}
LABELS = {"logloss": "Log loss ↓", "brier": "Brier ↓", "auc": "ROC AUC ↑",
          "fraction90": "Share for 90% ↓", "half_top3": "Top 3 overlap ↑",
          "mask_win": "Masking score ↑", "cpu": "Training CPU (s)"}


def data(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def signed(d):
    colour = "win" if d < 0 else "loss" if d > 0 else ""
    return f'<span class="{colour}">{d:+.6f}</span>'


def comparison(phase, values, metric):
    def score(t, m):
        return float(values[phase, t, m][metric])

    select = max if metric in ("auc", "half_top3", "mask_win") else min
    lines = []
    for m, label in NAMES.items():
        cells = [label]
        for t in (*TASKS, "all"):
            v = score(t, m)
            field = f"{v:.3f}" if metric == "cpu" else f"{v:.6f}"
            best = v == select(score(t, k) for k in NAMES)
            cells.append(f"<strong>{field}</strong>" if best and metric != "cpu" else field)
        lines.append(cells)
    return table([LABELS[metric], "Jannis", "Fires", "Trees", "Mean"], lines)


def block_details(phase, folds, task):
    rows = []
    for i, (name, n, k) in enumerate(BLOCKS[task]):
        scores = [float(folds[phase, task, START+i, m]["logloss"]) for m in NAMES]
        rows.append([str(name), f"{n:,}", f"{100*k/n:.1f}%", *[f"{v:.5f}" for v in scores],
                     signed(scores[0]-scores[1])])
    t = table(["Block", "Rows", "Positive", *NAMES.values(), "Δ vs original"], rows)
    return f'<details><summary>{TASKS[task]} · {len(rows)} test blocks</summary>{t}</details>'


def panel(phase, values, folds):
    deltas = []
    wins = transfers = 0
    for t, name in TASKS.items():
        def loss(m):
            return float(values[phase, t, m]["logloss"])
        ds = [loss("shrink")-loss(m) for m in list(NAMES)[1:]]
        transfers += ds[0] < 0
        wins += sum(v < 0 for v in ds[1:])
        deltas.append([name, *map(signed, ds)])
    delta = table(["Refined minus", *list(NAMES.values())[1:]], deltas)
    leader = min(NAMES, key=lambda m:float(values[phase, "all", m]["logloss"]))
    title = "Search with a CPU budget" if phase == "tuned" else "First six settings"
    extra = "".join(comparison(phase, values, k) for k in ("brier", "auc"))
    diagnostic = "".join(comparison(phase, values, k) for k in ("fraction90", "half_top3", "mask_win"))
    blocks = "".join(block_details(phase, folds, t) for t in TASKS)
    return f"""<section class="{phase}">
    <h2>{title}</h2><div class="stats">
    <div><small>Refined beats original</small><b>{transfers} of 3 tasks</b></div>
    <div><small>Refined beats a library</small><b>{wins} of 9 pairs</b></div>
    <div><small>Lowest mean loss</small><b>{NAMES[leader]}</b></div></div>
    {comparison(phase, values, "logloss")}
    <p>Each column highlights its lowest loss. Folds have equal weight within a task. The mean gives
    each task one third of the weight. Fires and Trees stand for CanadaFiresD and aztrees3.</p>
    <h3>How much does the refinement change?</h3>
    <p>Subtract the named competitor’s test log loss from the refined model’s loss.
    Negative differences favor refinement.</p>{delta}
    <details><summary>How much does the average depend on the fire data?</summary>
    <p>The primary average treats three sources equally. The middle comparison excludes
    CanadaFiresD. The last column gives all 65,027 test rows equal weight, so Jannis dominates.
    These last two summaries are exploratory checks.</p>
    {sensitivity(phase, values, folds)}</details>
    <h3>Inspect individual test blocks</h3>
    <p>A block holds out a full OpenML fold, fire image or region. The next block in each list
    serves as validation, cycling back to the first block at the end.</p>
    {blocks}
    <details><summary>Probability errors and ranking</summary>{extra}</details>
    <details><summary>Attribution diagnostics</summary>
    <p>All five methods share 32 test examples per block. We compare the share of fields needed
    to cover 90% of absolute attribution, top-three agreement between two halves of one permutation
    sample and the effect of replacing the top three fields compared with random triples.</p>
    {diagnostic}
    <p>The overlap measures sampling variability for a fixed fit. These scores cannot
    establish human comprehension or stability across training sets.</p></details>
    <details><summary>CPU seconds per training job</summary>{comparison(phase, values, "cpu")}
    <p>For the extended library search, this includes superseded refits and overhead.
    The stopping rule counts only trials and the final six refits.</p></details>
    </section>"""


def exact_rows(runs):
    """Separate the fixed-reference calculation from the common permutation game."""
    for name in ("shrink", "axis"):
        for t in TASKS:
            records = [r["records"][name]["attribution"] for r in runs if r["task"] == t]
            def overlap(e):
                return sum(len((set(map(abs, a)) & set(map(abs, b))) - {0})
                           for a, b in zip(e["top"], e["exact_top"], strict=True))/(3*e["n"])
            yield (name, t, mean(e["exact_size"]/(e["n"]*e["groups"]) for e in records),
                   mean(map(overlap, records)), mean(e["exact_points"]/(128*e["n"]) for e in records),
                   max(e["group_error"] for e in records))


def sensitivity(phase, values, folds):
    lines = []
    for m, label in NAMES.items():
        subset = [r for (q, _, _, k), r in folds.items() if q == phase and k == m]
        n = sum(int(r["n_test"]) for r in subset)
        pooled = sum(int(r["n_test"])*float(r["logloss"]) for r in subset)/n
        rest = mean(float(values[phase, t, m]["logloss"]) for t in TASKS if t != "fires")
        first = float(values[phase, "all", m]["logloss"])
        lines.append([label, first, rest, pooled])
    view = []
    for row in lines:
        cells = [row[0]]
        for k, x in enumerate(row[1:], 1):
            current = f"{x:.6f}"
            cells.append(f"<strong>{current}</strong>" if x == min(r[k] for r in lines) else current)
        view.append(cells)
    return table(["Log loss ↓", "Primary", "Without fires", "By row"], view)


def render():
    values = {(r["phase"], r["task"], r["model"]):r for r in data("tasks")}
    values.update({(r["phase"], "all", r["model"]):r for r in data("means")})
    folds = {(r["phase"], r["task"], int(r["seed"]), r["model"]):r for r in data("folds")}
    runs = list(map(json.loads, (OUT/"runs.jsonl").read_bytes().splitlines()))
    exact = table(["Model", "Task", "Share for 90%", "Overlap", "Masking", "Max error"],
                  [[NAMES[m], TASKS[t], f"{a:.5f}", f"{b:.5f}", f"{d:.5f}", f"{e:.2e}"]
                   for m, t, a, b, d, e in exact_rows(runs)])
    totals = data("budget")
    paid = sum(r["met"] == "True" for r in totals)
    lines = []
    for m in LIBS:
        group = [r for r in totals if r["model"] == m]
        trials = [int(r["trials"]) for r in group]
        ratios = [float(r["ratio"]) for r in group]
        lines.append([NAMES[m], str(sum(trials)), str(min(trials)), str(median(trials)),
                      str(max(trials)), f"{min(ratios):.3f}", f"{max(ratios):.3f}"])
    budget = table(["Search", "Trials", "Min", "Median", "Max", "Min ratio", "Max ratio"], lines)
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can leaf refinement transfer? · BoostPaths 239</title><style>{STYLE}
@media(max-width:720px){{.win,.loss{{min-width:80px;padding:3px}}}}
@media(max-width:480px){{table{{font-size:11.5px}}td,th{{padding:8px 4px}}
    .win,.loss{{min-width:0;padding:4px}}.scroll{{scrollbar-width:thin}}}}
@media print{{details>*{{display:block}} .stats,table,tr{{break-inside:avoid}}}}
</style><body><header><span>BOOSTPATHS</span><span>STUDY 239 · BINARY CLASSIFICATION</span></header>
<h1>Can leaf refinement transfer?</h1>
<p class="intro">Three new tasks, 17 held-out blocks and 65,027 out-of-fold predictions per model.</p>
<p>Both candidates use six boosting paths. The refined variant re-estimates values on two paths
around their hierarchical predictions. The original keeps those predictions. Switch the library
search below to see how tuning changes the comparison.</p>
<input type="radio" name="phase" id="tuned" checked><label for="tuned">Extended search</label>
<input type="radio" name="phase" id="fixed"><label for="fixed">Six settings</label>
{panel("tuned", values, folds)}{panel("fixed", values, folds)}
<details><summary>Exact reference-based contributions for the two candidates</summary>
<p>This supplementary check enumerates local coalitions and averages over four reference rows.
Overlap compares the top three features from the exact and sampled games by magnitude,
ignoring order and sign. Max error is the largest absolute difference between the test logit
and the reference logit plus the contributions.</p>{exact}
<p>Masking replaces the leading triple with values from separate training rows and measures
how often the absolute logit change exceeds that for a random triple. Ties count as half.
Feature replacements can create combinations absent from the data.</p></details>
<h2>Did the libraries get enough time?</h2>
<p><strong>{paid} of 51</strong> library searches met the CPU target set by the slower candidate
in that block. Ratios divide counted CPU time by that target. The minimum search size is six trials.
The maximum is 512. Each trial can overshoot the target.</p>{budget}
<p>The primary comparison uses extended search. The prespecified goals were improvements over
the original on all three tasks and over all three libraries on every task with every budget met.</p>
<footer>Jannis is a balanced binary subset with anonymized features. CanadaFiresD maps observed
burn damage. The aztrees3 target includes trees and shrubs. Training sets overlap across folds.
Three sources cannot establish superiority on tabular data in general.</footer></body></html>
""".encode("utf-8")


if __name__ == "__main__":
    path = OUT/"Shift.html"
    if sys.argv[1:] == ["--write"] and not path.exists():
        path.write_bytes(render())
    if sys.argv[1:] not in ([], ["--write"]) or path.read_bytes() != render():
        raise SystemExit("239 report mismatch")
