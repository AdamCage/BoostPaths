"""Reproduce the short external validation report from the released tables."""
import argparse
import csv
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.shift239 import paper as p
from research.shift239.paper import (c, begin, text, table, line, h, L, R,
                                     TEAL, MUTED, BROWN, INK, LIGHT, FAINT)

OUT = ROOT / "output/pdf/LoomTransfer.pdf"
DATA = ROOT / "results/258"
NAMES = dict(loom="LoomBoost", catboost="CatBoost", lightgbm="LightGBM", xgboost="XGBoost",
             solo="No pairs", detached="Separate norms", targets="Pair targets")
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("loom", *LIBS)
TASKS = dict(michelin="Michelin", roger_ebert="Film reviews", us_accidents_severity="US accidents",
             whisky="Whisky", zomato="Zomato")
COLORS = (TEAL, BROWN, INK)


def rows(name, **filters):
    with (DATA/f"{name}.csv").open(encoding="utf-8", newline="") as src:
        return [v for v in csv.DictReader(src) if all(v[k] == s for k, s in filters.items())]


def summary(rule="mean"):
    return {r["method"]: r for r in rows("summary", rule=rule)}


def number(row, field="loss", digits=5):
    return f"{float(row[field]):.{digits}f}"


def pct(row, field):
    return f"{float(row[field])*100:.1f}%"


def body(value):
    p.p(value, 12.35, 17.1, 10)


def end():
    print(f"Page {p.page}, space left {p.y-49:.1f} pt")
    if p.y < 49:
        raise ValueError(f"Page {p.page} overflow")
    line(L, 43, R, 43)
    text(L, 27, "LoomBoost    /    External validation    /    Study 258", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   04", 8, "VB", TEAL, "right")
    c.showPage()


def chart():
    data = {r["task"]: r for r in rows("mechanism")}
    x0, x1 = L+100, R-8
    middle = (x0+x1)/2
    extent = max(.005, ceil(200*max(abs(float(v[m])) for v in data.values() for m in LIBS))/200)
    for i, m in enumerate(LIBS):
        x = L+99+i*116
        c.setFillColor(COLORS[i])
        c.circle(x+4, p.y-6, 3.2, fill=1, stroke=0)
        text(x+13, p.y-9, NAMES[m], 8.5, "VB", COLORS[i])
    p.y -= 20
    for j in range(5):
        x = x0+(x1-x0)*j/4
        line(x, p.y, x, p.y-142, MUTED if j == 2 else LIGHT, 1. if j == 2 else .5)
        v = (j-2)*extent/2
        text(x, p.y-154, f"{v:+.4f}" if v else "0", 8.2, "V", MUTED, "mid")
    for i, (t, label) in enumerate(TASKS.items()):
        y = p.y-14-i*28
        text(L, y-3, label, 9.2, "VB", INK)
        for k, m in enumerate(LIBS):
            x = middle+float(data[t][m])*(x1-x0)/(2*extent)
            yy = y+7-7*k
            line(middle, yy, x, yy, COLORS[k], 1.15)
            c.setFillColor(COLORS[k])
            c.circle(x, yy, 2.45, fill=1, stroke=0)
    p.y -= 167
    p.note("Each point is the log loss of LoomBoost minus that of one library. Points left of zero "
           "favor LoomBoost. Lines start at zero and show effect size. These are paired differences, "
           "with no uncertainty interval implied.")


def overview():
    begin(1, "External validation", "Can LoomBoost transfer to new tables?")
    p.p("Five binary classification tasks, 94,428 rows and three libraries with native "
        "categorical support. We kept the estimator and six configurations from study 257.",
        12., 17.4, 12, "V", TEAL)
    h("How the models performed")
    s = summary()
    paired = {r["rival"]: r for r in rows("paired", rule="mean")}
    table(["Method", "Log loss", "AUC", "Brier", "Wins vs.", "Holm p"],
          [[NAMES[m], number(s[m]), number(s[m], "auc"), number(s[m], "brier"),
            paired[m]["wins"]+" / 5" if m in paired else "-",
            number(paired[m], "holm3", 4) if m in paired else "-"] for m in CORE],
          [1.32, 1., .98, .98, .93, .93], ("LoomBoost",), height=22)
    p.note("Wins count tasks on which LoomBoost had lower loss than the indicated rival. Each "
           "source has one vote. Holm correction covers three two-sided exact sign tests.")
    h("Which tasks drove the average?")
    chart()
    h("What we learned")
    body("CatBoost had lower loss than LoomBoost on all five tasks. LoomBoost won four comparisons with XGBoost and three with LightGBM. Removing the pair features gave the lowest average loss, but its edge over CatBoost rested on a single task.")
    body("Even five wins would yield a two-sided sign p of 0.0625 before multiplicity adjustment. "
         "These results measure transfer and failure cases. They cannot establish general superiority.")
    end()


def effects():
    begin(2, "Predictive performance", "How much did the pair features contribute?")
    h("Loss on every task")
    d = {(r["task"], r["method"]): r for r in rows("by_task", rule="mean")}
    table(["Task", "LoomBoost", "CatBoost", "LightGBM", "XGBoost"],
          [[TASKS[t], *[number(d[t, m]) for m in CORE]] for t in TASKS],
          [1.4, 1., 1., 1., 1.], height=20)
    p.note("Every entry averages three outer folds. Each fold uses the mean logit of six "
           "models trained with one common validation set. Lower values are better.")
    h("Changes to the frozen model")
    body("LoomBoost tests how often a pair occurred and compares its count to the count expected "
         "under independence. Each accepted split charges half of its squared jump to the history of "
         "each field. The controls remove pairs, give each pair a separate history, or add out-of-fold "
         "target evidence for each pair.")
    s = summary()
    first, best = summary("first"), summary("best")
    table(["Method", "Mean", "First", "Selected", "Trees", "CPU (s)"],
          [[NAMES[m], number(s[m]), number(first[m]), number(best[m]), number(s[m], "trees", 1),
            number(s[m], "cpu", 2)] for m in (*CORE, "solo", "detached", "targets")],
          [1.58, 1., 1., 1., .86, .9], ("LoomBoost",), height=19)
    p.note("Mean, first configuration and validation winner are three separate prediction rules. "
           "Tree counts sum the retained trees of six components. Process seconds include training "
           "and validation checks, excluding input preparation and explanations. Each entry is per fold.")
    h("Sensitivity to the choice of tasks")
    body("The paired model beat its no-pair control only on Michelin. On Whisky, permitting pairs raised mean loss by 0.04940. Removing Whisky still leaves a 0.00154 disadvantage across the other tasks.")
    body("With all five sources the no-pair control leads CatBoost by 0.00047. Without Whisky it trails by 0.00514. That control was specified in advance as a diagnostic. Its lower average cannot rescue the primary hypothesis.")
    end()


def attributions():
    begin(3, "Attribution audit", "Do short explanations preserve predictions?")
    body("We explained each ensemble’s raw logit using the same 32 test queries and eight training "
         "references per fold. Changing a field changes every derived feature that depends on it. "
         "All six fitted components of each model share the same references.")
    h("Three checks on original fields")
    s = summary()
    table(["Method", "Mass 90", "Stable", "Free", "Residual", "Relative"],
          [[NAMES[m], pct(s[m], "mass90"), pct(s[m], "fixed10"), pct(s[m], "free10"),
            number(s[m], "residual", 4), pct(s[m], "relative")] for m in CORE],
          [1.28, 1., 1., 1., 1., 1.], ("LoomBoost",), height=22)
    p.note("Lower mass and relative error, higher stability are preferred. We report the share of "
           "queries that retain the entire signed set, allowing changes to the order within the set.")
    body("<b>Compactness.</b> Mass 90 measures the fraction of fields needed to collect 90% of the "
         "absolute Shapley values. We average contributions over four reference rows before ranking. "
         "Zero explanations receive the conservative value 100%.")
    body("<b>Stability.</b> We moved up to 10% of the total probability mass from those four references "
         "to four others. The signed top three must survive all allowed transfers. We used the top two "
         "on Zomato, which has only three fields. Stable holds the baseline logit fixed. Free drops that constraint.")
    body("<b>Fidelity.</b> We kept just these top fields of each query, filled the remaining fields "
         "from each original reference and averaged the four new predictions. Residual is the mean "
         "absolute logit error. Relative divides it by the error of using just the reference mean, "
         "within each fold. A vanishing denominator receives 100%.")
    h("An independent calculation")
    body("For every library we enumerated all subsets after eliminating unchanged fields. For LoomBoost we compared this calculation with the specialized four-way traversal for every component on all 15 folds. The maximum absolute discrepancy was below 1.2 × 10<super>-14</super>.")
    body("LoomBoost used fewer fields than CatBoost and recovered more of its own logit, but had less stable rankings. LightGBM did better on all three measures. XGBoost had the lowest relative error. No joint advantage emerged.")
    p.note("The audit tests a specific game on mixed inputs. Some combinations may be implausible. "
           "The metrics do not measure causal importance or human understanding.")
    end()

def design():
    begin(4, "Design and replication", "What changes between training and test?")
    h("How frequently does a pair recur?")
    body("The additional diagnostic below uses no outcomes. Training support requires the same "
         "pair on a different full feature profile. Test support requires any training match. A new "
         "combination has two familiar categories that never occurred together in training.")
    from statistics import mean
    shift = rows("shift")
    values = []
    for t in TASKS:
        subset = [r for r in shift if r["task"] == t]
        stats = {k: mean(float(r[k]) for r in subset) for k in
                 ("train_supported", "test_supported", "test_unknown_either", "test_new_combo")}
        values.append([TASKS[t], str(len(subset)//3), *[pct(stats, k) for k in stats]])
    table(["Source", "Pairs", "Train", "Test", "Unknown", "New pair"], values,
          [1.32, .72, .92, .92, 1., 1.], height=20)
    p.note("Each selected pair and fold has equal weight within a source. The last three columns "
           "partition test rows, allowing for rounding. Unknown means that at least one key is new.")
    body("On the first Whisky fold, the share of rows with support for cost and country fell from "
         "64.6% to 33.1%. Loss rose from 0.6244 without pairs to 0.7471 with them. On the second fold "
         "support rose by 30.0 percentage points and pairs still hurt. A change in support alone "
         "cannot explain the observed performance.")
    h("Scope and reproducibility")
    body("We grouped records by entity links and matching input profiles before splitting, fitted "
         "vocabularies on training only and locked validation decisions before any test predictions. "
         "Each procedure had six attempts, at most 1,536 rounds and patience of 50. Compute differed. "
         "Repeated training reproduced all 150 evaluation records.")
    body("These are new tasks for the frozen estimator. They share a preparation pipeline and include "
         "two restaurant sources. Eighty movie title and year keys also occur in earlier BoostPaths "
         "studies with different targets. No conclusion extends to all tabular problems.")
    for label, url in [
        ("Kim et al. (2024). CARTE benchmark and original task definitions.",
         "https://proceedings.mlr.press/v235/kim24d.html"),
        ("Moosavi et al. (2019). A Countrywide Traffic Accident Dataset.", "https://arxiv.org/abs/1906.05409"),
        ("Moosavi et al. (2019). Accident Risk Prediction based on Heterogeneous Sparse Data.",
         "https://arxiv.org/abs/1909.09638"),
        ("Study 257. Frozen LoomBoost model, proof and original implementation.",
         "https://github.com/AdamCage/BoostPaths/tree/v0.87.0/research/loom257"),
        ("Study 258. Source audit, transformations, methods and reproduction.",
         "https://github.com/AdamCage/BoostPaths/tree/v0.88.0/research/carte258")]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.1, 12.1, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("LoomBoost on five held-out classification tasks")
    c.setSubject("Transfer, native categorical baselines and exact field attributions")
    for page in (overview, effects, attributions, design):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
