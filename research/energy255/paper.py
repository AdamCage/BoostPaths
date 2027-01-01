"""Rebuild the English research report with ReportLab and the published tables."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean
import sys

import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.shift239 import paper as p
from research.shift239.paper import (c, begin, text, table, line, h, L, R,
                                     TEAL, MUTED, BROWN, INK, LIGHT)
from research.energy255.proof import solve

OUT = ROOT / "output/pdf/EnergyBoost.pdf"
DATA = ROOT / "results/255"
MODELS = dict(energy="EnergyBoost", catboost="CatBoost", lightgbm="LightGBM",
              xgboost="XGBoost", subspace="No penalty", axis="Axis", dense="Dense",
              fee="First-use fee", fresh="Reset", native="CatBoost native", shared="Axis")
CORE = ("energy", "catboost", "lightgbm", "xgboost")
CONCLUSION = ("The penalty concentrated attribution mass on fewer fields. EnergyBoost "
              "had lower mean loss than LightGBM and XGBoost, while CatBoost had lower "
              "loss than EnergyBoost. No primary loss comparison survived Holm correction. "
              "Removing the field penalty yielded the lowest numeric-panel mean. "
              "The joint hypothesis failed.")


def read(name, **filters):
    with (DATA/f"{name}.csv").open(encoding="utf-8", newline="") as src:
        return [v for v in csv.DictReader(src) if all(v[k] == s for k, s in filters.items())]


def summary(rule="mean"):
    return {r["method"]: r for r in read("summary", rule=rule)}


def paired(rule="mean"):
    return {r["rival"]: r for r in read("paired", rule=rule)}


def number(row, field="loss", digits=6):
    return f"{float(row[field]):.{digits}f}"


pdfmetrics.registerFont(TTFont("Math255", str(Path(matplotlib.get_data_path())/
                                              "fonts/ttf/DejaVuSans.ttf")))


def formula(s):
    p.y -= 14
    text((L+R)/2, p.y, s, 11., "Math255", INK, "mid")
    p.y -= 13


def symbols(s):
    return "".join(f'<font name="Math255">{v}</font>' if v in "τΣ√λ" else v for v in s)


def note(s):
    p.note(symbols(s))


def body(s):
    p.p(symbols(s), 12.8, 18.2, 10)


def end():
    print(f"Page {p.page}, space left {p.y-49:.1f} pt")
    if p.y < 49:
        raise ValueError(f"Page {p.page} overflow")
    line(L, 43, R, 43)
    text(L, 27, "EnergyBoost    /    Field regularization in Newton trees    /    Study 255", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   08", 8, "VB", TEAL, "right")
    c.showPage()


def overview():
    begin(1, "Binary classification", "EnergyBoost\nA field penalty for shared Newton splits")
    s, a = summary(), paired()
    p.p("When a tree considers using a field again, should the price depend on the "
        "size of its earlier effects? We keep one running norm per original field. "
        "The same optimization selects a threshold and shrinks its fitted jumps.",
        12., 17.6, 15, "V", TEAL)
    h("Results on 18 binary tasks")
    body("The primary comparison averages the logits of six early-stopped configurations "
         "per method. Each task contributes one vote and has equal weight in the mean. "
         "We compare exact grouped Shapley values at common reference rows.")
    table(["Method", "Log loss", "AUC", "Brier", "Mass 90", "Stable 3"],
          [[MODELS[m], number(s[m]), *[number(s[m], k, 4)
              for k in ("auc", "brier", "mass90", "fixed10")]] for m in (*CORE, "subspace")],
          [1.48, 1., .9, .88, 1., 1.], ("EnergyBoost",), height=21)
    note("Mass 90 is the share of fields needed for 90% of absolute attribution mass. "
         "Stable 3 is the share of queries retaining the signed top three under 10% reference "
         "mass transfers that preserve the reference logit. Smaller is better for Mass 90.")
    h("Paired comparisons")
    table(["Rival", "Difference", "Median", "W / T / L", "Sign p", "Holm p"],
          [[MODELS[m], number(a[m], "delta"), number(a[m], "median"),
            " / ".join(a[m][k] for k in ("wins", "ties", "losses")), number(a[m], "p", 5),
            number(a[m], "holm3", 5) if a[m]["holm3"] else "separate"]
           for m in (*CORE[1:], "subspace")], [1.3, 1.12, 1.12, 1., .95, .98], height=20)
    note("Log loss differences subtract the rival from EnergyBoost. W / T / L counts wins, "
         "ties and losses for EnergyBoost. Holm correction covers the three library comparisons.")
    h("Interpretation")
    body(CONCLUSION)
    end()


def method():
    begin(2, "Method", "One running norm per field")
    body("Each level tests one common threshold across the active parents. For parent i, "
         "write G and H for sums of negative logit gradients and positive curvatures. "
         "The right child has sums G_R and H_R. Let q = H_R / H. A jump b changes the "
         "left logit by -qb and the right by (1 - q)b before the learning rate. Its "
         "curvature-weighted mean is zero, so it is orthogonal to earlier increments "
         "constant on the parent. The fit includes a quadratic tether to the initial logit "
         "with curvature 0.05 divided by the square root of the training size.")
    formula("z = G_R − qG       d = λ + Hq(1 − q)       Q = Σ z² / d")
    body("Sum over eligible parents. We require at least eight rows per child. A parent "
         "that cannot use the winning threshold stops. For the original field f, let E "
         "accumulate all its previous squared jumps weighted by d. One-hot columns for "
         "a field share this state. For the new level let r² be the sum of db².")
    h("Twice the local improvement, including the field penalty")
    formula("J = Σ (2zb − db²) − 2τ (√(E + r²) − √E)")
    body("Cauchy-Schwarz in the coordinates scaled by the square root of d gives the "
         "best direction for each magnitude r. With a equal to the square root of Q, "
         "the optimal jump is (r/a)z/d when a is positive. At zero the jump vanishes.")
    formula("V = max over r ≥ 0 of  2ar − r² − 2τ (√(E + r²) − √E)")
    body("A new field has r = max(0, a - τ) and V = r². For positive E the optimal r "
         "is the unique root below. Its left side has derivative at least one.")
    formula("r + τr / √(E + r²) = a")
    body("Fifty bisections between max(0, a - τ) and a suffice for the reported runs. "
         "The profile is monotone in a, so the kernel solves at most once per encoded "
         "column. It skips any column whose maximum Q cannot beat the current profiled "
         "score. The winning field adds r² to E before the learning rate is applied. "
         "Only one scalar per original field persists across trees for the penalty.")
    note("Thresholds come from at most 128 training bins per column. At each level a fresh "
         "80% of original fields, rounded up, enter the comparison. The strength is 0.4 "
         "times the square root of twice the log of the field count on these tasks.")
    h("A first-use fee is a different decision")
    body("To beat a positive incumbent score s, a fresh field must have Q above "
         "s + τ² + 2τ√s. A fixed entry fee requires just s + τ². The extra margin grows "
         "with the competing score. Later uses of the same field retain a positive "
         "marginal price under the norm penalty.")
    end()


def bound():
    begin(3, "Theory", "The cost of deciding one level at a time")
    body("Freeze a list of k offers for one initially unused field. The j-th offer "
         "has magnitude a_j. Let A² be the sum of their squares, R² the final "
         "accumulated energy and S the sum of sequentially optimized scores. "
         "Write [x]+ for max(0, x). Each field penalty telescopes to 2τR.")
    h("Theorem    /    Both endpoints are attainable")
    formula("[√([A² − (k − 1)τ²]+) − τ]+²   ≤   S   ≤   [A − τ]+²")
    body("The upper bound follows from S = 2Σ ar - R² - 2τR by Cauchy-Schwarz. "
         "A joint choice proportional to the offer vector reaches it, as does a "
         "sequential list with a single nonzero offer. For the lower bound substitute "
         "the optimality equation from page 2 into each level score.")
    formula("V = r² + 2τ√E (1 − √E / √(E + r²))    ≥    r²")
    body("When the denominator is zero the score is zero. Thus R² is at most S. "
         "The residual a - r lies between zero and τ even for rejected offers. "
         "Completing the square gives the required quadratic inequality.")
    formula("A² = S + 2τR + Σ (a − r)²    ≤    S + 2τ√S + kτ²")
    body("If A² is at most kτ², equal offers never cross the entry threshold. "
         "Otherwise let the first k - 1 offers equal τ and put the remaining squared "
         "magnitude into the last offer. Both constructions attain the lower bound.")
    h("How history affects the jump")
    x0, y0 = L+25, p.y-115
    for j in range(5):
        x = x0+78*j
        line(x, y0, x, y0+105, LIGHT)
        text(x, y0-13, str(j), 8, "V", MUTED, "mid")
        text(x0-10, y0+j*26-2, str(j), 8, "V", MUTED, "right")
    for i, (e, color) in enumerate(((0., BROWN), (1., TEAL), (25., INK))):
        prev = (x0, y0)
        for j in range(1, 201):
            point = (x0+78*j/50, y0+26*solve(j/50, e, 1.)[0])
            line(*prev, *point, color, 1.8)
            prev = point
        line(R-125, y0+85-i*21, R-107, y0+85-i*21, color, 2.)
        text(R-100, y0+82-i*21, f"E = {int(e)}", 9, "VB", color)
    p.y = y0-23
    note("Optimal r (vertical) versus a (horizontal) for τ = 1. The theorem concerns "
         "fixed local quadratic problems. Earlier choices can change later gradients and "
         "thresholds in an actual fit. No test-risk guarantee follows.")
    body("The upper endpoint as a function of A² has slope at most one, approaching "
         "one at infinity. The supremum of the cost of sequential decisions is therefore "
         "(k - 1)τ². The companion note refines this bound for established fields and "
         "gives a gradient perturbation certificate.")
    end()


def design():
    begin(4, "Evaluation", "New splits of familiar tables")
    body("We took every binary task in OpenML study 457 with 2,000 to 50,000 rows "
         "and 4 to 100 input fields. All 18 tasks appeared in study 252. We now use "
         "the second official repeat, with all three disjoint test folds. The full "
         "set contains 236,761 test rows. Training and validation contribute 371,725 "
         "and 91,846 row appearances across folds.")
    body("Within each fold we remove training-pool profiles also present in test. "
         "A random fifth of the remaining pool, grouped by profile, serves for "
         "validation. We recheck profile collisions after encoding and conversion "
         "to binary32. These checks use test features. Dictionaries, missing-value "
         "rules, binning and fitted statistics use training rows only.")
    h("Comparison protocol")
    body("The main comparison uses shared numeric matrices. Up to two category levels "
         "use one column, three to nine use indicators and larger vocabularies use "
         "training-frequency ranks. A separate sensitivity run supplies categorical "
         "identities to CatBoost on exactly the same rows.")
    body("Each method has six prespecified configurations, 1,536 rounds at most and "
         "patience 50. We retain the first validation minimum. No task contributes "
         "more than one sign to the paired test. Differences within 1e-12 are ties. "
         "The exact two-sided sign test assumes independent fair signs under the "
         "null and assesses direction, even when the average magnitude is small.")
    table(["Configuration", "1", "2", "3", "4", "5", "6"],
          [["Depth", 8, 8, 6, 4, 6, 3], ["Learning rate", ".05", ".09", ".12", ".07", ".07", ".10"],
           ["Jump ridge", 6, 2, 2, 6, 3, 1]], [2, 1, 1, 1, 1, 1, 1])
    note("EnergyBoost grid. Library-specific grids are inherited from study 252, "
         "including the same sequence of learning rates. Full settings are in protocol.json.")
    h("Explanations")
    body("For 32 test rows per fold we compute grouped Shapley values by replacing "
         "whole fields against eight training references. We compare the average "
         "game on four references to perturbations moving up to 10% of the weight "
         "to four reserves, keeping each weight between zero and one quarter. "
         "The primary check preserves the base logit and requires the signed top "
         "three to survive every such transfer, ignoring internal order.")
    end()


def tasks():
    begin(5, "Task-level results", "Where the average comes from")
    body("Each cell is mean test log loss over the three outer folds. The first four "
         "predictors use common numeric features. The last column changes CatBoost's "
         "handling of categorical features. All columns average six logits.")
    panel = {(r["task"], r["method"]): r for r in read("by_task", rule="mean")+read("native", rule="mean")}
    names = sorted(t for t, m in panel if m == "energy")
    table(["Task", "Energy", "CatBoost", "LightGBM", "XGBoost", "Native"],
          [[t, *[number(panel[t, m], "loss", 5) for m in (*CORE, "native")]] for t in names],
          [1.65, 1., 1., 1., 1., 1.], height=20.8)
    note("Five numeric-only tasks are internal checks on CatBoost reproducibility. "
         "Fields are recovered from the same training dictionary for the 13 remaining tasks.")
    h("Sensitivity to the treatment of categories")
    n = paired()["native"]
    body(f"Native CatBoost averaged {mean(float(panel[t, 'native']['loss']) for t in names):.6f}. "
         f"EnergyBoost won {n['wins']} of 18 comparisons. Its average difference was "
         f"{float(n['delta']):+.6f}, with median {float(n['median']):+.6f}. This "
         "additional comparison uses matched configuration counts. Training times "
         "and explanation scores were outside its scope.")
    end()


def robustness():
    begin(6, "Sensitivity", "Does the selection rule matter?")
    body("The primary rule averages all six logits. First uses the initial configuration. "
         "Best selects one of six by validation loss. The two budgeted variants use "
         "only a prefix of fully completed runs and either average or select within it.")
    rows = []
    for r, label in (("mean", "Mean"), ("first", "First"), ("best", "Best"),
                     ("cpu", "CPU mean"), ("cpu_best", "CPU best")):
        s, a = summary(r), paired(r)
        rows.append([label, *[number(s[m]) for m in CORE], " / ".join(a[m]["wins"] for m in CORE[1:])])
    table(["Rule", "Energy", "CatBoost", "LightGBM", "XGBoost", "Wins"], rows,
          [1.14, 1., 1., 1., 1., 1.17], ("Mean",), height=21)
    note("Wins count tasks won by EnergyBoost against each library in column order. "
         "All comparisons outside the primary rule are descriptive.")
    h("Compute cost")
    table(["Method", "Full CPU", "Prefix CPU", "Full trees", "Prefix trees"],
          [[MODELS[m], *[number(summary(r)[m], k, d) for k, d in (("cpu", 3), ("trees", 1))
                         for r in ("mean", "cpu")]] for m in CORE],
          [1.45, 1., 1.1, 1., 1.1], ("EnergyBoost",))
    body("We used single-threaded fits on an Intel Core i7-14700KF with concurrent "
         "jobs. Search CPU seconds include training and a validation prediction after "
         "warm-up. Each cumulative cost is the larger of two readings. The common "
         "ceiling per fold is the slowest two-run prefix across the four methods. "
         "The budget is reconstructed and depends on hardware and proposal order.")
    h("Sensitivity to task removal")
    a = paired()
    table(["Rival", "Drop 1 min", "Drop 1 max", "Drop 2 min", "Drop 2 max"],
          [[MODELS[m], *[number(a[m], k) for k in ("low1", "high1", "low2", "high2")]]
           for m in (*CORE[1:], "subspace")], [1.32, 1., 1., 1., 1.])
    note("Range of the mean paired log loss difference under deletion of any one "
         "or any two tasks. These are deterministic sensitivity bounds on this panel.")
    end()


def mechanisms():
    begin(7, "Ablations", "A smaller support can cost accuracy")
    body("To isolate the field penalty we keep the random subsets of eligible fields "
         "fixed across the two training runs up to the shorter run's stopping point. "
         "The resulting trees may choose different splits at every level.")
    s = summary("first")
    h("First configuration only")
    table(["Method", "Log loss", "Mass 90", "Stable 3", "Free 3", "Trees"],
          [[MODELS[m], number(s[m]), *[number(s[m], k, 4)
              for k in ("mass90", "fixed10", "free10")], number(s[m], "trees", 1)]
           for m in ("energy", "subspace", "axis", "dense", "fee", "fresh")],
          [1.52, 1., 1., 1., 1., .86], ("EnergyBoost",))
    note("Axis and Dense use all fields, with zero and positive strength respectively. "
         "First-use fee charges the squared threshold once. Reset always sets prior energy "
         "to zero for scoring. Free 3 allows the reference logit to change.")
    h("Across all six configurations")
    body("The average retained model used 13.90 original fields, compared with 27.50 "
         "without the penalty. The penalty reduced the fraction needed for 90% of "
         "attribution mass on 17 of 18 tasks. Average log loss increased by 0.001560. "
         "The two largest increases came from hazelnut and naticus.")
    rows = read("by_task", rule="mean")
    values = {(r["task"], r["method"]): float(r["loss"]) for r in rows}
    delta = sorted((v-values[t, "subspace"], t) for (t, m), v in values.items() if m == "energy")
    x0, y0 = L+193, p.y-16
    for i, (d, t) in enumerate(delta[:3]+delta[-3:]):
        y = y0-19*i
        text(L, y, t, 9.5)
        dx = d*9600
        color = BROWN if d > 0 else TEAL
        c.setFillColor(color)
        c.rect(min(x0, x0+dx), y-1, abs(dx), 9, stroke=0, fill=1)
        text(R, y, f"{d:+.6f}", 9, "VB", color, "right")
    line(x0, y0+14, x0, y-7, INK)
    p.y = y-16
    note("Extreme task differences in log loss against the matched control. Positive means "
         "worse with the penalty. These examples were selected after inspection.")
    body("Removing both largest increases reverses the mean difference. The primary "
         "estimate includes every task. A method that protects weak new fields would "
         "need an independent test and a prespecified rule for relaxing the penalty.")
    end()


def transport():
    begin(8, "Scope and literature", "A separate check on 78 earlier tasks")
    body("We also revisited the exposed development panels of studies 249 to 251. "
         "We used the first configuration and three inner splits sharing a test set "
         "per task. We recovered the previous axis tree, validation and test digests "
         "and explanations on all 234 splits. Library scores are from those studies.")
    rows = read("transfer_summary", study="all")
    table(["Method", "Log loss", "Mass 90", "Stable 3", "Wins", "Losses"],
          [[MODELS[r["model"]], number(r), number(r, "mass90", 4), number(r, "fixed10", 4),
            *[r[k] if r["model"] != "energy" else "-" for k in ("energy_wins", "energy_losses")]]
           for r in rows], [1.55, 1., 1., 1., .8, .83], ("EnergyBoost",))
    note("Counts refer to EnergyBoost against each row. Comparisons are descriptive. "
         "This panel and the main study are kept separate.")
    body("EnergyBoost had a lower mean loss than all three libraries here. Against "
         "CatBoost the mean difference changed from -0.001571 to +0.000300 after "
         "removing windmake and oiltemp, the two largest wins. The shift illustrates "
         "how much an overall average can depend on a small number of tasks.")
    h("Limits of the evidence")
    body("The evidence covers binary classification, finite encoded inputs and "
         "limited search grids. The two explanation scores assess concentration "
         "and sensitivity to reference weighting. They cannot establish human "
         "comprehension, causal importance or stability under data shift. "
         "We make no claim of general superiority or of leaderboard standing.")
    h("Selected references and companion material")
    for title, url in [
            ("Yuan and Lin. Model selection and estimation in regression with grouped variables.",
             "https://doi.org/10.1111/j.1467-9868.2005.00532.x"),
            ("Feature selection via regularized trees.", "https://arxiv.org/abs/1201.1587"),
            ("Gradient boosted feature selection.", "https://arxiv.org/abs/1901.04055"),
            ("Peter et al. Cost efficient gradient boosting.", "https://papers.nips.cc/paper_files/paper/2017/hash/4fac9ba115140ac4f1c22da82aa0bc7f-Abstract.html"),
            ("Erickson et al. TabArena. A living benchmark for machine learning on tabular data.",
             "https://arxiv.org/abs/2506.16791"),
            ("BoostPaths 255. Proofs, protocol, primary logs and reproduction instructions.",
             "https://github.com/AdamCage/BoostPaths/tree/v0.85.0/research/energy255")]:
        p.p(f'<link href="{url}" color="#00685D">{title}</link>', 10.1, 13.4, 6, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("EnergyBoost. A field penalty for shared Newton splits")
    c.setSubject("Sequential group regularization, sharp bounds and binary tabular classification")
    for page in (overview, method, bound, design, tasks, robustness, mechanisms, transport):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
