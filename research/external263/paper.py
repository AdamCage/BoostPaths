"""External transfer of WeaveBoost. Run from the repository root with --build, then without it."""
import argparse
from pathlib import Path
from statistics import mean
import sys

import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.shift239 import paper as p
from research.shift239.paper import (c, begin, text, table, line, h, L, R, TEAL, MUTED,
                                     BROWN, INK, FAINT, LIGHT)

OUT = ROOT / "output/pdf/ExternalTransfer.pdf"
pdfmetrics.registerFont(TTFont("Math", str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf")))
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("weave", *LIBS)
NAMES = dict(weave="WeaveBoost", catboost="CatBoost", lightgbm="LightGBM", xgboost="XGBoost",
             strand="StrandBoost", bare="No tables", tree="Strand trees")
URL = "https://github.com/AdamCage/BoostPaths/tree/v0.93.0/research/external263"


def data(name, **filters):
    return p.rows(263, name, **filters)


def summary(panel="all"):
    return {r["method"]: r for r in data("summary", panel=panel)}


def paired(panel="all"):
    return {r["rival"]: r for r in data("paired", panel=panel, metric="loss")}


def number(row, field="loss", digits=6):
    return f"{float(row[field]):.{digits}f}"


def pct(row, field):
    return f"{float(row[field])*100:.2f}%"


def body(value):
    p.p(value, 12.35, 17.1, 10)


def formula(value):
    p.y -= 13
    text(p.W/2, p.y, value, 10.6, "Math", INK, "mid")
    p.y -= 12


def end():
    print(f"Page {p.page}, space left {p.y-49:.1f} pt")
    if p.y < 49:
        raise ValueError(f"Page {p.page} overflow")
    line(L, 43, R, 43)
    text(L, 27, "WeaveBoost    /    Transfer to new sources    /    Study 263", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   08", 8, "VB", TEAL, "right")
    c.showPage()



TASKS = dict(ttc="Subway", shelter="Shelter", gas="Gas drift", icu="Intensive care",
             circor="CirCor", parkinson="Parkinson", mice="Mice", musk="Musk 2", trans="Translocation")


def design():
    begin(2, "Evaluation design", "Six grouped tasks and three future periods")
    body("For each grouped task, three test folds cover the data once. We link records through "
         "domain keys and identical raw predictor profiles, then assign connected components "
         "to roles. Each training portion excludes both the test fold and an inner validation set. "
         "We check for repeated encoded profiles across roles at single precision.")
    rows = {r["task"]: r for r in data("mechanism")}
    values = []
    for t, target in zip(TASKS, ("Delay among incidents", "No space available", "Ethanol",
        "In-hospital death", "Abnormal outcome", "Participant class", "Genotype",
        "Molecule label", "Project success"), strict=True):
        r = rows[t]
        values.append([TASKS[t], target, r["fields"], f'{int(r["rows"]):,}', f'{int(r["units"]):,}'])
    table(["Source", "Target", "Fields", "Test rows", "Units"], values, [108, 166, 56, 76, 62],
          list(TASKS.values())[:3], height=20, fs=8.75)
    p.note("Shaded rows use later periods. The two Toronto tasks use quarters 1–2, 3 and 4 of 2024 "
           "in sequence. Gas uses series 1–6, 7–8 and 9–10. All other rows cover three test folds. "
           "CirCor uses demographics and body measurements. No heart sounds enter the model.")
    h("How many observations should each subject contribute?")
    body("There are 6,598 conformations for just 102 molecules in Musk. One molecule has "
         "1,044 conformations. Giving every row the same weight would give this molecule "
         "more than a seventh of the total weight. We average row losses within each "
         "molecule and then average the 102 values.")
    formula("L = (1 / U) Σᵤ (1 / nᵤ) Σᵢ∈ᵤ log(1 + exp((1 − 2yᵢ) fᵢ))")
    body("Here U counts scoring units, n counts rows in a unit and f is the logit. We apply "
         "the same rule to participants, animals and linked CirCor patients. Other tasks use "
         "one vote per prepared row. All units in all test folds of a source receive equal "
         "weight. Finally we give each source one ninth of the total weight.")
    h("A split group and a scoring unit can differ")
    body("For CirCor, 70 pairs of visits belong to the same patient. The outcome changes "
         "between visits in 13 pairs. Patients with identical profiles must also travel "
         "together across splits. This leaves 764 groups for splitting and 872 patients "
         "for scoring. The model still predicts a separate outcome at each visit.")
    end()


def procedure():
    begin(3, "Transfer protocol", "What was fixed before prediction?")
    body("Each procedure learns from scratch on each split. We kept the WeaveBoost settings "
         "from study 262. We also retained the earlier library grids, including the rule "
         "that adjusts the LightGBM minimum leaf size for small training sets. We fixed "
         "the code, data fingerprints, roles, targets and criteria locally.")
    h("How WeaveBoost grows a tree")
    body("A common threshold is offered to open parents. A branch can defer the test if "
         "it would leave too few examples in a child. It can accept a different test in a later "
         "round. On the two deepest trajectories, a penalty draws the parent-specific Newton "
         "jumps toward a common jump when evidence for heterogeneity is weak.")
    formula("jumpⱼ = μ + (1 − 0.45 √(ν / R))₊ (zⱼ / dⱼ − μ)")
    body("Here z is the centered gradient contrast, d the ridge-adjusted curvature and "
         "the common jump is the d-weighted mean of the local ratios z/d. R measures their "
         "weighted dispersion. The noise trace sets the penalty scale. At zero "
         "dispersion we take the common jump. The outer penalty and learning rate rescale "
         "the result. Study 262 derives the threshold score.")
    body("The learner also builds lookup tables on selected field combinations. A validation "
         "fit sets nonnegative weights on the tree predictions, versions restricted to "
         "leading fields and blocks of tables. The combined logit supports exact field "
         "attribution against a finite reference set.")
    h("Validation is reused in two directions")
    y = p.y-6
    cols = (L, L+112, L+293, R)
    for i, labels in enumerate((("Direction", "Half A", "Half B"), ("First", "Stop trees", "Calibrate"),
                                ("Second", "Calibrate", "Stop trees"))):
        for j, lab in enumerate(labels):
            a, b = cols[j], cols[j+1]
            c.setFillColor(INK if not i else FAINT if lab == "Calibrate" else LIGHT)
            c.rect(a, y-27*i-25, b-a-2, 25, stroke=0, fill=1)
            text((a+b)/2, y-27*i-16, lab, 9.5, "VB", FAINT if not i else INK, "mid")
    p.y = y-91
    body("We preserve validation groups and encoded duplicates in the same half. Each direction "
         "uses six settings with a 1,536-round cap and patience of 50. For each library, "
         "calibration adjusts the intercept and a nonnegative scale on the mean logit. "
         "The deployed prediction averages the two calibrated logits.")
    body("The evaluation weights on repeated subjects do not change the fitting or stopping "
         "objectives. A difference in performance can arise from the split rule, weighting, "
         "calibration or model class. Equal numbers of settings allow different CPU costs.")
    end()


def scope():
    begin(8, "Verification", "Reproducibility and limits")
    rows = []
    for m in (*CORE, "strand"):
        r = data("resources", method=m)
        rows.append([NAMES[m], *(f"{mean(float(v[k]) for v in r):,.1f}"
                     for k in ("cpu", "retained_both", "deployed")), sum(int(v["cap_hits"]) for v in r)])
    h("Training cost over 21 splits")
    table(["Method", "CPU seconds", "Retained", "Deployed", "Cap hits"], rows, [112, 104, 85, 82, 70],
          ["WeaveBoost"], height=21)
    p.note("Means per split on a shared Intel i7-14700KF, one compute thread per learner. Cap hits count "
           "trajectories reaching 1,536 rounds across all splits. Both tree calibration controls "
           "are timed for the two research models. They share common prefixes at deployment. Tree "
           "counts omit table lookups. Preprocessing, explanation time and inference are excluded.")
    body("The validation log fixes 105 fits. Two library training runs matched on 756 trajectories. "
         "Refitting and recalibrating the models reproduced all 210 external evaluations, including "
         "the prediction fingerprints and 84 attribution audits. The archive retains aggregate "
         "scores, data recipes, code and checksums. Original records remain with their providers.")
    h("What this panel can tell us")
    body("Each task has a single vote. The test assumes independent signs across sources. "
         "The Toronto tasks can share calendar shocks. Overlapping training sets make fold "
         "results dependent. Repeating the computation cannot add independent evidence. "
         "The sources are a targeted sample with one horizon for each temporal task.")
    body("The study compares fixed binary classifiers under one allocation of training effort. "
         "It cannot establish leadership after equal-budget tuning, on regression, or against "
         "neural ensembles and pretrained models. The code and design were frozen locally. "
         "There was no external registration or independent replication.")
    h("Supporting material")
    p.p("<b>python -BS research/external263/verify.py</b>", 9.5, 13, 7, "V")
    for label, url in [
        ("Source definitions, versions, links and use conditions", URL+"/data.md"),
        ("Scoring units, tests and dependence assumptions", URL+"/estimands.md"),
        ("Related work on benchmark reuse, temporal testing and subject leakage", URL+"/related.md"),
        ("WeaveBoost algorithm, derivations and development results", URL.split("/research/")[0]+"/research/262.md")]:
        p.p(f'<link href="{url.replace("/tree/", "/blob/")}" color="#00685D">{label}</link>', 9.1, 13, 4, "V")
    end()


def differences():
    begin(4, "Loss by source", "Where does the difference come from?")
    body("Each mark compares WeaveBoost with the named library on one source. The horizontal "
         "axis shows the difference in mean log loss within the source, in thousandths "
         "of a nat. Marks to the left of zero favor WeaveBoost.")
    rows = {r["task"]: r for r in data("mechanism")}
    order = sorted(rows, key=lambda t: float(rows[t]["vs_catboost"]))
    y = p.y-10
    colors = [TEAL, BROWN, MUTED]
    for j, m in enumerate(LIBS):
        x = L+118+j*117
        line(x, y, x+12, y, colors[j], 3.2)
        text(x+18, y-3, NAMES[m], 8.6, "VB", colors[j])
    p.y = y-20
    y = p.y
    bound = max(abs(float(r["vs_"+m])) for r in rows.values() for m in LIBS)*1000
    import math
    tick = 5*math.ceil(bound/10)
    zero = (L+111+R-23)*.5
    scale = (R-23-zero)/(tick*2)
    for k in range(-2, 3):
        x = zero+k*tick*scale
        line(x, y, x, y-9*30, INK if not k else LIGHT, .95 if not k else .5)
        text(x, y-284, str(k*tick), 8.5, "V", MUTED, "mid")
    for i, t in enumerate(order):
        yy = y-15-i*30
        text(L, yy-3, TASKS[t], 8.8, "VB", INK)
        line(L, yy-15, R, yy-15, LIGHT, .35)
        for j, m in enumerate(LIBS):
            delta = float(rows[t]["vs_"+m])*1000
            x, z = zero+scale*delta, yy-6*(j-1)
            line(zero, z, x, z, colors[j], 1.65)
            c.setFillColor(colors[j])
            c.circle(x, z, 2.45, fill=1, stroke=0)
    p.y = y-296
    p.note("Sorted by difference from CatBoost. A large gain can offset several smaller losses "
           "in the mean. Every source contributes just one sign to the paired test.")
    h("Removing influential sources")
    r = paired()
    table(["Rival", "Mean", "Median", "Omit any one", "Omit any two"],
          [[NAMES[m], number(r[m], "delta", 5), number(r[m], "median", 5),
            *(f'{float(r[m]["low"+k]):+.4f} to {float(r[m]["high"+k]):+.4f}' for k in "12")]
           for m in LIBS], [90, 66, 66, 123, 123], height=20, fs=8.3)
    p.note("Values in nats. The last two columns give the minimum and maximum remaining mean "
           "over every deletion of the indicated size. These sensitivity ranges have no "
           "confidence level.")
    body("Mice, Gas and Musk together account for 86% of the net loss gap to CatBoost. "
         "They have different dependence structures. Mice has exactly 15 measurements per "
         "animal, Gas uses successive batches and Musk has highly variable group sizes.")
    end()


def explanations():
    begin(7, "Field attribution", "Which explanations stay the same?")
    s, small = summary(), summary("exact")
    body("For each query we rank fields by absolute Shapley value for the model logit. "
         "Each coalition takes the indicated fields from the query and the rest from "
         "a training reference. All methods use the same test queries and reference rows.")
    table(["Method", "Mass 90", "Stable", "Free", "Residual", "Mass 90*", "Stable*"],
          [[NAMES[m], *(pct(s[m], k) for k in ("mass90", "fixed10", "free10", "relative")),
            pct(small[m], "mass90"), pct(small[m], "fixed10")] for m in CORE],
          [94, 68, 61, 58, 71, 76, 63], ("WeaveBoost",), height=22, fs=8.25)
    p.note("First four columns cover all nine sources. Asterisks mark four tasks with at most ten "
           "fields and exact enumeration for every method. Each source has equal weight, with "
           "equal weights for its folds. Lower Mass 90 and Residual are preferable.")
    h("Two requirements for the joint comparison")
    body("<b>Mass 90</b> is the fraction of input fields needed to carry 90% of the absolute "
         "attribution. <b>Stable</b> is the share of queries whose three leading fields keep "
         "their membership and signs under transfers of up to 10% of reference mass, holding "
         "the baseline logit fixed. We ask for a smaller or equal fraction and greater or "
         "equal stability against every library.")
    body("Four training rows form the initial reference distribution and four serve as reserves. "
         "<b>Free</b> allows the baseline to change. <b>Residual</b> is the relative absolute logit "
         "gap after restoring only the three leading fields on reference rows and predicting again.")
    p.note("On Translocation, LightGBM has AUC 0.5 and no active lists. The protocol assigns "
           "it 100% Mass 90 and zero stability on that source. This convention affects both means.")
    h("Sensitivity to permutation sampling")
    wide = [g for g in data("games", method="weave") if g["kind"] == "sample"]
    gap = mean(abs(float(g["fixed10"])-float(g["exact_fixed10"])) for g in wide)*100
    cross = max(float(r["cross"]) for r in data("games", method="weave", kind="exact"))
    body("Each method has 672 queries over 21 splits. On the 13 wider splits we use four "
         "field permutations plus their reversals per query and reference. We also evaluate "
         "WeaveBoost exactly. On the eight smaller splits this agrees with enumeration to "
         f"within {cross:.2e} on every contribution and baseline.")
    body(f"Over the wider splits, the mean absolute difference between sampled and exact "
         f"WeaveBoost stability is {gap:.2f} percentage points. Its exact nine-source stability is "
         f'{pct(s["weave"], "exact_fixed10")}. We lack this check for the libraries. '
         "Hybrid records can contain inconsistent calendar fields. Stability cannot establish "
         "whether people understand or use an explanation correctly.")
    end()


def controls():
    begin(6, "Mechanism checks", "What do the new trees and tables add?")
    s, r = summary(), paired()
    body("We compare two tree learners with the same match tables before calibration. "
         "For each learner we then disable the tables and recalibrate using exactly the same "
         "tree paths. We use the primary scoring rule on each of the nine sources.")
    table(["Tree learner", "With tables", "Trees only", "Change", "Wins with tables"],
          [[NAMES[a], number(s[a]), number(s[b]),
            f'{float(s[a]["loss"])-float(s[b]["loss"]):+.6f}',
            str(sum(float(q[col]) < -1.e-12 for q in data("mechanism")))]
           for a, b, col in (("weave", "bare", "vs_bare"), ("strand", "tree", "strand_vs_tree"))],
          [110, 93, 86, 88, 110], ["WeaveBoost"], height=23)
    p.note("Change subtracts the trees-only loss from the full model loss. Wins count sources with "
           "a reduction larger than 1e-12. These comparisons are descriptive.")
    rows = data("growth")
    def total(k):
        return sum(float(g[k]) for g in rows)

    gain = float(s["bare"]["loss"])-float(s["tree"]["loss"])
    body(f'WeaveBoost wins {r["strand"]["wins"]} of nine comparisons with StrandBoost. '
         f'The mean difference with tables is {float(r["strand"]["delta"]):+.6f} nats. '
         f'Without tables it is {gain:+.6f}. The difference between these contrasts '
         f'is {float(r["strand"]["delta"])-gain:+.6f}. Recalibration is part of each contrast.')
    h("Did deferred branches actually split?")
    body(f'Of {total("nodes"):,.0f} accepted splits, {total("resumed"):,.0f} occur after a deferral '
         f'({total("resumed")/total("nodes"):.2%}). The two deepest trajectories per split '
         f'contain {total("deep_multiple"):,.0f} levels that split multiple parents. A common '
         f'jump replaces all contrasts on {total("deep_fused"):,.0f} such levels. The inner '
         f'penalty retains {total("deep_after")/total("deep_before"):.2%} of their aggregate '
         'contrast energy before the outer penalty.')
    h("Where tables help and hurt")
    body("Adding tables improves WeaveBoost by 0.00955 nats on Parkinson. It increases "
         "loss by 0.00737 on Musk and 0.00619 on Mice. A blanket decision to remove them "
         "would sacrifice the largest observed improvement and would leave most of the "
         "average gap to CatBoost intact.")
    h("Library calibration on the same trajectories")
    table(["Library", "With calibration", "Original scale", "Change"],
          [[NAMES[m], number(s[m]), number(s["plain_"+m]),
            f'{float(s[m]["loss"])-float(s["plain_"+m]["loss"]):+.6f}'] for m in LIBS],
          [114, 110, 110, 90], height=20)
    body("The original scale averages logits from both stopping directions. Each calibration "
         "uses only the complementary half of the validation data. The primary comparison "
         "always uses the calibrated library predictions, regardless of the sign of this change.")
    end()


def overview():
    begin(1, "Study 263   /   Binary classification", "Does WeaveBoost transfer to new data?")
    body("<b>CatBoost beat WeaveBoost on seven of nine tasks.</b> "
         "We refitted the frozen procedure on nine sources outside the development panel. "
         "Six tasks hold out groups and three hold out future periods. The 21 test splits "
         "contain 36,927 records and 28,849 scoring units.")
    s, r = summary(), paired()
    table(["Method", "Log loss", "Brier", "AUC", "Wins", "Sign p", "Holm p"],
          [[NAMES[m], number(s[m]), number(s[m], "brier", 5), number(s[m], "auc", 4),
            *(["–"]*3 if m == "weave" else [r[m]["wins"]+" / 9", number(r[m], "p", 4),
                                               number(r[m], "holm3", 4)])] for m in CORE],
          [107, 82, 72, 60, 53, 62, 65], ["WeaveBoost"], height=24, fs=8.85)
    p.note("Each row reports the mean of nine source scores. Wins count sources where WeaveBoost "
           "has lower log loss than the indicated calibrated library. AUC averages within-fold "
           "rank scores with scoring-unit weights. Higher AUC is preferable.")
    h("Interpretation")
    body("The two WeaveBoost wins against CatBoost come from the same city in the same "
         "year. The margin on registered subway incidents is 0.00015 nats and the margin on "
         "shelter occupancy is 0.00208. CatBoost leads on all six tasks with held-out groups "
         "and on the future sensor measurements. Its mean lead survives removal "
         "of any two sources.")
    body("WeaveBoost has lower average loss than LightGBM and XGBoost. Neither comparison "
         "passes the statistical criterion. Its leading fields retain their signs and membership "
         "more often on average than those of any rival. XGBoost concentrates 90% of attribution "
         "mass on a smaller mean fraction of fields. The joint criterion fails.")
    h("What would qualify as a positive result?")
    body("For each rival we require lower mean log loss and at least five wins, with a two-sided "
         "exact sign test passing Holm adjustment at 0.05 over three rivals. Ties within 1e-12 "
         "are omitted. We also check compactness and signed list stability on a common "
         "attribution game. A joint pass requires all five criteria against each library.")
    body("Nine sources give limited power. Without ties, passing all three adjusted tests "
         "requires two unanimous wins and at least eight victories in the third comparison. "
         "Falling short cannot establish equivalence.")
    end()


def sensitivity():
    begin(5, "Sensitivity", "How much depends on the scoring rule?")
    h("Mean log loss under different source weights")
    panels = (("All nine", "all"), ("New groups", "grouped"), ("Future periods", "temporal"),
              ("Toronto as one", "toronto_once"), ("Without Toronto", "no_toronto"),
              ("Equal rows and folds", "all"))
    values = []
    for label, panel in panels:
        key = "row_loss" if label.startswith("Equal") else "loss"
        values.append([label, *[number(summary(panel)[m], key, 5) for m in CORE]])
    table(["Panel", *(NAMES[m] for m in CORE)], values, [132, 92, 82, 86, 78], ["All nine"], height=21)
    p.note("Toronto as one averages the two city scores before giving the city one of eight votes. "
           "The last row first weights test records equally within a fold and then gives each fold "
           "within a source equal weight, as on the development panel.")
    body("Gas contributes most of the average improvement over LightGBM and XGBoost. "
         "Removing it leaves advantages of 0.00155 and 0.00570 nats. Removing a second source "
         "can reverse either contrast. CatBoost still leads under every weighting in the table.")
    h("When multiple measurements are available")
    scores = {(r["task"], r["method"]): r for r in data("by_task")}
    table(["Task", "Unit loss", "Rows", "Pooled", "CatBoost", "LightGBM", "XGBoost"],
          [[TASKS[t], *(number(scores[t, "weave"], k, 4) for k in ("loss", "row_loss", "pooled_loss")),
            *(number(scores[t, m], "pooled_loss", 4) for m in LIBS)]
           for t in ("musk", "mice", "parkinson")],
          [86, 70, 56, 61, 71, 74, 67], height=20, fs=8.4)
    p.note("First three numbers on each row are for WeaveBoost. The three library columns show "
           "pooled loss only. Pooling predicts the shared label from the mean probability across "
           "all measurements of the same subject. This changes the prediction target.")
    body("Musk illustrates a reversal. With equal weight per molecule, CatBoost has a loss "
         "of 0.66324 and leads by 0.01723. Under the row and fold weighting it scores 0.38852 "
         "and trails by 0.01751. Pooling probabilities restores its lead. Subject weights are "
         "uniform across measurements in Mice, where the CatBoost lead is largest.")
    body("On the two future Gas series WeaveBoost scores 0.0594 and 0.3057. LightGBM "
         "scores 0.0206 and 0.4319. The ranking changes across series. Giving the two periods "
         "equal weight still leaves CatBoost first at 0.1614 against 0.1826 for WeaveBoost.")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("Does WeaveBoost transfer to new data?")
    c.setSubject("Transfer to nine external sources with future periods and held-out groups")
    for page in (overview, design, procedure, differences, sensitivity, controls, explanations, scope):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
