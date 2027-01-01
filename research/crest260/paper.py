"""CrestBoost technical report. Run from the repository root with --build, then without it."""
import argparse
from math import ceil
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

OUT = ROOT / "output/pdf/CrestBoost.pdf"
pdfmetrics.registerFont(TTFont("Math", str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf")))
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("crest", *LIBS)
POLICIES = ("crest", "loss", "scale", "base")
NAMES = dict(crest="CrestBoost", catboost="CatBoost", lightgbm="LightGBM", xgboost="XGBoost",
             loss="Loss only", scale="Scale only", base="Base paths")
URL = "https://github.com/AdamCage/BoostPaths/tree/v0.90.0/research/crest260"


def data(name, **filters):
    return p.rows(260, name, **filters)


def summary(panel="all"):
    return {r["method"]: r for r in data("summary", panel=panel)}


def paired(panel="all"):
    return {r["rival"]: r for r in data("paired", panel=panel)}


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
    text(L, 27, "CrestBoost    /    Calibrating paths in a fixed ensemble    /    Study 260", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   09", 8, "VB", TEAL, "right")
    c.showPage()


def example():
    # A query follows the right branch at every visited split.
    rank = (1, 3, 1, 5)
    y = p.y-24
    for i, value in enumerate(rank):
        x = L+58+i*100
        if i < 3:
            line(x+17, y, x+83, y, BROWN if i == 2 else TEAL, 1.5)
            line(x+15, y-7, x+32, y-23, LIGHT, 1.)
            c.setFillColor(LIGHT)
            c.circle(x+32, y-23, 3, stroke=0, fill=1)
    for i, value in enumerate(rank):
        x = L+58+i*100
        c.setFillColor(TEAL if i < 3 else BROWN)
        c.circle(x, y, 16, stroke=0, fill=1)
        text(x, y-3.3, "X"+str(value), 9, "VB", p.HexColor("#FFFFFF"), "mid")
    text(R-2, y-3.5, "stop here", 8.8, "VB", BROWN, "right")
    line(L+378, y, R-61, y, BROWN, 1.2)
    for i, demand in enumerate(("(1, 1)", "(3, 2)", "(3, 2)", "(5, 3)")):
        text(L+58+i*100, y-36, demand, 9.5, "VB", TEAL if i < 3 else BROWN, "mid")
    p.y = y-49
    p.note("A path with rank budget 4 and order budget 2. Numbers below each split give the demands "
           "if taken. The repeated test of X1 is allowed. At X5 we use the node value before branching.")


def method():
    begin(2, "Method", "Two budgets on a single path")
    body("The initial predictor is the average logit of six shared-threshold tree ensembles. Each node "
         "stores a score, so we can stop at an internal node. Each split tests one original field, "
         "possibly through a fitted univariate transformation.")
    h("Rank fields and count distinct fields")
    body("Sort fields by decreasing energy of retained Newton jumps. A split level contributes the "
         "sum of squared jumps weighted by regularized curvature and the squared learning rate. For an "
         "edge e let r be the largest field rank and h the number of distinct fields encountered up "
         "to and including its parent split. Stop before taking the first unaffordable edge.")
    example()
    h("Compile every budget into one set of scores")
    body("For a rank limit R and an order limit H, the stopped prediction includes an edge exactly "
         "when both demands fit. Write w for nonnegative weights on these budgets. The multiplier on "
         "a child-minus-parent increment is a sum over a rectangle.")
    formula("M(r, h) = Σ { w(R, H)  :  R ≥ r, H ≥ h }")
    body("Both demands are nondecreasing along a path. Thus each eligible increment has all of its "
         "ancestors. Starting with the root score times the total weight, propagate the rescaled "
         "increments to the leaves. Centering and calibration constants adjust the intercept. Every "
         "input now has the same logit as in the explicit mixture, including hybrid inputs for explanations.")
    h("A restriction beyond monotonicity")
    body("The mixed finite difference of M on the grid must be nonnegative and equal the corresponding "
         "weight. Conversely, summing these differences recovers M when the outside boundary is zero. "
         "A decreasing two-by-two block with rows (1, 0.8) and (0.8, 0) fails this test because its "
         "difference is -0.6. Missing budgets require zero differences. Unobserved demands can admit "
         "more than one completion.")
    p.note("The rank grid contains powers of two below the number of fields and the full rank. Each "
           "rank allows orders 1, 2, 3 and the maximum feasible order, capped at eight. Redundant entries "
           "are removed. The sum of the weights can exceed one.")
    end()


def attribution():
    begin(3, "Attribution theorem", "How much can one edge change?")
    body("Fix a query x and reference z. A coalition uses query values for its original fields and "
         "reference values for the rest. The value of the game is a logit. Write I for the indicator "
         "that a hybrid traverses one specified edge. Its path may test the same field several times.")
    h("Lemma   /   An exact contribution for an edge indicator")
    body("Intersect the requirements of all tests on each field. If neither endpoint can satisfy the "
         "requirements of one field, I is identically zero. Otherwise let u be the number of fields "
         "requiring their query value and v the number requiring their reference value. Remaining "
         "fields are free. The sum of absolute Shapley values of I is")
    formula("κ = ( 1{u > 0} + 1{v > 0} ) / binom(u + v, u)  ≤  1.")
    body("<b>Proof.</b> In a random field order I can turn on only when all query-required fields "
         "precede all reference-required ones. This happens with probability one over the binomial "
         "coefficient above. If u is positive, the last of those u fields gets a unit increase in "
         "that event. If v is positive, the first of those v fields gets a unit decrease. Symmetry "
         "splits each change equally within its class. When both classes occur the denominator is "
         "at least two. The bound is attained for u = v = 1.")
    h("Why the two observed paths are insufficient")
    body("In the equality case with one required field from each endpoint, neither pure endpoint "
         "takes the edge. A mixed input can still do so. The two field contributions are +0.5 and "
         "-0.5. Ignoring all edges absent from the query and reference paths can lose important "
         "explanation terms even when their sum vanishes.")
    h("A bound for the full ensemble")
    body("A path score is a constant plus its edge increments times their indicators. By linearity "
         "and the triangle inequality, a change in multipliers alters the attribution vector by at "
         "most the sum below. It runs over all edges of all six paths before averaging.")
    formula("‖φ(new) − φ(old)‖₁  ≤  (1/6) Σₑ |Mₑ(new) − Mₑ(old)| |incrementₑ| κₑ")
    body("With a rank cutoff, contributions to fields beyond that cutoff can only come from edges "
         "whose demand exceeds the cutoff. Restricting the sum to those edges therefore also bounds "
         "the omitted fields' total attribution mass. The full proof in theory.md covers weighted "
         "references and the corresponding perturbation of signed margins.")
    end()


def stability():
    begin(4, "Optimization", "Fitting for accuracy and stable explanations")
    body("For each budget, subtract its mean training logit from its validation column. Let Z be these "
         "centered predictions and let the intercept start at the full model's mean training logit. "
         "The calibrated logit adds a shift b and the linear combination Zw, with w nonnegative.")
    h("Hold the target field set fixed")
    body("Select 128 training queries and eight training references by a fixed random permutation. "
         "Use the first four references with equal weights. For each query, take the three largest "
         "absolute original field attributions, or one fewer than the number of fields if smaller. "
         "Keep this set T and its original signs fixed during fitting. Denote the size of T by k.")
    body("Allow a transfer of up to 10% of the mass from any initial references to any reserves. "
         "The reference polytope is the convex hull of 17 points, the nominal vector and 16 full "
         "transfers between single rows. At each point every attribution is linear in w.")
    body("Let m be the minimum over these points of the weakest signed selected contribution minus "
         "the largest absolute contribution outside T. A positive m preserves membership and signs "
         "throughout the polytope. The order within T can change.")
    h("A convex panel penalty")
    body("Let a be the nominal attribution vector and s the larger of 0.25 and the original Euclidean "
         "norm of a. For each query we charge the following quantity.")
    formula("Σ { (aⱼ / s)²  :  j outside T }  +  6 max(0, 0.15 / √k − m / s)²")
    body("The tail cost is quadratic. The second term is convex because the shortfall is a maximum "
         "of affine forms followed by a nondecreasing squared positive part. Add the average charge "
         "times 0.75 times the square root of the effective group count N to N times mean log loss. "
         "Individual ridge penalties make the minimizer unique.")
    h("A numerical bound without enumerating every constraint")
    body("A working set adds a worst contrast per query. At a candidate, a convex average of any "
         "subset of contrasts gives a lower bound on the maximum. Freeze these averages and minimize "
         "a quadratic lower approximation over the nonnegative orthant. The true objective evaluated "
         "at the candidate gives the upper bound. These two values bound the original optimum even "
         "when the search used a smoothed maximum or stopped early.")
    p.note("N is the squared calibration row count divided by the sum of squared group sizes. This "
           "scales the loss heuristically. The proof, constants, optimization gap and stopping rule "
           "are in theory.md, equations 7 to 9, and calibrate.py.")
    end()


def protocol():
    begin(5, "Study design", "Separate early stopping from calibration")
    body("All methods use the same 23 binary tasks, the same three outer folds per source and the "
         "same training, validation and test rows as study 259. Training determines the category "
         "vocabulary, its frequency ranks and numeric imputation. Test features enter the inherited "
         "duplicate exclusions. Earlier results informed development.")
    h("Two directions of fitting")
    y = p.y
    for i, title in enumerate(("TRAINING", "VALIDATION A", "VALIDATION B", "TEST")):
        x = L+i*124
        text(x+57, y-12, title, 8.35, "VB", MUTED, "mid")
        for j in range(2):
            col = (TEAL, BROWN, INK, MUTED)[i if j == 0 else (0, 2, 1, 3)[i]]
            y0 = y-43-j*30
            c.setFillColor(col)
            c.roundRect(x, y0, 114, 24, 2, fill=1, stroke=0)
            label = (("Grow trees", "Select length", "Calibrate", "Score mean"),
                     ("Grow trees", "Calibrate", "Select length", "Score mean"))[j][i]
            text(x+57, y0+8.5, label, 8.5, "VB", p.HexColor("#FFFFFF"), "mid")
    p.y -= 82
    p.note("Read by color within each row. Fit on training data, select prefixes on one validation "
           "half, then calibrate on the other. The test receives the mean of the two logits.")
    body("Whole validation groups are assigned at random without labels. Shared entity identifiers "
         "and identical encoded profiles are joined transitively. Each direction has six configurations "
         "and up to 1,536 rounds per configuration, stopping after 50 rounds without improvement. "
         "Configurations use the same seed sequence across methods.")
    h("Matched calibration for all methods")
    body("CatBoost, LightGBM and XGBoost use native categorical handling where applicable. All three "
         "fit a shift and nonnegative scale on the same complementary calibration rows. We report the "
         "uncalibrated predictions too. Counts of configurations agree. CPU budgets differ.")
    body("For CrestBoost, the two fits of each configuration share the same tree predicates up to "
         "the shorter prefix. Pad its response with zeros and average the two arrays and intercepts. "
         "The resulting six paths give the exact mean prediction. Agreement of the two signed top "
         "sets and positive margins would suffice for their preservation after averaging. The two "
         "sets can also disagree.")
    h("What counted as success")
    body("Against each calibrated library we required lower mean log loss, at least 12 task wins and "
         "a two-sided sign test passing Holm adjustment at 0.05 across three comparisons. We also "
         "required no higher fraction of fields for 90% of attribution mass and no lower stability "
         "of the signed top set. Each task contributes equally following equal averaging over folds.")
    end()


def overview():
    begin(1, "Results in brief", "CrestBoost\nCan we improve a fixed ensemble?")
    p.p("We fit a mixture of early exits from existing trees. Two limits govern how far a prediction "
        "can follow a path. A separate penalty rewards compact, stable lists of important fields.",
        11.6, 16., 10, "V", TEAL)
    h("A matched comparison on 23 binary tasks")
    s, a = summary(), paired()
    table(["Method", "Log loss", "ROC AUC", "Brier", "Wins", "Holm p"],
          [[NAMES[m], number(s[m]), number(s[m], "auc", 5), number(s[m], "brier", 5),
            a[m]["wins"]+" / 23" if m in a else "-", number(a[m], "holm3", 4) if m in a else "-"]
           for m in CORE], [102, 79, 74, 73, 82, 68], ("CrestBoost",), height=21.5)
    p.note("Wins count tasks on which CrestBoost had lower log loss. Calibrated libraries use the same "
           "validation halves and six settings per direction. Each source receives one vote.")
    body("CatBoost had the lowest mean log loss. CrestBoost passed the predictive criterion against XGBoost alone. The planned joint criterion for accuracy and explanations failed. The explanation penalty worsened log loss on 22 of 23 tasks relative to the same budget fit without it.")
    h("How much can the mean move?")
    x0, x1 = L+103, R-11
    lo = min(-.004, -ceil(abs(min(float(a[m]["low2"]) for m in LIBS))*250)/250)
    hi = max(.004, ceil(max(float(a[m]["high2"]) for m in LIBS)*250)/250)

    def pos(v):
        return x0+(x1-x0)*(v-lo)/(hi-lo)

    for i in range(round(250*lo), round(250*hi)+1):
        v = i/250
        x = pos(v)
        line(x, p.y-1, x, p.y-82, MUTED if v == 0 else LIGHT, 1 if v == 0 else .6)
        text(x, p.y-94, f"{v:+.3f}" if v else "0", 8.3, "V", MUTED, "mid")
    for j, m in enumerate(LIBS):
        y = p.y-14-27*j
        text(L, y-3, NAMES[m], 9, "VB")
        low, high, mid = (pos(float(a[m][k])) for k in ("low2", "high2", "delta"))
        color = BROWN if high > pos(0) else TEAL
        line(low, y, high, y, color, 2.2)
        for x in (low, high):
            line(x, y-4, x, y+4, color, 1.1)
        c.setFillColor(color)
        c.circle(mid, y, 4.1, fill=1, stroke=0)
    p.y -= 105
    p.note("Dots show CrestBoost minus comparator log loss. Bars span all means after dropping two "
           "tasks. These are sensitivity ranges. Values left of zero favor CrestBoost.")
    body("The direction of every mean difference survives deletion of any two tasks. CatBoost still leads without both Amazon and Whisky, two tables that motivated the preceding study. The small number of tasks and prior use of this panel limit inference.")
    h("What we can prove")
    body("The budget mixture can be compiled into the original tree structure, with no extra paths "
         "at prediction time. We give an exact formula for the attribution mass of an edge indicator "
         "and a computable bound on optimization error. These are fixed-model results. Predictive "
         "accuracy and readability on new inputs require separate evaluation.")
    end()


def tasks():
    begin(6, "23 tasks    /    331,189 test rows", "Task-level predictive results")
    body("Log loss is in nats. The first column gives the loss of CrestBoost. Each remaining column "
         "subtracts a comparator from CrestBoost. Negative values favor CrestBoost. Base denotes "
         "the same six paths averaged across complementary stopping splits without any calibration.")
    rows = data("mechanism")
    simpler = dict(roger_ebert="Film reviews", us_accidents_severity="US accidents",
                   bankmarketing="Bank marketing", bankchurn="Bank churn", jobchange="Job change")

    def label(t):
        return simpler.get(t, t.capitalize())

    table(["Source", "Log loss", "vs Cat", "vs Light", "vs XGB", "vs Base"],
          [[label(r["task"]), number(r, "crest", 5),
            *(f"{float(r['vs_'+m]):+.5f}" for m in (*LIBS, "base"))] for r in rows],
          [116, 77, 75, 75, 75, 75], [label(r["task"]) for r in rows if r["panel"] == "carte"],
          height=17.8, fs=8.35)
    p.note("Highlighted rows belong to CARTE. The other 18 tasks come from TabArena. All three native "
           "libraries use the matched scale and shift calibration. Values are averaged over three folds.")
    h("Between-panel variation")
    body("On TabArena the mean difference from CatBoost was +0.001540 across 18 tasks. On CARTE it was +0.005681 across five tasks. The largest shortfalls occurred on Amazon, US accidents, Michelin and Churn. The only task on which the explanation penalty lowered log loss relative to Loss only was Heloc.")
    end()


def controls():
    begin(7, "Controls", "What did the path budgets add?")
    a, s = paired(), summary()
    table(["Policy", "Log loss", "Mass 90", "Stable", "Free", "W / T / L"],
          [[NAMES[m], number(s[m]), *(pct(s[m], "exact_"+k)
            for k in ("mass90", "fixed10", "free10")),
            " / ".join(a[m][k] for k in ("wins", "ties", "losses")) if m != "crest" else "-"]
           for m in POLICIES], [101, 82, 72, 72, 71, 96], ("CrestBoost",), height=22)
    p.note("All four models use identical predicates. The attribution measures here are exact on every "
           "task. Wins, ties and losses refer to CrestBoost's log loss relative to each control.")
    body("<b>Base paths</b> retain the selected scores. <b>Scale only</b> fits a slope and shift. "
         "<b>Loss only</b> also fits the budget weights, with the same individual and total-weight "
         "penalties as CrestBoost. Only CrestBoost adds the two explanation penalties.")
    body("The loss-only control had the best mean log loss among the four variants. In a descriptive follow-up it beat Scale only on 14 tasks, the base paths on 15 and the calibrated libraries on 9, 19 and 20 tasks against CatBoost, LightGBM and XGBoost respectively. This post hoc comparison cannot replace the planned test.")
    h("A smaller tail penalty can be misleading")
    body("Multiplying all logits by a positive constant leaves signs, order and relative mass unchanged. "
         "With the original normalization fixed, halving all contributions cuts the squared tail cost "
         "by 75%. This motivates separating the common scale from changes in relative budget weights.")
    values = data("tail")
    rows = [("Total change", "tail_change"), ("Common scale", "magnitude"), ("Relative weights", "shape")]
    changes = [mean(float(v[k]) for v in values) for _, k in rows]
    for j, (name, _) in enumerate(rows):
        y = p.y-11-23*j
        text(L, y-3, name, 8.8, "VB")
        x = L+133
        color = (INK, BROWN, TEAL)[j]
        width = 240*changes[j]/changes[0]
        c.setFillColor(color)
        c.rect(x, y-5, width, 10, stroke=0, fill=1)
        text(R-4, y-3.1, f"{changes[j]:+.6f}", 9.2, "VB", color, "right")
    p.y -= 77
    p.note("CrestBoost minus Loss only. Each bar is a mean over 138 calibration fits, with the same "
           "128 training queries in both arms of each comparison. See scale.md for a counterexample.")
    body("About 73% of the decrease came from the overall scale. To obtain the two contributions, "
         "write the tail cost as squared total weight times the cost of the normalized mixture. "
         "For each factor multiply its change by the midpoint of the other factor. The two products "
         "sum exactly to the change in cost.")
    body("The explanation penalty yielded four additional stable lists in aggregate across 2,208 queries with a fixed baseline. Without that constraint the net gain was one. These counts compare the two budget fits after merging, using exact contributions.")
    end()


def explanations():
    begin(8, "Interpretability", "How stable were the leading fields?")
    s, e = summary(), summary("small")
    table(["Method", "Mass 90", "Stable", "Free", "Residual", "Mass 90*", "Stable*"],
          [[NAMES[m], *(pct(s[m], k) for k in ("mass90", "fixed10", "free10", "relative")),
            pct(e[m], "mass90"), pct(e[m], "fixed10")] for m in CORE],
          [91, 67, 63, 64, 69, 73, 64], ("CrestBoost",), height=22, fs=8.05)
    p.note("The first four measures cover all 23 tasks. Asterisks restrict the comparison to eight "
           "tables with at most ten fields and complete enumeration. Smaller mass fractions and residuals "
           "are better. Higher stability is better.")
    body("<b>Mass 90</b> measures the share of fields needed for 90% of absolute attribution mass. "
         "<b>Stable</b> counts queries that retain the same top field set and signs under all transfers "
         "of up to 10% reference mass, holding the baseline logit fixed. <b>Free</b> removes the "
         "baseline restriction. <b>Residual</b> measures how much of the original absolute logit gap "
         "remains after restoring only the selected fields on the reference rows and predicting again.")
    h("The same field game for every model")
    body("Use the first 32 test examples and eight training references per fold, for 2,208 queries "
         "per method. The assessment uses its own reference selection procedure. It can reuse training "
         "rows from the calibration panel. The top fields are determined anew for the final models.")
    body("On wider tables each query and reference share the same four sampled permutations and their "
         "reversals across methods. This approximation preserves the sum of all contributions but can "
         "alter their ranking. To measure that effect we also compute exact field attributions for all "
         "four research variants.")
    h("Comparative evidence")
    body("CrestBoost used fewer fields than CatBoost, with lower stability. It met both explanation criteria against LightGBM on the full panel, and used more fields than XGBoost. On the eight fully enumerated tasks its stability trailed all three libraries.")
    body("Exact evaluation on all tasks gave CrestBoost a 44.79% mass fraction and 55.93% stability. The mean absolute stability discrepancy on 45 wide folds was 3.40 percentage points. The errors of the library estimates are unknown. On the small tables exact CrestBoost contributions agreed with enumeration to within 5e-15.")
    p.note("The diagnostic concerns fixed-reference explanations of the logit. We did not test how "
           "well people understood the explanations or whether the hybrid rows were realistic.")
    end()


def scope():
    begin(9, "Limits and resources", "Scope, costs and reproducibility")
    s = summary()
    cpu = {m: mean(float(v["cpu"]) for v in data("resources", method=m)) for m in CORE}
    table(["Method", "Matched", "No calibration", "Study 259", "CPU seconds"],
          [[NAMES[m], number(s[m]), number(s["plain_"+m if m in LIBS else "base"]),
            number(s["old_"+m if m in LIBS else "old_solo"]), f"{cpu[m]:.2f}"] for m in CORE],
          [101, 83, 110, 93, 104], ("CrestBoost",), height=22)
    p.note("The error columns show mean log loss. Study 259 used a single validation split and "
           "fixed library seeds. The older analogue for CrestBoost is Solo, its tree-growing procedure. "
           "Mean CPU seconds per fold exclude replay. CrestBoost includes all four variants.")
    h("What is known and what remains uncertain")
    body("These tasks informed method development. Stratification and repeated entities limit "
         "independence. The sign tests ignore ties within 1e-12 and assume independent task signs. "
         "They do not account for the earlier selection of the algorithm or benchmark. A separate "
         "evaluation on new sources is needed before claiming transfer.")
    body("Study 260 fixed its protocol locally. Independent fitting reproduced 2,484 library paths "
         "and 828 shared research paths, including their calibration records. The repeated test scores "
         "and attribution audits were byte-identical. The scale diagnostic was added after examining "
         "the training penalties and before scoring new test predictions.")
    fits = data("calibration", method="crest")
    sizes = data("resources", method="crest")
    h("Numerical checks")
    body(f"All {len(fits)} fits had an objective gap below 0.00001. Merging reduced the mean "
         f"tree count from {mean(int(v['retained_both']) for v in sizes):,.1f} to "
         f"{mean(int(v['deployed']) for v in sizes):,.1f}. The largest absolute logit discrepancies "
         "in the checks of compilation and merging were below 2e-14. These checks cover fixed "
         "predictions and optimization on calibration inputs.")
    p.note("From the release archive, run python -BS research/crest260/verify.py to rebuild the "
           "tables in memory and verify the checksums. The replication guide also covers new fits.")
    h("How the method relates to prior work")
    body("Forest Garrote already groups parent-to-child increments for nonnegative reweighting. "
         "Hierarchical shrinkage also rewrites node values on fixed trees. Here a joint law on rank "
         "and order budgets couples the multipliers. Signed attribution margins enter a convex "
         "calibration problem. No priority claim is made for the individual ingredients.")
    for label, url in [
        ("Meinshausen (2009). Forest Garrote and rule groups.", "https://arxiv.org/abs/0906.3590"),
        ("Agarwal et al. (2022). Hierarchical shrinkage.", "https://proceedings.mlr.press/v162/agarwal22b.html"),
        ("Laberge et al. (2023). Attribution agreement across models.",
         "https://jmlr.org/papers/v24/23-0149.html"),
        ("Cifuentes et al. (2024). Attribution under distributional uncertainty.",
         "https://arxiv.org/abs/2401.12731"),
        ("Study 260. Proofs, protocol, related work, software and replication guide.", URL)]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.05, 12.2, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("CrestBoost. Can we improve a fixed ensemble?")
    c.setSubject("Nested field budgets, calibrated logits and stable explanations")
    for page in (overview, method, attribution, stability, protocol, tasks, controls, explanations, scope):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
