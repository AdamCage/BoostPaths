"""StrandBoost technical report. Run from the repository root with --build, then without it."""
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

OUT = ROOT / "output/pdf/StrandBoost.pdf"
pdfmetrics.registerFont(TTFont("Math", str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf")))
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("strand", *LIBS)
POLICIES = ("strand", "tree", "single", "diagonal")
NAMES = dict(strand="StrandBoost", catboost="CatBoost", lightgbm="LightGBM", xgboost="XGBoost",
             tree="Trees only", single="One field", diagonal="Diagonal")
URL = "https://github.com/AdamCage/BoostPaths/tree/v0.91.0/research/strand261"


def data(name, **filters):
    return p.rows(261, name, **filters)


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
    text(L, 27, "StrandBoost    /    Evidence from matches between groups    /    Study 261", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   10", 8, "VB", TEAL, "right")
    c.showPage()


def overview():
    begin(1, "Results in brief", "StrandBoost\nLearning from matches across groups")
    p.p("When two records share a category, how strongly is that match associated with similar "
        "outcomes? We estimate this relationship jointly for overlapping groups "
        "of fields and use it to regularize small lookup tables alongside boosted trees.",
        11.6, 16., 10, "V", TEAL)
    h("A matched comparison on 23 binary tasks")
    s, a = summary(), paired()
    table(["Method", "Log loss", "ROC AUC", "Brier", "Wins", "Holm p"],
          [[NAMES[m], number(s[m]), number(s[m], "auc", 5), number(s[m], "brier", 5),
            a[m]["wins"]+" / 23" if m in a else "-", number(a[m], "holm3", 4) if m in a else "-"]
           for m in CORE], [102, 79, 74, 73, 82, 68], ("StrandBoost",), height=21.5)
    p.note("Wins count tasks on which StrandBoost had lower log loss. The calibrated libraries use "
           "the same validation halves and six settings per direction. Each source receives one vote.")
    body("StrandBoost met the predictive criteria against LightGBM and XGBoost. It won a majority "
         "of tasks against CatBoost, but CatBoost retained the lowest mean loss. The difference "
         "between them is small enough to change sign when one task is removed.")
    h("How much can the mean difference move?")
    x0, x1 = L+103, R-11
    lo, hi = -.012, .004

    def pos(v):
        return x0+(x1-x0)*(v-lo)/(hi-lo)

    for i in range(-3, 2):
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
    p.note("Dots show StrandBoost minus comparator log loss. Bars span all means after dropping two "
           "tasks. These are sensitivity ranges. Values left of zero favor StrandBoost.")
    h("What the new estimator added")
    body("Adding tables to the same trees reduced mean log loss by 0.000952. Modeling correlations "
         "between matches improved on a diagonal approximation in 17 of 23 tasks and reduced the mean "
         "number of active tables from 114 to 30. These comparisons are descriptive.")
    body("The joint criterion for predictions and explanations failed. Explanations used fewer fields "
         "than CatBoost but their leading fields were less stable. The 23 tasks had informed the design, "
         "so independent validation is still needed.")
    end()


def example():
    begin(2, "Statistical unit", "When do two rows count as evidence?")
    body("Imagine a model for resource access. Many requests come from the same person. A resource, "
         "a job title and a department can also identify nearly the same set of requests. Counting "
         "each match independently credits both repeated records and redundant fields.")
    h("One unit of weight per pair of distinct groups")
    y = p.y-26
    rows = (("A", 2), ("B", 3), ("C", 1))
    ids = [g for g, n in rows for _ in range(n)]
    sizes = dict(rows)
    step = 22
    left = L+25
    for i, g in enumerate(ids):
        text(left+i*step+10, y+9, g, 8, "VB", MUTED, "mid")
        text(L+11, y-14-i*step, g, 8, "VB", MUTED, "mid")
        for j, k in enumerate(ids):
            z = y-(i+1)*step
            v = sizes[g]*sizes[k]
            shade = {2: TEAL, 3: p.HexColor("#277C72"), 6: p.HexColor("#D1E6E4")}
            c.setFillColor(FAINT if g == k else shade[v])
            c.rect(left+j*step, z, step-1, step-1, stroke=0, fill=1)
            if g != k:
                text(left+j*step+10, z+7, "1/"+str(v), 7.6, "V",
                     INK if v == 6 else p.HexColor("#FFFFFF"), "mid")
    for i, (heading, desc) in enumerate((
            ("Within-group pairs are omitted", "Blank blocks provide no evidence of transfer."),
            ("The A to B block contains six pairs", "Each gets 1/6. The B to A block also totals one."),
            ("Duplicating all records of B", "leaves these weighted moments unchanged."))):
        text(L+188, y-12-43*i, heading, 10.1, "VB", TEAL)
        text(L+188, y-28-43*i, desc, 9.15, "V", MUTED)
    p.y = y-146
    p.note("Example with six rows in three groups. The weights apply to the moment calculation for "
           "a fixed partition dictionary. Other parts of training can change under replication.")
    h("Remove a free background effect for each endpoint")
    body("A partition can group requests by a single field, a tuple of up to three fields, or a "
         "bucket of training support. M is one if the two rows share a cell and zero otherwise. On "
         "the allowed pairs subtract the best weighted least-squares fit of the form s(i) + s(j).")
    body("Call the residual F. Every weighted row sum of F is zero. Its score b is the weighted "
         "inner product with the product of the responses. Shifting every response by a common "
         "constant adds only endpoint terms to that product, so the score stays the same.")
    h("When a key cannot contribute")
    body("For at least three groups the projected equality indicator vanishes exactly in two cases. "
         "Either no cell crosses groups, or all rows outside at most one group have the same value. "
         "Both cases tell us little about repeatable differences between values.")
    body("<b>Example.</b> Suppose every row of A and C has the same value and B is mixed. Give "
         "each row with the common value an endpoint effect of 0.5 and all other rows an effect "
         "of -0.5. Every admissible match is exactly the sum of its effects. The pairs on which "
         "that sum would be negative lie entirely inside B, so the residual is zero.")
    end()


def theory():
    begin(3, "Projection and covariance", "Computing shared effects from cell counts")
    body("We sum over ordered pairs from different groups. A row in group g has weight 1/n(g), "
         "and pair weights are products. Write G for the number of groups. Let m(i) be the total "
         "weight of matching rows outside the group of i. Let m(g) denote its group mean.")
    h("Closed form on the complete multipartite graph")
    formula("S = Σ m(g) / [2(G − 1)]              s(g) = [m(g) − S] / (G − 2)")
    formula("s(i) = s(g) + [m(i) − m(g)] / (G − 1)          Fᵢⱼ = Mᵢⱼ − s(i) − s(j)")
    body("The weighted residual row sum is zero when (G - 1)s(i) + S - s(g) = m(i). "
         "Averaging in g and then summing over groups gives the two expressions on the first "
         "line. Subtracting the group mean yields the row correction. This solves the normal "
         "equations for G at least three.")
    h("Joint moments")
    formula("C(a,b) = ⟨F(a), F(b)⟩          b(a) = ⟨F(a), yyᵀ⟩          E[b | X] = Cθ")
    body("The last identity assumes that the off-group response product has conditional mean "
         "equal to additive endpoint effects plus a linear combination of matching indicators. "
         "In a linear probability model with independent bounded cell effects shared across groups, "
         "the coefficients in this combination are the cell-effect variances.")
    body("Two partitions can carry identical projected information. Only the projected signal is "
         "identified in general. Correlated fields induce off-diagonal entries in C. Ignoring "
         "them can give a large apparent variance to a proxy for a predictive key.")
    h("Sharp noise bound for a fixed dictionary")
    body("Suppose groups are independent conditional on the inputs and every row has Bernoulli "
         "mean p. Within-group outcomes may be arbitrarily dependent. Write v = p(1 - p).")
    formula("Cov(b | X)  ⪯  2v² C  ⪯  C / 8")
    body("After centering the labels, products from distinct unordered group pairs have zero "
         "covariance. Within each block, Cauchy-Schwarz bounds the second moment by the weighted "
         "sum of squares times v². Counting both orientations gives the factor two. "
         "Equality in the first bound holds for independent singleton groups.")
    p.note("Cell and intersection totals give the needed sums, with within-group terms removed. "
           "The implementation stores the dictionary and its Gram matrix. It never forms an n by n array. "
           "Full proofs and identification conditions are in theory.md.")
    end()


def estimator():
    begin(4, "Estimator", "From shared variation to a prediction")
    h("1   Build a dictionary on the training data")
    body("We retain exact categorical levels. For each numerical field we use up to 4, 16 or 64 "
         "quantile cells. Pairs use up to eight bins for each numerical field. We also try triples "
         "of large categorical fields. A recurrence key groups cells by the integer part of "
         "log base two of one plus the number of other groups sharing the cell.")
    body("We remove duplicate training partitions. If more than twelve distinct nonconstant "
         "fields remain, we keep the twelve with the strongest positive single-field scores "
         "for the interaction search. Triples use the first nine "
         "eligible fields with at least sixteen levels. Unknown combinations receive a zero direct "
         "effect and the learned response of the zero-support bucket when available.")
    h("2   Fit all component sizes together")
    body("Divide each retained projected kernel by its norm q. With D the diagonal of norms, "
         "R the resulting Gram matrix and v the variance at mean training prevalence across "
         "groups, solve the nonnegative quadratic problem below.")
    formula("min   ½ tᵀ(R + 0.02 I)t − tᵀD⁻¹b + 2.5 √2 v Σ tₐ             t ≥ 0")
    formula("Working logit variance of cell effects in partition a = min(9, tₐ / (qₐ v²))")
    body("The variance conversion is a first-order modeling choice. Drop any zero-variance table. "
         "Fit all active cells jointly by logistic regression, with a ridge penalty inversely "
         "proportional to that variance and one unit of observation weight per group.")
    p.note("The noise bound on page 3 assumes fixed keys and a common true probability. The "
           "screen uses training labels and the penalty uses observed prevalence, so it has no "
           "guaranteed false-selection rate. Norms at most 0.001 are excluded.")
    h("3   Combine tables and trees on new groups")
    body("The fitted tables yield three logit contributions for single fields, combinations and "
         "recurrence. On a held-out validation half we fit nonnegative coefficients for these "
         "three blocks and for early exits in shared-threshold trees. The single-field weight "
         "can replace weight on the full tree without an extra penalty on their sum.")
    body("The trees never train on fitted table outputs. At prediction, the model sums calibrated "
         "table and tree logits, then applies the sigmoid. Each table needs at most eight hybrid "
         "lookups for its exact raw-field Shapley values. Tree contributions add in the same game.")
    end()


def simulation():
    begin(5, "Controlled experiment", "Can we separate an effect from its proxy?")
    body("A simulation holds the input dictionary fixed. Each of 1,536 groups appears one, two, "
         "four or eight times with the same label. The dictionary contains a field A, a copy with "
         "renamed levels, a near copy B, a context D, the pair (A, D) and an unrelated field.")
    body("In each of 384 paired replicates, the success probability is 0.5 under the null. "
         "Under signal it is 0.5 plus two independent random effects, one of magnitude 0.18 "
         "shared by a level of A and another of magnitude 0.14 shared by a pair. Signs are "
         "independent and equally likely. The true variances are 0.0324 and 0.0196.")
    h("How much variance is assigned to the near copy?")
    signal = {r["method"]: r for r in data("simulation", scenario="signal")}
    null = {r["method"]: r for r in data("simulation", scenario="null")}
    for label, key, color in (("Diagonal", "diagonal", BROWN), ("Joint", "full", TEAL)):
        y = p.y-12
        val = float(signal[key]["B"])
        text(L, y-3, label, 9.2, "VB")
        c.setFillColor(color)
        c.rect(L+100, y-5, 305*val/.025, 10, stroke=0, fill=1)
        text(R-6, y-3, f"{val:.5f}", 9.2, "VB", color, "right")
        p.y -= 24
    p.note("B equals A for 86% of training groups. Its true variance component is zero. "
           "The bars show the mean estimate across signal replicates.")
    h("Consequences of treating repeated labels as independent")
    labels = dict(full="Joint", unique="Joint without duplicate", diagonal="Diagonal",
                  rows="Independent copies", grand="Subtract grand mean", grand_center="Known center")
    table(["Method", "Null active", "Variance error", "Brier excess"],
          [[label, pct(null[key], "active_rate"), number(signal[key], "l1"),
            number(signal[key], "regret")] for key, label in labels.items()],
          [162, 107, 118, 104], ["Joint"], height=20.5)
    p.note("Null active records any positive estimate. The two signal columns show summed absolute "
           "component error after pooling copies and mean squared probability error on 4,096 new cases. "
           "Every method uses the same linear ridge prediction rule with its estimated variances.")
    body("Treating copies as independent selected a key in every null replicate. The joint method "
         "selected one or more in 29 of 384. Under signal, the diagonal approximation increased "
         "Brier excess by 0.000396 with a paired Monte Carlo standard error of 0.000076.")
    body("A simpler global adjustment using the true center of 0.5 slightly outperformed the joint "
         "method. The projection protects against arbitrary constant shifts. This simulation "
         "isolates the variance calculation and does not evaluate the tree ensemble.")
    end()


def protocol():
    begin(6, "Benchmark design", "One validation design for all methods")
    body("We kept the 18 TabArena and five CARTE binary tasks from studies 259 and 260. Each task "
         "has three outer folds. In total 331,189 test rows contribute to the comparison. "
         "These panels informed the method, particularly the previous gaps on Amazon and US accidents.")
    h("Disjoint roles inside validation")
    body("Identical encoded inputs and shared entity identifiers connect rows. We split whole "
         "connected components without consulting labels. The two directions use the same training "
         "data and six tree settings. They swap the roles of the validation halves.")
    table(["Direction", "Training", "Half A", "Half B", "Test"],
          [["First", "Fit trees", "Stop", "Calibrate", "Predict"],
           ["Second", "Fit trees", "Calibrate", "Stop", "Predict"]],
          [98, 99, 99, 99, 96], ["First"], height=23)
    p.note("Cell effects are learned once from training. Each direction selects one prefix per "
           "configuration by log loss. Stop after 50 rounds without improvement, up to 1,536 rounds. "
           "The test score uses the mean logit of the directions.")
    h("What changed since CrestBoost?")
    body("At a tree level the learner selects one threshold shared across eligible nodes. Each "
         "node learns a separate regularized jump. Calibration mixes subtrees that stop before "
         "exceeding a rank or field-count budget. The mixture compiles into the existing paths.")
    body("We reduced the minimum leaf size from eight to three. For large categories, the integer "
         "rank and row count give way to the number of other training groups with that key. "
         "Out-of-fold log odds now exclude entire groups. One control applies these changes with "
         "no new tables. The trees share their splits across all four variants.")
    h("What counted as success?")
    body("Study 260 supplied archived CatBoost, LightGBM and XGBoost fits, with native categories "
         "and calibrated logits on these same validation splits. We verified settings, checksums "
         "and replay records. Each library fits a shift and nonnegative slope. CPU time differs.")
    body("Each task receives equal weight after equal averaging over its three folds. Against each "
         "library the method must have lower mean loss, at least 12 task wins and a two-sided "
         "sign test passing Holm adjustment at 0.05. It must also use no greater share of fields "
         "for 90% attribution mass and have at least equal signed-list stability.")
    end()


def tasks():
    begin(7, "23 tasks    /    331,189 test rows", "Where did the method gain or lose?")
    body("The first numeric column is the log loss of StrandBoost. Differences subtract the "
         "indicated comparator from StrandBoost. Negative values favor StrandBoost. Trees denotes "
         "the same calibrated paths without an additional table contribution.")
    rows = data("mechanism")
    simpler = dict(roger_ebert="Film reviews", us_accidents_severity="US accidents",
                   bankmarketing="Bank marketing", bankchurn="Bank churn", jobchange="Job change")

    def label(t):
        return simpler.get(t, t.capitalize())

    table(["Source", "Log loss", "vs Cat", "vs Light", "vs XGB", "vs Trees"],
          [[label(r["task"]), number(r, "strand", 5),
            *(f"{float(r['vs_'+m]):+.5f}" for m in (*LIBS, "tree"))] for r in rows],
          [116, 77, 75, 75, 75, 75], [label(r["task"]) for r in rows if r["panel"] == "carte"],
          height=17.8, fs=8.35)
    p.note("Highlighted rows belong to CARTE. The other 18 tasks come from TabArena. Each entry "
           "averages three folds. Values are in nats, rounded after aggregation.")
    h("Why the average and the win count disagree")
    body("StrandBoost led on 12 of 18 TabArena tasks and 2 of 5 CARTE tasks. Its median difference "
         "was -0.000144 across all tasks. The mean was +0.000397. A single loss on Churn of "
         "0.010042 was large enough to reverse the average advantage on the other 22 tasks.")
    end()


def controls():
    begin(8, "Ablations", "What did the match estimator contribute?")
    s, r = summary(), paired()
    parts = data("components")
    values = []
    for k in POLICIES:
        f = [v for v in parts if v["method"] == k]
        values.append([NAMES[k], number(s[k]),
                       f"{mean(int(v['active']) for v in f):.1f}" if f else "-",
                       f"{mean(int(v['cells']) for v in f):,.0f}" if f else "-",
                       " / ".join(r[k][field] for field in ("wins", "ties", "losses")) if k in r else "-"])
    table(["Method", "Log loss", "Tables", "Cells", "W / T / L"], values,
          [118, 88, 85, 90, 110], ("StrandBoost",), height=22)
    p.note("Each row shares the tree splits. Counts are means before the final calibration weights "
           "are applied. Wins, ties and losses refer to StrandBoost relative to the named control.")
    body("<b>Trees only</b> removes the three lookup blocks. <b>One field</b> excludes combinations "
         "of fields. <b>Diagonal</b> ignores cross-products between different partitions when "
         "estimating their variance components. The final logistic fit still uses all active cells "
         "jointly. All comparisons with these controls are descriptive.")
    h("Six tasks with high-cardinality fields")
    body("In each fold of these tasks a categorical field had more than 64 training levels. "
         "The chart shows the change in loss relative to Trees only. All six labels use the "
         "same horizontal scale. A bar to the left means the lookups helped.")
    obs = {v["task"]: v for v in data("mechanism")}
    order = [("amazon", "Amazon"), ("zomato", "Zomato"), ("us_accidents_severity", "US accidents"),
             ("michelin", "Michelin"), ("jobchange", "Job change"), ("roger_ebert", "Film reviews")]
    zero = R-104
    line(zero, p.y, zero, p.y-6*20, MUTED, .8)
    for t, name in order:
        d = float(obs[t]["vs_tree"])
        y = p.y-10
        text(L, y-3, name, 8.6, "VB")
        width = 24200*d
        col = TEAL if d < 0 else BROWN
        c.setFillColor(col)
        c.rect(min(zero, zero+width), y-4, abs(width), 8, fill=1, stroke=0)
        text(R-4, y-3, f"{d:+.6f}", 8.6, "VB", col, "right")
        p.y -= 20
    p.y -= 9
    p.note("The average table effect was -0.002876 on the six tasks and -0.000272 on the remaining "
           "seventeen. The average across all 23 stays negative after removing any two tasks.")
    h("What explains the gap to the previous model?")
    body("CrestBoost trailed CatBoost by 0.002440. Its loss-only control cut this to 0.001712. "
         "The new tree learner alone narrowed it to 0.001349 and adding the tables left 0.000397. "
         "This accounting is order dependent. The gain from tables on US accidents was 0.002733, "
         "while changes to tree training and encoding accounted for a further 0.009378 relative "
         "to the earlier loss-only control.")
    end()


def explanations():
    begin(9, "Interpretability", "How compact and stable are explanations?")
    s, small = summary(), summary("small")
    table(["Method", "Mass 90", "Stable", "Free", "Residual", "Mass 90*", "Stable*"],
          [[NAMES[m], *(pct(s[m], k) for k in ("mass90", "fixed10", "free10", "relative")),
            pct(small[m], "mass90"), pct(small[m], "fixed10")] for m in CORE],
          [94, 68, 61, 58, 71, 76, 63], ("StrandBoost",), height=22, fs=8.25)
    p.note("The first four measures cover all 23 tasks. Asterisks restrict the comparison to eight tables "
           "with up to ten fields and complete enumeration. Smaller mass fractions and residuals are better. "
           "Higher stability is better.")
    body("For each query the list contains the three largest absolute contributions, or one fewer "
         "than the number of fields when that is smaller. <b>Mass 90</b> measures the share of fields "
         "needed for 90% of absolute attribution mass. <b>Stable</b> counts queries that retain the "
         "list and signs under all transfers of up to 10% reference mass, holding the baseline logit fixed.")
    body("<b>Free</b> removes the baseline restriction. <b>Residual</b> measures how much of the original "
         "absolute logit gap remains after restoring only the listed fields on reference rows and predicting again.")
    h("A common field game for all methods")
    body("There are 32 queries and eight training references per fold, for 2,208 queries per method. "
         "On wider tasks we use four shared field permutations and their reversals per query and "
         "reference. Approximation preserves the sum, but can change the ranking.")
    body("StrandBoost used fewer fields than CatBoost, with slightly lower signed-list stability. "
         "It had higher stability than LightGBM and XGBoost but required a larger share of fields. "
         "No comparison passed both explanation conditions.")
    h("Exact internal check")
    body("With exact contributions on every task StrandBoost needed 45.92% of fields. Under the "
         "baseline restriction, 1,240 lists were stable, versus 1,244 for Trees only. The common "
         "approximation gave the opposite ordering. Its mean absolute discrepancy for StrandBoost "
         "stability was 2.50 percentage points over 45 wide folds. Library errors are unknown.")
    body("On the small tasks exact StrandBoost attributions agreed with enumeration to within "
         "5e-15. These tests concern a raw-logit explanation game. We did not test how well people "
         "understood the explanations or whether the hybrid rows were realistic.")
    end()


def scope():
    begin(10, "Scope and resources", "What is established and what remains open?")
    s = summary()
    cpu = {m: mean(float(v["cpu"]) for v in data("resources", method=m)) for m in CORE}
    table(["Method", "Log loss", "CPU seconds", "Retained", "Deployed"],
          [[NAMES[m], number(s[m]), f"{cpu[m]:.2f}",
            *(f"{mean(int(r[k]) for r in data('resources', method=m)):,.1f}"
              for k in ("retained_both", "deployed"))] for m in CORE],
          [119, 90, 102, 90, 90], ("StrandBoost",), height=21.5)
    p.note("Mean CPU seconds and trees per fold. Timing excludes replay and attribution audits. StrandBoost "
           "covers the entire four-variant fit and merges common prefixes. Library results come from "
           "study 260. Additional lookup storage is shown on page 8. Prediction latency was not measured.")
    h("Numerical and replication checks")
    body("For StrandBoost the largest optimization gaps were below 3e-8 for moments, 9e-6 for logistic "
         "tables and 5e-9 for calibration. The diagonal control hit 500 iterations in 12 of 69 logistic "
         "fits. Its largest logistic gap was 0.00229 on a summed objective. None of the primary fits "
         "hit this cap. The gaps address fixed inputs at each stage.")
    body("Refitting 828 paths independently reproduced the validation decisions and all 276 new "
         "evaluations, including explanation checks, byte for byte. Run <b>python -BS "
         "research/strand261/verify.py</b> from the archive to audit the saved records offline.")
    h("Evidence and priority")
    body("The comparison assumes independent task signs and ignores ties within 1e-12. Neither the "
         "tests nor the sensitivity ranges account for prior use of these sources. The panels also "
         "inherit stratification and feature-based duplicate exclusions. A new source panel is "
         "needed before claiming transfer or broad superiority.")
    body("Singleton groups recover ordinary U-centering. Related methods already estimate variance "
         "components or select centered kernels. This study combines an intergroup projection, "
         "a characterization of zero-information partitions, and group-weighted table fitting "
         "with calibrated boosting. The links below give context and the full replication package.")
    for label, url in [
        ("Székely and Rizzo. Partial distance correlation and U-centering.",
         "https://real.mtak.hu/44934/1/pdcov.pdf"),
        ("Yamada et al. Feature selection with HSIC Lasso.",
         "https://www.cs.ubc.ca/~lsigal/Publications/nc2014yamada.pdf"),
        ("Yue et al. Restricted Haseman-Elston regression.", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8604792/"),
        ("Sigrist. Gaussian process boosting.", "https://arxiv.org/abs/2004.02653"),
        ("Study 261. Theory, prior work, code, experiments and replication guide.", URL)]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.05, 12.2, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("StrandBoost. Learning from matches across groups")
    c.setSubject("Projected match moments, empirical shrinkage and raw-field explanations")
    for page in (overview, example, theory, estimator, simulation, protocol, tasks, controls, explanations, scope):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
