"""WeaveBoost technical report. Run from the repository root with --build, then without it."""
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

OUT = ROOT / "output/pdf/WeaveBoost.pdf"
pdfmetrics.registerFont(TTFont("Math", str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf")))
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("weave", *LIBS)
NAMES = dict(weave="WeaveBoost", catboost="CatBoost", lightgbm="LightGBM", xgboost="XGBoost",
             strand="StrandBoost", bare="No tables", defer="Deferral", shrink="Shrinkage", tree="Old trees")
URL = "https://github.com/AdamCage/BoostPaths/tree/v0.92.0/research/weave262"


def data(name, **filters):
    return p.rows(262, name, **filters)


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
    text(L, 27, "WeaveBoost    /    Contrasts between branches    /    Study 262", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   10", 8, "VB", TEAL, "right")
    c.showPage()


def example():
    begin(2, "Branch deferral", "A branch can skip a test and split later")
    body("At each round the learner selects one threshold for the open nodes. A parent needs at "
         "least three observations in each child to accept it. If this condition fails, the "
         "parent can wait for the next round with the same observations and fitted value.")
    h("Two paths through the same three rounds")
    y = p.y-18
    xs = [L+56, L+191, L+326, L+441]
    for j, name in enumerate(("Start", "Round 1", "Round 2", "Round 3")):
        text(xs[j], y, name, 9.5, "VB", MUTED, "mid")

    def box(j, dy, title, soft=False):
        col = BROWN if soft else TEAL
        c.setFillColor(FAINT)
        c.setStrokeColor(col)
        c.setLineWidth(.9)
        c.roundRect(xs[j]-42, y+dy-13, 84, 26, 4, stroke=1, fill=1)
        text(xs[j], y+dy-3, title, 8.6, "VB", col, "mid", 80)

    for i, a, b in ((0, -81, -42), (0, -81, -120), (1, -42, -42),
                    (1, -120, -120), (2, -120, -120)):
        line(xs[i]+42, y+a, xs[i+1]-42, y+b, MUTED, 1.2)
    box(0, -81, "12 rows")
    box(1, -42, "A = 0")
    box(1, -120, "A = 1")
    box(2, -42, "B splits")
    box(2, -120, "B skipped", True)
    box(3, -120, "C splits")
    for j, dy, label in ((1, -42, "6 rows"), (1, -120, "6 rows"),
                         (2, -42, "3 + 3 rows"), (2, -120, "6 + 0 rows"), (3, -120, "3 + 3 rows")):
        text(xs[j], y+dy-26, label, 8.7, "V", MUTED, "mid")
    p.y = y-164
    p.note("Illustration with binary tests A, B and C. The upper branch ends with two leaves. "
           "The lower branch waits through B and keeps all six rows together until C.")
    body("Only accepted tests enter the prediction path. A record reaching the lower node needs "
         "A and C. Changing B alone cannot affect its prediction. A reference replacement can still "
         "route it to the upper branch and give B a nonzero Shapley value. The earlier learner "
         "would have made the lower node terminal in round two.")
    h("Implementation and expressiveness")
    body("A deferred parent keeps its heap address. Its two new children are created only after "
         "an accepted split. This lets paths use different subsequences of the same schedule. "
         "If a whole round fails, the next field mask can still supply a useful test.")
    body("Duplicating the continuation on both outcomes of each skipped test gives an equivalent "
         "full decision table on the same schedule. The potential advantage comes from how "
         "training examples are pooled while growing the tree.")
    end()


def profile_page():
    begin(3, "One threshold", "Sharing the estimated jump across parents")
    body("Consider a candidate binary test T in several eligible parents. Write G for the sum "
         "of negative gradients and H for curvature in each parent. A subscript R restricts "
         "sums to the right child. The correction b(T - q) has zero curvature-weighted mean.")
    formula("q = Hᴿ / H       z = Gᴿ − qG       v = Hq(1 − q)       d = v + λ")
    body("Without coupling, the best ridge-adjusted jump is z/d. A shared threshold can thus "
         "have sharply different effects. We split these estimates into a common jump and "
         "deviations measured in the metric of the quadratic fit. All sums below run over parents.")
    formula("D = Σ d       μ = Σ z / D       R = Σ z²/d − Dμ²       ν = Σ v/d − Σ v / D")
    h("Exact reduction to a scalar profile")
    body("In coordinates x = b times the square root of d, write a for z divided by the square "
         "root of d. Let P remove the projection onto the vector of square roots of d. "
         "The outer penalty uses past energy E of the original field. Maximize")
    formula("2 aᵀx − ‖x‖² − 2κ√ν ‖Px‖ − 2τ (√(E + ‖x‖²) − √E).")
    body("For a fixed length r, align the common and contrast vectors with their parts of a. "
         "Cauchy-Schwarz then reduces the problem to a one-dimensional maximum.")
    formula("V = Dμ² + (√R − κ√ν)₊²        s = r / √V   for V > 0")
    formula("maximize    2r√V − r² − 2τ (√(E + r²) − √E)    over r ≥ 0")
    body("Use the maximizing score to compare candidates. With zero V take no step. "
         "With zero R use the common jump. Otherwise the deployed slope before the learning rate is")
    formula("b = s [ μ + (1 − κ√(ν/R))₊ (z/d − μ) ].")
    h("A two-parent example")
    body("Let both parents have v = 4 and d = 10. For z equal to 1 and 3, the raw jumps are "
         "0.10 and 0.30. The common value is 0.20, R is 0.20 and the noise trace is 0.40. "
         "At a multiplier of 0.45 the jumps move to 0.164 and 0.236 before the field penalty. "
         "At one noise radius the two jumps coincide.")
    end()


def theorem():
    begin(4, "A fixed candidate", "How much contrast can noise create?")
    body("Hold the design, eligible parents, test, current logits and penalties fixed. Assume "
         "independent Bernoulli labels with true variances no greater than the working curvatures. "
         "Let A denote the conditional mean of a. Equal expected ridge jumps mean PA = 0.")
    h("A bound independent of the number of parents")
    body("The projected noise vector has covariance K with operator norm at most one and trace "
         "at most the noise proxy defined on page 3. Equality of true and working variances "
         "makes the trace exact. For equal expected jumps, the fitted contrast satisfies")
    formula("E ‖Px‖² ≤ (2 + 1/λ) / [4(κ + √(κ² − 1))²]     when κ ≥ 1.")
    body("To see why, put Z equal to the squared length of the projected noise. Expand its variance "
         "into a covariance term and the fourth cumulants of the independent Bernoulli rows. "
         "Each row enters the contrast with squared coefficient norm at most the inverse ridge.")
    formula("Var(Z) ≤ 2 tr(K²) + tr(K)/λ ≤ (2 + 1/λ) ν")
    body("When the contrast survives, its squared length before the field penalty is at most "
         "the squared deviation of Z from its mean divided by the factor below. This follows "
         "by completing a square. The same inequality is automatic for a zero contrast.")
    formula("4ν (κ + √(κ² − 1))²     for ν > 0")
    body("Taking expectations gives the bound. The field step only reduces length. "
         "The proof appendix extends the result to the total error near a common signal.")
    h("What happens at the selected setting?")
    body("The actual ensemble uses 0.45 on two trajectories and zero on four. Under equal "
         "expected jumps, exact variances and increasing noise trace, a multiplier below one "
         "retains an asymptotic fraction of the raw noise energy. With bounded field penalty "
         "and ridge bounded away from zero that fraction at 0.45 is 0.3025.")
    body("The fixed-design argument does not cover adaptive threshold search, fitted logits "
         "or correlated repeated observations. The estimator has no resulting generalization "
         "guarantee. Full derivations and the effect on reference attributions are in theory.md.")
    end()


def simulation():
    begin(5, "Synthetic check", "Smoothing can remove real differences")
    body("Each parent has 32 independent Bernoulli labels per side, working probability 0.5 "
         "and ridge six. Side probabilities are equal at 0.5 under the null. The common case "
         "uses 0.375 on the left and 0.625 on the right. The alternating case reverses those "
         "probabilities in every second parent. The split is fixed throughout.")
    h("Total squared error for 128 parents")
    sim = data("simulation")
    labels = {"null": "Null", "common": "Common", "opposite": "Alternating"}
    values = [[name, *(number(r, "risk", 3) for r in sim if r["scenario"] == key and r["parents"] == "128")]
              for key, name in labels.items()]
    table(["Signal", "0", "0.45", "1.00", "1.50"], values, [120, 80, 80, 80, 80],
          ["Alternating"], height=23)
    p.note("Columns give the contrast multiplier. The target is the mean ridge-adjusted jump in "
           "normalized coordinates. Every setting includes the same outer field penalty. "
           "Each cell averages 16,384 samples shared across multipliers.")
    h("Effect of the 0.45 multiplier with alternating signs")
    rows = [r for r in sim if r["scenario"] == "opposite" and float(r["kappa"]) == .45]
    zero = L+336
    for v in rows:
        y = p.y-13
        value = float(v["delta_risk"])
        length = value*39
        col = TEAL if value < 0 else BROWN
        line(zero, y-11, zero, y+11, MUTED, .8)
        text(L, y-3, v["parents"]+" parents", 9., "VB")
        c.setFillColor(col)
        c.rect(min(zero, zero+length), y-5, abs(length), 10, stroke=0, fill=1)
        text(R-4, y-3, f"{value:+.3f}", 9., "VB", col, "right")
        p.y -= 22
    p.y -= 10
    p.note("Paired change in total squared error relative to zero contrast penalty. "
           "Bars to the left indicate improvement. The number of coordinates grows down the chart.")
    body("At two and eight parents, shrinkage increases error with opposed signals. At 128 parents "
         "the moderate penalty helps, while a full noise radius raises total error from 45.4 to 60.4. "
         "The strongest setting is particularly costly when true signs differ.")
    h("Energy and selection answer different questions")
    body("For the null at 128 parents and one noise radius, mean fitted contrast energy is 0.0477, "
         "below the bound of 0.5417. Yet 47.9% of repetitions retain a nonzero contrast. Small "
         "expected energy is compatible with frequent activation.")
    end()


def design():
    begin(6, "Real data", "Separating the two changes")
    body("The development panel has 18 TabArena tasks and five CARTE tasks, each with three folds. "
         "Earlier studies already examined these sources. We used the previous losses on Churn, "
         "Whisky and Naticus to motivate a change in tree growth. This limits external inference.")
    h("Training and validation pilot")
    body("An exploratory comparison trained three paths per condition and fold. One validation "
         "half selected stopping times and the other measured log loss. No calibration or lookup "
         "table prediction entered the pilot. Its seeds and 600-tree cap differ from the main study.")
    rows = data("pilot")
    options = []
    for i, label in enumerate(("Original", "Defer", "Defer + 0.45", "Defer + 1.00", "1.00 alone", "Defer + 1.00*")):
        options.append([label, *(f"{mean(float(r[key]) for r in rows[i::6]):.6f}"
                                for key in ("d8", "d6", "d3", "mean_logit"))])
    table(["Rule", "Depth 8", "Depth 6", "Depth 3", "Mixture"], options,
          [118, 88, 88, 88, 88], ("Defer", "Defer + 0.45"), height=18.5)
    p.note("Mixture averages logits. The starred sensitivity run doubled field strength and allowed "
           "single-row leaves. Depth here also changes learning rate and ridge.")
    body("We selected 0.45 for the two depth-eight trajectories. The other four retain independent "
         "jumps. We froze this choice before scoring any new predictions on the test roles.")
    h("Main comparison")
    body("Each method has six settings and up to 1,536 rounds per setting. We stop on one validation "
         "half and calibrate on the other, then exchange roles. Both halves respect entities and "
         "identical profiles. The new models reuse the group-aware encoding, match tables and "
         "nonnegative calibration scheme of StrandBoost. Tree paths compile into six trajectories.")
    body("The archived CatBoost, LightGBM and XGBoost fits from study 260 use the same validation "
         "halves with intercept and slope calibration. We checked their settings, hashes and replay "
         "records. Compute budgets differ. Averaging uses equal weight for folds within a task "
         "and then for tasks, regardless of sample size.")
    end()


def tasks():
    begin(7, "23 tasks    /    69 folds", "Log loss by source")
    body("Differences subtract each comparator from WeaveBoost. A negative value favors WeaveBoost. "
         "The last column measures the change from StrandBoost with the same table learner.")
    rows = data("mechanism")
    simpler = dict(roger_ebert="Film reviews", us_accidents_severity="US accidents",
                   bankmarketing="Bank marketing", bankchurn="Bank churn", jobchange="Job change")

    def label(t):
        return simpler.get(t, t.capitalize())

    table(["Source", "Log loss", "vs Cat", "vs Light", "vs XGB", "vs Strand"],
          [[label(r["task"]), number(r, "weave", 5),
            *(f"{float(r['vs_'+m]):+.5f}" for m in (*LIBS, "strand"))] for r in rows],
          [116, 77, 75, 75, 75, 75], [label(r["task"]) for r in rows if r["panel"] == "carte"],
          height=17.8, fs=8.35)
    p.note("Highlighted rows belong to CARTE. The other 18 tasks come from TabArena. Each entry "
           "averages three folds. Values are in nats, rounded after aggregation.")
    h("Sensitivity to the task panel")
    a, b = paired("arena")["catboost"], paired("carte")["catboost"]
    r = paired()["catboost"]
    body(f"Against CatBoost, WeaveBoost won {a['wins']} of 18 TabArena tasks and {b['wins']} of "
         f"five CARTE tasks. Removing any one task gives a mean difference between {number(r, 'low1')} "
         f"and {number(r, 'high1')}. Removing two gives a range from {number(r, 'low2')} "
         f"to {number(r, 'high2')}. These ranges describe panel sensitivity.")
    end()


def controls():
    begin(8, "Component analysis", "What did each change contribute?")
    s = summary()
    table(["Method", "Wait", "Shrink", "Tables", "Log loss", "ROC AUC", "Brier"],
          [[NAMES[m], "Yes" if m in ("weave", "bare", "defer") else "No",
            "Yes" if m in ("weave", "bare", "shrink") else "No", "No" if m in ("tree", "bare") else "Yes",
            number(s[m]), number(s[m], "auc", 5), number(s[m], "brier", 5)]
           for m in ("strand", "defer", "shrink", "weave", "tree", "bare")],
          [98, 48, 57, 55, 76, 76, 70], ["WeaveBoost"], height=21.5, fs=8.4)
    p.note("The first four rows form a two-by-two comparison. Old trees and No tables exclude the "
           "table readout and refit the calibration weights. Each row uses six trajectories per direction.")
    h("Changes in mean loss")
    rec = data("mechanism")
    for title, field in (("Deferral alone vs StrandBoost", "defer_vs_strand"),
                         ("Shrinkage alone vs StrandBoost", "shrink_vs_strand"),
                         ("Both vs StrandBoost", "vs_strand"),
                         ("Both vs deferral alone", "vs_defer"),
                         ("Both vs shrinkage alone", "vs_shrink"),
                         ("Both vs old trees, without tables", "bare_vs_tree"),
                         ("Adding the tables to WeaveBoost", "vs_bare")):
        diff = [float(r[field]) for r in rec]
        y = p.y-12
        text(L+4, y-3, title, 9.3)
        text(R-116, y-3, f"{mean(diff):+.6f}", 9.3, "VB", TEAL if mean(diff) < 0 else BROWN, "right")
        text(R-4, y-3, f"{sum(x < -1.e-12 for x in diff)} wins / 23", 9.3, "V", MUTED, "right")
        p.y -= 21
        line(L, p.y, R, p.y)
    p.y -= 9
    interaction = mean(float(r["interaction"]) for r in rec)
    p.note(f"Lower loss is better. The mean interaction is {interaction:+.6f}, computed as the joint "
           "change minus the two separate changes. Comparisons among components are descriptive.")
    body("Whisky accounts for more than the full mean gain over StrandBoost. On the other 22 "
         "tasks, WeaveBoost trails StrandBoost by 0.000028 on average. Deferral alone has "
         "the lowest mean among the four configurations on that subset.")
    h("What actually happened in the trees?")
    body("After prefix merging, 463,011 of 3,894,243 splits followed a deferred round. In the deepest "
         "trees, 17,645 of 241,432 rounds with multiple accepted splits used exactly equal jumps. "
         "The contrast step retained 49.45% of raw squared contrast length on selected deep rounds.")
    body("At a zero multiplier, an exactly zero local gradient contrast also suppresses the split. "
         "With sharing enabled that parent can receive a nonzero common jump. The comparison "
         "therefore includes a small change in eligibility.")
    end()


def overview():
    begin(1, "Results in brief", "WeaveBoost\nWhen should branches share a jump?")
    p.p("A shared threshold can serve many parts of a tree. We let unsupported branches wait for "
        "a later test and shrink differences between the jumps fitted to supported branches. "
        "A single pass over node histograms supplies five sums per candidate.",
        11.6, 16., 9, "V", TEAL)
    h("A narrow lead on a development panel")
    s, a = summary(), paired()
    table(["Method", "Log loss", "ROC AUC", "Brier", "Wins", "Holm p"],
          [[NAMES[m], number(s[m]), number(s[m], "auc", 5), number(s[m], "brier", 5),
            a[m]["wins"]+" / 23" if m in a else "-", number(a[m], "holm3", 4) if m in a else "-"]
           for m in CORE], [102, 79, 74, 73, 82, 68], ("WeaveBoost",), height=22)
    p.note("Wins count tasks on which WeaveBoost achieved lower log loss. Holm adjustment covers "
           "three two-sided sign tests. Each binary task receives one vote.")
    body("WeaveBoost has the lowest mean log loss of the four methods. The evidence against "
         "CatBoost is weak. WeaveBoost wins 12 of 23 tasks and loses the mean advantage on "
         "removal of a single source, Whisky. CatBoost has slightly higher mean ROC AUC.")
    h("How much depends on Whisky?")
    rest = [float(r["vs_catboost"]) for r in data("mechanism") if r["task"] != "whisky"]
    for label, d in (("All 23 tasks", float(a["catboost"]["delta"])), ("Excluding Whisky", mean(rest))):
        zero = L+258
        y = p.y-16
        col = TEAL if d < 0 else BROWN
        line(zero, y-14, zero, y+14, MUTED)
        text(L, y-3, label, 9.3, "VB")
        width = 487000*d
        c.setFillColor(col)
        c.rect(min(zero, zero+width), y-5.5, abs(width), 11, fill=1, stroke=0)
        text(R-4, y-3, f"{d:+.6f}", 9.3, "VB", col, "right")
        p.y -= 28
    p.y -= 9
    p.note("Mean difference in log loss from CatBoost. Values to the left favor WeaveBoost. "
           "The second row is a sensitivity analysis chosen after seeing the results.")
    body("Against LightGBM and XGBoost the predictive criteria pass. The joint criterion also "
         "requires explanations to be at least as concentrated and stable as each library's. "
         "The stable-list rate trails CatBoost and the field share exceeds LightGBM and XGBoost.")
    body("This report documents an exact optimization result, a fixed-threshold noise bound and "
         "a reproducible comparison. All 23 sources informed earlier development. A fresh panel "
         "is essential for a claim of superiority.")
    end()


def explanations():
    begin(9, "Interpretability", "How compact and stable are explanations?")
    s, small = summary(), summary("small")
    table(["Method", "Mass 90", "Stable", "Free", "Residual", "Mass 90*", "Stable*"],
          [[NAMES[m], *(pct(s[m], k) for k in ("mass90", "fixed10", "free10", "relative")),
            pct(small[m], "mass90"), pct(small[m], "fixed10")] for m in CORE],
          [94, 68, 61, 58, 71, 76, 63], ("WeaveBoost",), height=22, fs=8.25)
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
    body("The field share of 46.13% compares favorably with CatBoost. The fixed-baseline "
         "stability rate is 0.54 percentage points lower. On the eight smaller tasks the "
         "difference amounts to one stable list in 768 queries.")
    h("How much can approximation change?")
    body("Using exact field contributions on all tasks gives 1,258 stable lists for WeaveBoost. "
         "The mean absolute difference between sampled and exact stability is 2.78 percentage points "
         "over the 45 wider folds. The corresponding library errors are unknown. The observed small "
         "gap to CatBoost warrants caution.")
    body("On the smaller tasks, exact contributions from the estimator agree with enumeration within "
         "6e-15. The tests concern a logit replacement game. Human understanding and the realism "
         "of hybrid records remain unmeasured.")
    end()


def scope():
    begin(10, "Evidence and scope", "What the comparison establishes")
    body("A predictive pass requires lower mean log loss, at least 12 task wins and a two-sided "
         "exact sign test passing Holm adjustment at 0.05 against each library. Ties within 1e-12 "
         "are excluded. The tests assume independent signs and do not account for model development "
         "on the same sources. All explanation conditions are directional comparisons of means.")
    h("Computation and replay")
    resources = data("resources")
    values = []
    for m in CORE:
        r = [v for v in resources if v["method"] == m]
        values.append([NAMES[m], *(f"{mean(float(v[k]) for v in r):,.1f}"
                        for k in ("cpu", "retained_both", "deployed"))])
    table(["Method", "CPU seconds", "Retained", "Deployed"], values, [120, 110, 110, 110],
          ["WeaveBoost"], height=20)
    p.note("Means per fold. Timing includes both directions and both WeaveBoost calibration controls. "
           "Library results use earlier runs. Deployed counts include merged prefixes where available. "
           "Tree counts exclude match-table lookups and ignore differences in tree size.")
    body("We froze all 69 validation records before evaluating new test predictions. Independent "
         "retraining of 2,484 trajectories per pass reproduced the saved decisions and 276 external "
         "evaluations, including explanation checks. Verify the archive offline with "
         "<b>python -BS research/weave262/verify.py</b>.")
    h("Relation to earlier work")
    body("Constant nodes in oblivious decision graphs, nested penalties and weighted dispersion "
         "identities have clear precedents. The contribution examined here is their use in scoring "
         "candidate thresholds with a noise-scaled penalty on heterogeneous Newton jumps, "
         "an evolving field penalty and deferred branches. The appendix details the connections "
         "and the limits of the fixed-design result.")
    h("Replication priorities")
    body("The next test should freeze the estimator on new data sources, compare tuning at equal "
         "compute budgets and check the stability gap with more field permutations. The current "
         "study supports no claim beyond binary classification on the measured tasks.")
    for label, url in [
        ("Kohavi and Li. Oblivious decision graphs.", "https://ijcai.org/proceedings/1995/0139.pdf"),
        ("Lian. Adaptive group penalties for varying coefficients.", "https://arxiv.org/abs/1008.2271"),
        ("DerSimonian and Kacker. Generalized heterogeneity statistics.",
         "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=51313"),
        ("Agarwal et al. Hierarchical shrinkage of trees.",
         "https://proceedings.mlr.press/v162/agarwal22b.html"),
        ("Study 262. Theory, prior work, code, experiments and replication guide.", URL)]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.05, 12.2, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("WeaveBoost. When should branches share a jump?")
    c.setSubject("Deferred growth and noise-scaled shrinkage of Newton contrasts")
    for page in (overview, example, profile_page, theorem, simulation, design, tasks, controls, explanations, scope):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
