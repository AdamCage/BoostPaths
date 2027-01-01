"""Build the English technical report from released tables. No training data required."""
import argparse
from pathlib import Path
import sys

import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.shift239 import paper as p
from research.shift239.paper import (c, begin, text, table, line, h, L, R, TEAL, MUTED,
                                     BROWN, INK)

OUT = ROOT / "output/pdf/SieveBoost.pdf"
pdfmetrics.registerFont(TTFont("Math", str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf")))
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("sieve", *LIBS)
EXTRA = ("main", "loose", "solo", "loom")
NAMES = dict(sieve="SieveBoost", catboost="CatBoost", lightgbm="LightGBM", xgboost="XGBoost",
             main="Main effects", loose="No penalty", solo="Solo", loom="LoomBoost")
URL = "https://github.com/AdamCage/BoostPaths/tree/v0.89.0/research/relay259"


def data(name, **filters):
    return p.rows(259, name, **filters)


def summary(panel="all", rule="mean"):
    return {r["method"]: r for r in data("summary", panel=panel, rule=rule)}


def paired(panel="all"):
    return {r["rival"]: r for r in data("paired", panel=panel, rule="mean")}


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
    text(L, 27, "SieveBoost    /    Grouped categorical corrections    /    Study 259", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   08", 8, "VB", TEAL, "right")
    c.showPage()


def overview():
    begin(1, "Results in brief", "SieveBoost\nWhen should a pair change a prediction?")
    p.p("A group-aware rule for adjusting the initial logit of a boosted tree ensemble. "
        "We test the rule on dependent synthetic observations and 23 previously studied tables.",
        11.6, 16., 10, "V", TEAL)
    h("A narrow lead in the average")
    s, a = summary(), paired()
    table(["Method", "Log loss", "ROC AUC", "Brier", "Sieve wins", "Holm p"],
          [[NAMES[m], number(s[m]), number(s[m], "auc", 5), number(s[m], "brier", 5),
            a[m]["wins"]+" / 23" if m in a else "-", number(a[m], "holm3", 4) if m in a else "-"]
           for m in CORE], [102, 79, 74, 73, 82, 68], ("SieveBoost",), height=21)
    p.note("Each task has one vote. Lower log loss and Brier score are better. The two-sided sign "
           "tests use Holm adjustment across the three comparisons with SieveBoost.")
    body("SieveBoost attained the lowest mean log loss of eight methods. Only the comparison with "
         "XGBoost passed the planned predictive criterion. CatBoost won 15 of 23 tasks and had the "
         "highest mean AUC. The full criterion, which also required compact and stable explanations, failed.")
    h("How much can two tasks change the result?")
    x0, x1 = L+103, R-11
    def pos(v):
        return x0+(x1-x0)*(v+.012)/.016
    for v in (-.012, -.008, -.004, 0., .004):
        x = pos(v)
        line(x, p.y-1, x, p.y-82, MUTED if v == 0 else p.LIGHT, 1 if v == 0 else .6)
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
    p.note("Dots show mean log loss of SieveBoost minus comparator. Lines span all means after dropping "
           "any two tasks. These are sensitivity ranges. Values left of zero favor SieveBoost.")
    body("One task drives the CatBoost comparison. Removing Whisky changes the mean difference from "
         "-0.000213 to +0.001927. SieveBoost used no pair correction there. The result on that task "
         "therefore gives no evidence that the new pair selection rule was responsible for the lead.")
    h("The contribution we can isolate")
    body("The procedure prices all candidate corrections together before growing trees. On a fixed "
         "scoring design, a single probability bound covers every nonnegative combination and every "
         "subsequent deletion. Against the identical procedure without the penalty, SieveBoost won "
         "13 tasks and lost four, with six ties. This comparison is descriptive.")
    end()


def method():
    begin(2, "Design", "An offset learned before the first tree")
    body("A category pair may repeat many times because one entity generates many rows. SieveBoost "
         "counts distinct groups when looking for recurrent pairs, then charges each proposed logit "
         "change for uncertainty at the group level. The trees can still learn other interactions.")
    h("1   Build a small dictionary from the features")
    body("Identify single-column categorical fields. A candidate pair must have two varying parents, "
         "at least one with three levels, more joint cells than levels in either parent, and a cell "
         "shared by distinct groups. Keep up to 18 pairs with the most such cells. Ties follow field "
         "index order. This step uses the full training design and no labels.")
    h("2   Propose two corrections per pair")
    body("Fit an additive logistic model on fields with at least three categories. Use a smoothed "
         "intercept and five damped Newton sweeps with ridge coefficient 2 for field effects. Write "
         "q for the fitted probabilities. For a cell C propose the following logit increment.")
    formula("d(C) = clip[−2, 2] ( Σᵢ∈C (yᵢ − qᵢ) / [1 + Σᵢ∈C qᵢ(1 − qᵢ)] )")
    body("The second correction uses the same formula after pooling cells by recurrence. A fitting "
         "row in a cell with s distinct groups belongs to bucket floor(log2 s). A new group uses "
         "floor(log2(1+s)). An unseen cell thus has zero direct update and can inherit an effect "
         "from the least supported bucket. Each proposal gets its own weight.")
    h("3   Exchange the roles of the two halves")
    body("Split whole groups at random. Each half proposes its baseline and corrections for the "
         "other half. Stack both sets of predictions and maximize the lower bound on page 3 over "
         "one common weight vector in the unit box. Refit the tables on both halves with these "
         "weights fixed. The resulting starting score is a sum of univariate and pair functions.")
    h("4   Separate the labels used to construct training offsets")
    body("For each of five folds, repeat steps 2 and 3 on the other four folds and predict the held-out rows. "
         "Build a separate offset on the full training sample for validation and testing. If no main "
         "effect is eligible, start with the training prevalence. Trees use shared thresholds, raw "
         "columns and univariate indicators or cross-fitted log odds and log counts. Pair tables "
         "enter only through the starting score.")
    h("What is being selected?")
    body("A direct update can recover a missing main effect, for example when a binary field was "
         "excluded from the pilot. Selecting a pair therefore supports a predictive correction. "
         "A claim about a structural interaction would require additional constraints.")
    end()


def proof():
    begin(3, "Conditional result", "A joint lower bound for all weights")
    body("Fix one scoring half, conditioning on its inputs and the opposite construction sample. "
         "Assume independent scoring groups, with any dependence inside a group. Let f be the "
         "baseline, D the m proposed columns, Y the binary labels and p their conditional means. "
         "Write H(b) for the observed reduction in total log loss from f to f + Db, and G(b) for "
         "the same function with Y replaced by p.")
    h("Theorem   /   Fixed scoring inputs")
    body("For the charges below and error budget a in (0,1), the following inequality holds with "
         "conditional probability at least 1 - a, simultaneously for all nonnegative vectors b.")
    formula("G(b) ≥ B(b) = H(b) − Σⱼ cⱼ bⱼ")
    body("For a column d, put Rg equal to the sum of absolute d within group g, and r equal to the "
         "Euclidean norm of these ranges. Define U as the sum of the following nonnegative totals.")
    formula("Uɡ = Σᵢ∈ɡ [max(dᵢ, 0) Yᵢ + max(−dᵢ, 0)(1 − Yᵢ)]")
    body("Logistic loss is affine in the label. Complementing a label adds a constant that cancels "
         "on centering. Hence H(b) - G(b) is the sum over columns of b times U - E[U]. "
         "Set K = log(2m/a). Hoeffding bounds each error by r times the square root of K/2 with "
         "failure probability at most exp(-K). Charge zero for r = 0.")
    h("A second bound from a betting product")
    body("Use nine rates and a center q for each group and rate. Compute q by replacing labels in "
         "the group total with baseline probabilities, then cap it at 0.9 divided by the rate.")
    formula("λ = 2ᵏ √(8K) / r,   k = −3, …, 5          tɡ = λ(Uɡ − qɡ)          Pλ = Σɡ [tɡ − log(1+tɡ)]")
    body("The product below uses Mineiro's factor. Each bracket is positive. Independence and "
         "1 + x bounded above by exp(x) imply an expectation at most one.")
    formula("exp[λ(U − E[U]) − Pλ] = exp[λ(Σɡ qɡ − E[U])] ∏ɡ (1 + tɡ)")
    body("Average the left side over rates and solve for the value of U - E[U] that gives exp(K). "
         "The root is a valid charge by Markov's inequality and monotonicity. Take the smallest "
         "of this root, U and the range charge. A union bound over two methods and m columns proves "
         "the result. Nonnegative weights preserve all coordinate inequalities, including after selection.")
    p.note("Apply separately at a = 0.05 in each half, then sum the gains and charges. The joint "
           "event has probability at least 0.90 for this calibration. No independence of the halves' "
           "events is needed. The full proof and numerical inversion are in theory.md.")
    end()


def simulation():
    begin(4, "Controlled test", "Repeated rows can dominate selection")
    body("To isolate selection, hold the inputs and proposals fixed. Each of 768 independent groups "
         "draws one label and repeats it 4, 8, 12 or 20 times in rotation. Every one of the 8,448 "
         "rows counts in the loss. Treating copies as independent understates uncertainty.")
    h("A setting with known optimal probabilities")
    body("The initial probability is 0.02 everywhere. Each of 24 overlapping proposals raises it to "
         "0.12 on a window of 160 groups. Under the null, 0.02 is correct. Under the alternative the "
         "first proposal is exactly correct. The same 640 sets of random draws generate both scenarios. "
         "All four procedures optimize the same logistic objective with different charges.")
    s = {(r["scenario"], r["method"]): r for r in data("simulation")}
    order = ["sieve", "hoeffding", "rows", "loose"]
    labels = ["Sieve", "Range only", "Assume independent rows", "No penalty"]
    h("Harm under the null and power under the alternative")
    table(["Rule", "Null harm", "Alt. active", "Alt. gain", "Overclaim"],
          [[name, s["null", m]["harm"], s["alternative", m]["active"],
            number(s["alternative", m], "gain_per_row"), s["alternative", m]["overclaim"]]
           for name, m in zip(labels, order, strict=True)], [186, 72, 76, 80, 77], ("Sieve",), height=22)
    p.note("Counts are out of 640. Gain is the average reduction in expected log loss per row, "
           "including zero decisions. Overclaim counts alternative runs in which the optimized objective "
           "exceeded the true gain. This single-block check uses a = 0.05.")
    body("The combined group charge activated in 90.6% of signal runs, compared with 3.1% for the "
         "range bound alone. Both avoided harmful additions in the null runs. The unpenalized rule "
         "achieved roughly twice the mean gain under the alternative and harmed 622 of 640 null runs. "
         "The oracle gain was 0.025062 nats per row.")
    h("What a zero count can tell us")
    body("Finite simulations cannot establish zero risk. The theoretical statement depends on "
         "independence between groups. Sharing an unobserved label across groups defeats the argument "
         "even if every recorded profile is unique. The tests include this failure case and enumerate "
         "all label outcomes for small one-block and two-half designs.")
    body("These trials omit table refitting and tree growth. They measure how the penalty responds "
         "to dependence and to a signal that the dictionary represents perfectly. Transfer to actual "
         "classification tasks is an empirical question.")
    end()


def tasks():
    begin(5, "23 tasks    /    331,189 test rows", "Where the differences come from")
    body("The first numeric column is SieveBoost log loss. The next three give its loss minus each "
         "library's loss. Negative differences favor SieveBoost. The last column counts full-training "
         "fits using a pair correction out of 18 opportunities per task.")
    pairs = data("mechanism")
    quality = {r["task"]: r for r in data("by_task", method="sieve", rule="mean")}
    simpler = dict(roger_ebert="Film reviews", us_accidents_severity="US accidents",
                   bankmarketing="Bank marketing", bankchurn="Bank churn", jobchange="Job change")
    def label(t):
        return simpler.get(t, t.capitalize())
    table(["Source", "Log loss", "vs Cat", "vs Light", "vs XGB", "Active"],
          [[label(r["task"]), number(quality[r["task"]], digits=5),
            *(f"{float(r[m]):+.5f}" for m in LIBS), r["deployed"]] for r in pairs],
          [125, 77, 75, 75, 75, 58], ("Whisky", "Amazon", "US accidents"), height=17.6, fs=8.4)
    p.note("Three outer folds per source and six configurations per fold. Michelin, Film reviews, "
           "US accidents, Whisky and Zomato form the CARTE panel. All other tasks come from TabArena. "
           "A correction can be inactive in the final fit and active inside a training fold.")
    h("Two panels, two different averages")
    body("On 18 TabArena tasks, mean loss was 0.294485 for SieveBoost and 0.293719 for CatBoost. "
         "On five CARTE tasks, the corresponding means were 0.541723 and 0.545462. SieveBoost won "
         "only once against CatBoost on CARTE. Removing both Amazon and Whisky, two tasks that had "
         "influenced the design, leaves a gap of +0.001730 against CatBoost over 21 tasks.")
    end()


def mechanism():
    begin(6, "Ablations", "Did the selection rule help?")
    body("The main-effects control removes pair corrections. The unpenalized control uses identical "
         "proposals and jointly fits the weights without a charge. Solo and LoomBoost use the previous "
         "training procedure without and with pair features offered to the trees.")
    s, a, reduced = summary(), paired(), paired("reduced")
    table(["Control", "Log loss", "Difference", "W / T / L", "Reduced gap"],
          [[NAMES[m], number(s[m]), number(a[m], "delta"),
            " / ".join(a[m][k] for k in ("wins", "ties", "losses")), number(reduced[m], "delta")]
           for m in EXTRA], [126, 84, 89, 84, 106], height=22)
    p.note("Differences subtract control loss from SieveBoost loss. Wins, ties and losses are counted "
           "for SieveBoost. The reduced comparison omits Amazon and Whisky. All controls are descriptive.")
    h("The comparison that isolates the penalty")
    body("Against the unpenalized model, SieveBoost won 13 tasks, tied six and lost four. Removing "
         "any one task preserves its average advantage. The penalty also gave up useful signal on "
         "Amazon and US accidents. Removing two tasks can reverse the full-panel mean difference.")
    body("The 17 eligible tasks supplied 306 full-training calibrations and 6,012 candidate weights. "
         "SieveBoost selected 390 direct and 100 recurrence corrections across 168 fits. Without the "
         "charge all 306 fits used at least one proposal. In 240 of 414 paths SieveBoost never used a "
         "pair, including in its nested folds. Each of these matched the main-effects control on tree "
         "structure and test scores, including the prediction digest.")
    h("A bound on deleting selected corrections")
    body("On the simultaneous event of page 3, G minus B is linear with nonnegative coefficients. "
         "At a fitted vector b, write h for the gradient of B. Concavity on the unit box bounds "
         "the possible optimization error by the largest linearized improvement.")
    formula("Δ = Σⱼ [max(hⱼ, 0)(1 − bⱼ) + max(−hⱼ, 0)bⱼ]")
    formula("0 ≤ b′ ≤ b     ⇒     G(b) − G(b′) ≥ B(b) − B(b′) ≥ −Δ")
    body("This covers deleting any subset with other weights fixed. The numerical allowance matters. "
         "Two selected coordinates in full-training fits on Churn had negative deletion margins. "
         "The worst was -0.00850 in total nats. The largest full-training gap was 0.44104, or "
         "0.000166 per row rounded up. Every logged margin respected its own gap.")
    p.note("The deletion statement concerns the stacked half-sample predictions. It does not cover "
           "reoptimization of other weights, refitted tables, the later trees or performance on new rows.")
    end()


def interpretation():
    begin(7, "Interpretability", "Exact contributions and short explanations")
    body("For a query and a reference, a coalition takes the query values of its fields and reference "
         "values elsewhere. Explain the raw logit. Each pair table needs only four evaluations. "
         "Write v10 for the value with only its first field switched to the query. The first field receives")
    formula("φ₁ = [(v₁₀ − v₀₀) + (v₁₁ − v₀₁)] / 2.")
    body("Sum these contributions across overlapping pairs, add univariate effects and the tree "
         "attributions, then average the six models. Exact evaluation of this reference game says "
         "nothing by itself about the ease of reading the result.")
    h("The same explanation test for all four methods")
    s, e = summary(), summary("exact")
    table(["Method", "Mass 90", "Stable", "Residual", "Mass 90*", "Stable*"],
          [[NAMES[m], *(pct(s[m], k) for k in ("mass90", "fixed10", "relative")),
            pct(e[m], "mass90"), pct(e[m], "fixed10")] for m in CORE],
          [105, 78, 70, 77, 81, 72], ("SieveBoost",), height=22)
    p.note("All 23 tasks in the first three columns. Asterisks restrict the comparison to eight tasks "
           "with at most ten fields and complete enumeration. Smaller mass fractions and residuals are "
           "better. Higher stability is better.")
    body("<b>Mass 90</b> measures the share of fields needed for 90% of absolute attribution mass. "
         "<b>Stable</b> requires the same top field set and signs under all transfers of up to 10% "
         "reference mass from four initial rows to four reserves, keeping the baseline logit fixed. "
         "Use the top three fields, or one fewer than the full set if smaller. <b>Residual</b> is the "
         "mean absolute logit error after restoring those fields on references, divided by the mean "
         "absolute gap to baseline within a fold.")
    h("A measurable trade-off")
    body("SieveBoost used fewer fields than CatBoost on average, with lower stability. It was more "
         "stable than LightGBM and XGBoost but needed more fields. On the eight fully enumerated tasks "
         "CatBoost led SieveBoost on both planned criteria.")
    body("We used the first 32 queries per fold. On wider tables we shared four random orders and their "
         "reversals for each query and reference. Computing SieveBoost contributions exactly on all tasks "
         "changed its mass fraction to 46.65% and stability to 55.03%. The largest individual discrepancy "
         "on wide tables was 1.692 logits. On small tables the maximum was below 4e-15.")
    p.note("Across 45 wide-table folds the mean absolute change in SieveBoost stability from using "
           "sampled instead of exact contributions was 2.99 percentage points. The errors of the "
           "library estimates are unknown. No user study was conducted.")
    end()


def context():
    begin(8, "Methods and limitations", "What this comparison supports")
    h("Development evidence")
    body("The three held-out folds of every source had already informed earlier studies. The losses "
         "on Amazon and Whisky influenced this design. We kept test assignments, used one numeric "
         "column per field and estimated imputations and category ranks on training rows. Duplicate "
         "profile exclusions use test features. CARTE additionally groups known entity links.")
    body("There is no general assurance that different profiles represent independent observations. "
         "Outer stratification uses labels and can also induce dependence. The conditional probability "
         "statement covers one calibration when its assumptions hold. No common coverage level is "
         "claimed across training folds, random seeds or the full benchmark.")
    h("Selection and evaluation")
    body("CatBoost, LightGBM and XGBoost used native categorical handling where applicable. Each method "
         "had six configurations, up to 1,536 rounds and 50 rounds of patience. We fixed the first "
         "validation minimum for each configuration before test scoring and averaged the retained "
         "logits. Libraries used one fixed seed across six settings. Research models varied the seed "
         "by setting. Mean selection CPU seconds per fold were 7.15 for SieveBoost, "
         "60.00 for CatBoost, 1.33 for LightGBM and 2.97 for XGBoost.")
    body("The protocol required lower mean loss, at least 12 wins and adjusted p at most 0.05 against "
         "each library, plus no loss on either explanation criterion. Sign tests assume independent "
         "task signs. They omit ties within 1e-12 and cannot account for earlier design choices. "
         "The protocol was locked locally. A repeat fit reproduced all 552 evaluation records.")
    h("Related work and reproducibility")
    body("The contribution is the combination of residual proposals, group-level simultaneous charges "
         "and a deletion bound. Residual searches, categorical smoothing, betting products and reference "
         "attributions all have prior work. An independent panel with reliable entity identifiers and "
         "equal compute budgets is needed to test broader claims.")
    for label, url in [
        ("Hoeffding (1963). Probability inequalities for sums of bounded random variables.",
         "https://doi.org/10.1080/01621459.1963.10500830"),
        ("Lou et al. (2013). Pairwise interactions and additive models.",
         "https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf"),
        ("Prokhorenkova et al. (2018). CatBoost and ordered target statistics.",
         "https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf"),
        ("Mineiro (2022). Betting product, Definition 1, equation 1.", "https://arxiv.org/pdf/2210.11133#page=2"),
        ("Laberge and Pequignot (2022). Reference-based TreeSHAP.", "https://arxiv.org/abs/2209.15123"),
        ("BoostPaths 259. Proof, comparison to prior work, code and reproduction instructions.", URL)]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.05, 12.2, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("SieveBoost. When should a pair change a prediction?")
    c.setSubject("Categorical logit corrections, group-level bounds and interpretable tree ensembles")
    for page in (overview, method, proof, simulation, tasks, mechanism, interpretation, context):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
