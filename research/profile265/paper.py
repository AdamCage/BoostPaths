"""ProfileBoost for joint selection. Run from the repository root with --build, then without it."""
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

OUT = ROOT / "output/pdf/ProfileBoost.pdf"
pdfmetrics.registerFont(TTFont("Math", str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf")))
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("profile", *LIBS)
NAMES = dict(profile="ProfileBoost", weave="WeaveBoost", catboost="CatBoost", lightgbm="LightGBM",
             xgboost="XGBoost", residual="Residual", after="After",
             bare="Tree only", late="Late", defer="Deferred", strand="StrandBoost")
URL = "https://github.com/AdamCage/BoostPaths/tree/v0.95.0/research/profile265"


def data(name, **filters):
    return p.rows(265, name, **filters)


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
    text(L, 27, "ProfileBoost    /    Joint split selection    /    Study 265", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   09", 8, "VB", TEAL, "right")
    c.showPage()



def overview():
    begin(1, "Study 265   /   Binary classification", "ProfileBoost\nRefitting a table effect at every split")
    body("A split can be useful because it offsets an error in a second predictor. "
         "ProfileBoost asks how much a threshold improves a tree if a single coefficient "
         "on a learned table score can move at the same time. Three sums suffice to "
         "compare a threshold across all eligible branches.")
    h("Results on 23 development tasks")
    s, r = summary(), paired()
    table(["Method", "Log loss", "Brier", "AUC", "Wins", "Holm p"],
          [[NAMES[m], number(s[m]), number(s[m], "brier"), number(s[m], "auc", 5),
            r[m]["wins"]+" / 23" if m in r else "-", number(r[m], "holm3", 4) if m in LIBS else "-"]
           for m in ("profile", "weave", *LIBS)], [116, 87, 79, 74, 69, 66],
          ["ProfileBoost"], height=23, fs=9.0)
    p.note("Each task has one vote after averaging three outer folds. Wins count lower "
           "log loss for ProfileBoost. The three two-sided sign tests against calibrated "
           "libraries use Holm adjustment. WeaveBoost is the earlier research model.")
    h("Where the new calculation helped")
    body("Allowing the table coefficient to move changed the chosen cut on 9.75% of "
         "levels compared with a residual-only calculation at the same state. With full "
         "retraining, it beat that control on 17 tasks. On a synthetic problem with "
         "a known table direction, the correction recovered a predictive feature that "
         "the residual-only calculation usually missed.")
    h("Where it fell short")
    body("Updating the coefficient just once after a tree won 16 of 23 comparisons "
         "against ProfileBoost. WeaveBoost won 20. CatBoost retained lower average log "
         "loss and more stable signed explanations. The proposed method failed both "
         "the mechanism criterion and the joint benchmark criterion.")
    body("The theoretical result bounds the cost of freezing earlier branches relative "
         "to a simultaneous refit on the same tree. Its scope is a training quadratic. "
         "The benchmark tests whether this local improvement carries over to new rows.")
    end()


def example():
    begin(2, "Worked example", "When can a weaker contrast win?")
    body("Consider two binary tests with 64 observations. Each combination occurs "
         "16 times. A second predictor B takes values +2 or -2. The current model predicts "
         "one half on every row. The last column counts joint occurrences.")
    table(["Test 1", "Test 2", "Rows", "Positive", "B = +2", "Positive and B = +2"],
          [[i//2, i%2, 16, *r] for i, r in enumerate(((4, 3, 0), (8, 13, 5), (9, 0, 0), (11, 16, 11)))],
          [64, 64, 61, 76, 80, 146], height=20)
    body("The table effect alone has zero score at the current fit. Ridge costs of 1 for the "
         "jump and 4 for the table step give curvature 5 for either jump and 68 for the table "
         "direction. The gradient contrasts are 4 and 3. Their curvature-weighted inner "
         "products with B are 0 and 13.")
    h("Optimized gain before the field penalty")
    y = p.y-21
    for j, (label, a, b) in enumerate((("Hold the table fixed", 3.2, 1.8),
                                      ("Refit the table", 3.2, 68/19))):
        x = L+258*j
        text(x, y, label, 10.1, "VB", INK)
        for k, value in enumerate((a, b)):
            y0 = y-28-28*k
            text(x, y0, f"Test {k+1}", 9.2, "V", MUTED)
            c.setFillColor(TEAL if value == max(a, b) else LIGHT)
            c.rect(x+39, y0-2, 39*value, 12, stroke=0, fill=1)
            text(x+45+39*value, y0, f"{value:.2f}", 9.1, "VB", INK)
    p.y = y-80
    p.note("Both panels start at zero and show twice the reduction in the regularized "
           "Newton quadratic. Teal marks the larger score in each comparison.")
    body("With B fixed, the first test wins. Letting its coefficient change has no "
         "effect on this test. For the second test, refitting B reduces the cost of the "
         "jump because part of its effect can be cancelled.")
    formula("Test 2     3² / (5 − 13² / 68) = 68 / 19      >      16 / 5     Test 1")
    body("The winning jump is 68/57 and the table step is -13/57. The score for "
         "moving the table coefficient alone was zero, so subtracting that direction "
         "from the gradient would have left the original ranking unchanged.")
    end()


def method():
    begin(3, "Conditional optimization", "One free coefficient, many branches")
    body("At the start of a boosting round, freeze the negative gradient g and positive "
         "diagonal curvature H. The tree F starts with the usual regularized constant. "
         "For a candidate threshold form a column of X in each eligible parent. Subtract "
         "the curvature-weighted mean from the binary test inside that parent and put "
         "zero elsewhere. The columns have disjoint support and are orthogonal to F in H.")
    h("Eliminating the table coefficient")
    body("Let B be the scalar table prediction. Use ridge penalties on the jump vector u "
         "and on this round's table coefficient d. The following quantities describe the "
         "joint quadratic before charging any cost to the field.")
    formula("D = XᵀHX + λI      z = Xᵀg      c = XᵀHB      A = 4 + BᵀHB      b = Bᵀ(g − HF)")
    body("The best d for fixed u is (b minus the inner product of c and u) divided by A. "
         "Subtract the gain available without a cut. The remaining objective has a "
         "corrected gradient and a diagonal matrix with one rank-one correction.")
    formula("2ℓᵀu − uᵀMu              ℓ = z − cb/A              M = D − ccᵀ/A")
    h("Three sums for all eligible parents")
    formula("L = ℓᵀD⁻¹ℓ              T = cᵀD⁻¹ℓ              C = cᵀD⁻¹c")
    formula("Q = L + T²/(A − C)              u* = D⁻¹(ℓ + cT/(A − C))")
    body("Q is the optimized gain. Orthogonality gives A minus C at least 4. Each "
         "parent contributes three scalar terms from counts, gradients, curvatures "
         "and curvature times B. With n active rows, p columns, k parents and at most "
         "K bins per column, the padded histogram scan costs O(np + kpK) per level.")
    h("Paying for a field")
    body("For current field energy E and price t, optimize the jump radius r in the "
         "corrected metric. Scale the winning jump by the ratio of r to the square root "
         "of Q. Add its squared radius to E, update F and b, and reconsider d at the "
         "next level. Apply the learning rate once to the tree and its final table step.")
    formula("maximize     2r√Q − r² − 2t(√(E + r²) − √E)        over r ≥ 0")
    end()


def guarantee():
    begin(4, "Fixed-tree guarantee", "The cost of keeping earlier jumps fixed")
    body("The ideal comparison refits the root, all accepted jumps and one shared "
         "table coefficient on exactly the chosen tree. Let J be the sequential gain "
         "and J* the largest attainable gain for that structure under the same "
         "quadratic and history charge, before applying the learning rate.")
    h("How strongly does the tree align with the table?")
    body("Stack all the centered columns and the root. Their curvature inner products "
         "vanish even across levels because an earlier column is constant within a "
         "later parent. The combined ridge matrix D remains diagonal. With c and A "
         "defined as on page 3 for this larger design, let P measure alignment.")
    formula("P = cᵀD⁻¹c / A                 0 ≤ P ≤ 1 − 4/A < 1")
    h("Theorem for one round")
    body("With no history penalty the sequential gain is at least (1 minus P) times "
         "the optimal gain. This factor is sharp. For a positive penalty t and all "
         "initial field energies at least h squared, a second bound applies.")
    formula("J ≥ (1 − P) J* / (1 + 2κ√P + κ²)                   κ = t/(4h)")
    body("The study initializes each energy to four times the squared penalty. This "
         "gives a value of 1/8 for kappa or a smaller value as energy accumulates.")
    h("A certificate for a particular fitted tree")
    body("After eliminating the table step, let e be half the gradient of the full "
         "objective at the sequential solution. The convex charge lies above its tangent. "
         "The remaining quadratic bounds the possible improvement and is exact when "
         "the field penalty vanishes.")
    formula("0 ≤ J* − J ≤ eᵀD⁻¹e + (cᵀD⁻¹e)² / (A − cᵀD⁻¹c)")
    body("The proof separates changes in e due to subsequent table updates and "
         "repeated use of a field. Cauchy-Schwarz controls the first term. An integral "
         "bound on the change of inverse field radii controls the second.")
    body("For example, one test case has a centered table direction and two levels. "
         "The first jump is frozen at 4/5. Refitting allows it to move to 24/29. "
         "With no field charge the certificate equals the exact loss of 1/725 in "
         "twice-gain units.")
    p.note("The supplement gives the derivation, a sharp example and a sufficient step-size "
           "condition for descent. The bound can be weak when the table lies close to the "
           "tree span. It does not cover the choice of structure, subsequent rounds, "
           "calibration or performance on new observations.")
    end()


def synthetic():
    begin(5, "Controlled experiment", "What if the signal needs cancellation?")
    body("Let X, Z and E be independent signs. Only X and Z can split a tree. Supply "
         "a known table direction B. The true logit contains an orthogonal term R "
         "that a learner can recover by combining Z and B.")
    formula("B = ρZ + sE       R = sZ − ρE       s = √(1 − ρ²)       logit = 0.65X + 1.1R")
    records = data("simulation", case="hidden", rounds="4")
    pairs = {k: [r for r in records if r["channel"] == k] for k in ("full", "weaker")}
    h("Expected log loss after four trees")
    y = p.y-15
    for j, (name, title) in enumerate((("full", "Observed B"), ("weaker", "Missing E at prediction"))):
        x = L+31+252*j
        text(x+88, y, title, 9.5, "VB", INK, "mid")
        for value in (.58, .62, .66, .70):
            base = y-24-1150*(.70-value)
            line(x, base, x+178, base)
            text(x-6, base-2, f"{value:.2f}", 7.9, "V", MUTED, "right")
        for i, row in enumerate(pairs[name]):
            x0 = x+i*59
            text(x0, y-179, f'{float(row["rho"]):.2f}', 8, "V", MUTED, "mid")
            va, vb = (y-24-1150*(.70-float(row[k])) for k in ("profile", "residual"))
            line(x0, va, x0, vb, MUTED, 1.1)
            c.setFillColor(BROWN)
            c.rect(x0-3.5, vb-3.5, 7, 7, fill=1, stroke=0)
            c.setFillColor(TEAL)
            c.circle(x0, va, 2.85, fill=1, stroke=0)
    p.y = y-201
    text(L, p.y, "Circle   ProfileBoost", 8.6, "VB", TEAL)
    text(L+128, p.y, "Square   Residual", 8.6, "VB", BROWN)
    text(R, p.y, "Horizontal axis   Correlation of Z with B", 8.6, "V", MUTED, "right")
    p.y -= 11
    p.note("Each point averages 256 samples of 512 labels. Risks integrate over all eight corners "
           "and both outcomes. The right panel predicts with B reduced to its Z component. "
           "The target and the fitted models remain fixed. Lower is better.")
    body("At correlation 0.90 the full rule selected Z first in 254 samples and the "
         "residual rule in 28. With B available, the loss fell by 0.04761, with paired "
         "Monte Carlo standard error 0.00019. At correlation 0.98 losing E turned a "
         "0.03515 advantage into a 0.01247 disadvantage.")
    h("Checks at correlation 0.90 with the full table")
    rows = [r for r in data("simulation", rounds="4", channel="full") if float(r["rho"]) == .9]
    table(["Scenario", "Optimal", "After", "Residual", "ProfileBoost"],
          [[r["case"].capitalize(), *(number(r, m, 5) for m in ("optimal", "after", "residual", "profile"))]
           for r in rows], [110, 82, 82, 90, 110], ["Hidden"], height=19)
    p.note("Null removes all signal. Direct replaces R by B. Mixed adds 1.1B to the hidden "
           "logit. The direction is supplied here. The real tasks require learning it from data.")
    end()


def design():
    begin(6, "Benchmark design", "Does a better local score transfer?")
    body("We used 18 TabArena tasks and five CARTE tasks already studied in this project. "
         "Three outer folds per task gave 69 comparisons. We reused the verified scores "
         "of the three calibrated libraries and the earlier research models on identical splits.")
    h("Preventing direct reuse of a training label")
    body("Linked rows and exact profiles stay together. For each of five training folds, "
         "we fit an entire match dictionary on the other four. The signal B sums contributions "
         "from individual fields, joint keys and frequency buckets. We center this sum "
         "on the fitting rows. Validation and prediction use one full-training dictionary.")
    body("For each of six settings, one validation half selects the first minimum with "
         "patience 50 and a cap of 1,536 rounds. The other half calibrates the prediction. "
         "We swap the roles and average the two logits. Trees share thresholds across "
         "branches. Each branch can skip an infeasible threshold.")
    h("Three ways of learning the table step")
    s, r = summary(), paired()
    table(["Mode", "Gradient", "Metric", "Log loss", "Wins", "Difference"],
          [[NAMES[m], a, b, number(s[m]), r[m]["wins"]+" / 23" if m in r else "-",
            f'{float(r[m]["delta"]):+.6f}' if m in r else "-"]
           for m, a, b in (("profile", "Adjusted", "Joint"), ("residual", "Adjusted", "Diagonal"),
                           ("after", "Original", "Diagonal"))],
          [107, 86, 79, 79, 60, 86], ["ProfileBoost"], height=22)
    p.note("All modes update the table coefficient at the end of each tree. After holds the "
           "increment at zero when scoring a level. Residual holds it at the optimum before the cut. "
           "Differences subtract the comparator from ProfileBoost. Wins count lower-loss tasks.")
    body("The mechanism criterion required lower mean loss and at least 12 wins against "
         "both controls. ProfileBoost passed only against Residual. Removing any two tasks "
         "leaves the direction of both mean differences unchanged.")
    h("Keeping the fitted effect matters")
    body("Carrying the fitted slope into calibration beat a separate late fit on 21 tasks "
         "and reduced mean loss by 0.00360. Omitting all tables at deployment raised mean "
         "loss by 0.03396. These controls reuse the trees selected with the table direction.")
    end()


def task_chart():
    begin(7, "Task-level results", "Where did ProfileBoost lose ground?")
    body("The plot subtracts each comparator's log loss from ProfileBoost's log loss. "
         "A point left of zero favors ProfileBoost. Labels give differences in thousandths "
         "of a nat. Tasks are ordered by the difference from WeaveBoost.")
    rows = sorted(data("mechanism"), key=lambda r: float(r["vs_weave"]))
    y = p.y-12
    x = L+137
    def at(v):
        return x+11.5*(v+4)
    text(L, y, "Task", 8.5, "VB", INK)
    text(R-57, y, "Weave", 8.3, "VB", TEAL, "right")
    text(R, y, "Cat", 8.3, "VB", BROWN, "right")
    for t in (-4, 0, 4, 8, 12, 16):
        text(at(t), y, str(t), 8, "V", MUTED, "mid")
        line(at(t), y-5, at(t), y-442, MUTED if not t else LIGHT, 1.1 if not t else .5)
    for i, row in enumerate(rows):
        yy = y-18.8*(i+1)
        title = {"roger_ebert": "Roger Ebert", "us_accidents_severity": "US accidents",
                 "jm1": "JM1", "heloc": "HELOC"}.get(row["task"], row["task"].capitalize())
        a, b = [float(row["vs_"+m])*1000 for m in ("weave", "catboost")]
        text(L, yy-2.7, title, 8.9, "V", INK)
        line(at(a), yy, at(b), yy, LIGHT, 1.5)
        c.setFillColor(BROWN)
        c.rect(at(b)-3.2, yy-3.2, 6.4, 6.4, fill=1, stroke=0)
        c.setFillColor(TEAL)
        c.circle(at(a), yy, 2.85, fill=1, stroke=0)
        text(R-57, yy-2.7, f"{a:+.2f}", 8.4, "V", TEAL, "right")
        text(R, yy-2.7, f"{b:+.2f}", 8.4, "V", BROWN, "right")
    p.y = y-459
    text(L, p.y, "Circle   WeaveBoost", 8.7, "VB", TEAL)
    text(L+142, p.y, "Square   CatBoost", 8.7, "VB", BROWN)
    p.y -= 14
    body("The only wins against WeaveBoost came on Amazon, US accidents and Michelin. "
         "All three have a categorical field with over 64 levels in each training fold. "
         "On the six tasks meeting this condition the comparison was 3 to 3. WeaveBoost "
         "won the other 17. This subgroup analysis is descriptive.")
    p.note("Against CatBoost, the mean gap stays positive after deleting any two tasks. "
           "The corresponding ranges for LightGBM and XGBoost remain negative.")
    end()


def explanation():
    begin(8, "Interpretation and cost", "What remains visible in a prediction?")
    body("Every tree decision uses one original field. Each table key involves up to three. "
         "We can therefore compute exact reference Shapley values for the deployed model "
         "by adding tree contributions and enumerating the fields within each key.")
    h("A common field replacement game")
    s = summary()
    table(["Method", "Mass 90", "Stable", "Free", "Residual"],
          [[NAMES[m], *(pct(s[m], k) for k in ("mass90", "fixed10", "free10", "relative"))]
           for m in ("profile", "after", "residual", "weave", *LIBS)],
          [120, 83, 80, 80, 90], ["ProfileBoost"], height=18.6)
    p.note("Mass 90 is the fraction of fields carrying 90% of absolute attribution. Stable counts "
           "queries retaining the three leading fields and signs under transfers of up to 10% of "
           "reference mass at a fixed baseline. Free allows the baseline to move. Residual is the "
           "relative absolute logit gap after restoring the three leading fields on reference rows.")
    body("ProfileBoost used fewer fields than CatBoost, whose leading lists were more stable. "
         "Each split uses 32 queries and eight references. We enumerated subsets up to ten "
         "fields and sampled four orders and their reversals per query and reference above ten. "
         "On 45 wider splits the mean absolute deviation of ProfileBoost stability from its exact "
         "calculation was 2.01 percentage points.")
    h("Computational cost per outer fold")
    records = []
    for m in ("profile", "weave", *LIBS):
        group = data("resources", method=m)
        records.append([NAMES[m], *(f"{mean(float(v[k]) for v in group):,.2f}"
                         for k in ("cpu", "retained_both", "deployed"))])
    table(["Method", "CPU seconds", "Retained", "Deployed"], records,
          [132, 108, 108, 105], ["ProfileBoost"], height=18.6)
    p.note("Retained counts trees in both stopping directions. Deployment can share prefixes. "
           "The validation stage includes dictionary refits, calibration and two additional "
           "ProfileBoost readouts. Each learner used a single thread on an Intel i7-14700KF. "
           "Jobs ran concurrently. Comparator timings come from earlier runs.")
    end()


def discussion():
    begin(9, "Interpretation and evidence", "What the comparison establishes")
    h("Local optimization")
    body("At a fixed candidate the profiled denominator can only raise the optimized score "
         "relative to holding the table step at its current optimum. On 518,758 selected "
         "levels, 50,564 cuts differed from that control at the same state. The chosen "
         "field changed in 42,214 cases. The extra term accounted for 4.20% of summed raw "
         "gain on those levels. These decisions share rows, gradients and fitted trees.")
    h("Transfer")
    body("The average improvement against the residual rule came from CARTE. On the 18 "
         "TabArena tasks the mean difference was +0.000022 despite 12 wins. A simpler "
         "alternative that updates the table coefficient after each tree did better overall. "
         "The controlled experiment shows one possible cost of a training-to-prediction "
         "change in the table direction. It does not identify the cause of the benchmark loss.")
    h("Scope")
    body("The joint criterion requires smaller mean loss, at least 12 wins and a two-sided "
         "Holm-adjusted sign probability at most 0.05 against each library. Explanations must "
         "use no larger a field fraction and have at least as stable a signed leading list. "
         "The tasks informed development. Their signs can be dependent. The finite reference "
         "game does not measure comprehension by people.")
    h("Relationship to earlier methods")
    body("STIMA compares splits in joint regressions. Orthogonal gradient boosting anticipates "
         "rule refits. GPBoost uses a related weighted geometry. The specific construction here "
         "aggregates a block of centered jumps across parents and applies the history charge "
         "in the same corrected metric. Priority for this combination remains open.")
    h("Reproduction")
    body("A fresh fit reproduced 2,484 training trajectories and all 345 score and attribution "
         "records. The offline check rebuilds the nine benchmark tables from locked journals.")
    p.p("<b>python -BS research/profile265/verify.py</b>", 9.5, 13, 7, "V")
    for label, page in [("Derivation, proof of the bound and its sharpness", "theory"),
                        ("Prior work and references to original sources", "related"),
                        ("Simulation design and Monte Carlo errors", "simulation"),
                        ("Reproduction guide and Python API", "reproduce")]:
        url = URL.replace("/tree/", "/blob/")+"/"+page+".md"
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.25, 13, 4, "V")
    for label, url in [
        ("Dusseldorp et al. STIMA, section 2.", "https://doi.org/10.1198/jcgs.2010.06089"),
        ("Yang et al. Orthogonal gradient boosting, equation 14.",
         "https://proceedings.mlr.press/v238/yang24b/yang24b.pdf#page=5"),
        ("Sigrist. Gaussian process boosting, equation 7.", "https://arxiv.org/pdf/2004.02653#page=8")]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.25, 13, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("ProfileBoost. Refitting a table effect at every split")
    c.setSubject("Tree growth, rank-one profile corrections and fixed-tree guarantees")
    for page in (overview, example, method, guarantee, synthetic, design, task_chart, explanation, discussion):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
