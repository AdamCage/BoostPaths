"""CohortBoost with repeated observations. Run from the repository root with --build, then without it."""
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

OUT = ROOT / "output/pdf/CohortBoost.pdf"
pdfmetrics.registerFont(TTFont("Math", str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf")))
LIBS = ("catboost", "lightgbm", "xgboost")
CORE = ("cohort", *LIBS)
NAMES = dict(cohort="CohortBoost", weave="WeaveBoost", catboost="CatBoost", lightgbm="LightGBM",
             xgboost="XGBoost", balanced="Weights only", row_local="Local only", bare="No tables")
NAMES["global"] = "Global"
URL = "https://github.com/AdamCage/BoostPaths/tree/v0.94.0/research/cohort264"


def data(name, **filters):
    return p.rows(264, name, **filters)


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
    text(L, 27, "CohortBoost    /    Repeated observations    /    Study 264", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   08", 8, "VB", TEAL, "right")
    c.showPage()



TASKS = dict(circor="CirCor", mice="Mice", musk="Musk 2", parkinson="Parkinson")


def illustration():
    begin(2, "A fixed split", "Two equal splits with different information")
    body("Eight subjects each contribute eight rows. In both panels, 32 rows go left and "
         "32 go right. Each row of dots is one subject. The colors indicate which child "
         "a measurement reaches.")
    y = p.y-17
    for j, title in enumerate(("Subjects stay together", "Every subject crosses")):
        x = L+118+250*j
        text(x, y, title, 10.2, "VB", INK, "mid")
        for i in range(8):
            for k in range(8):
                c.setFillColor(TEAL if (i if not j else k) < 4 else BROWN)
                c.circle(x+18*(k-3.5), y-20-15*i, 4.65, fill=1, stroke=0)
        text(x, y-149, ("A = 1/8", "A = 1")[j], 11, "VB", TEAL, "mid")
    p.y = y-165
    p.note("Each subject has one shared fair binary outcome. The current probability is one half. "
           "Every row has weight one and curvature one quarter. A is the factor that multiplies "
           "the centered gradient and curvature for this threshold.")
    h("Where does the pressure to split come from?")
    body("If every measurement of a subject takes the same branch, its contribution to the "
         "centered gradient repeats eight times. The variance for this subject grows by a "
         "factor of 64. The ordinary curvature grows by a factor of eight. Reducing the "
         "weight of the quadratic by eight restores the single-observation scale.")
    body("When a subject is split evenly, the left and right terms from a shared outcome "
         "cancel. The algorithm keeps the ordinary scale. In this example the shared "
         "outcomes generate zero centered gradient for the second split.")
    h("A counterexample")
    body("Suppose the first four measurements of each subject share one random label and the "
         "other four share an independent one. The second panel still gives zero working "
         "variance. Enumerating all 65,536 label assignments gives actual variance 16, "
         "four times the curvature. Agreement of the labels within a subject matters.")
    h("Intermediate partitions with one shared label")
    values = data("simulation_cut", scenario="shared", adjustment="local")
    table(["Rows crossing per subject", *(r["k"] for r in values)],
          [[label, *(number(r, key, 3) for r in values)] for label, key in
           (("Information factor", "alpha"), ("Variance / curvature", "ratio"))],
          [173, 60, 60, 60, 60, 60], height=20)
    p.note("Starting from the left panel, move the same number of rows of each subject "
           "to the other side. The ratio uses the adjusted score and adjusted curvature.")
    end()


def method():
    begin(3, "Local estimation", "An information factor for each candidate")
    body("Fix one open parent and a threshold T. Write g and h for the negative gradient and "
         "positive working curvature per row before weighting. Each subject has total weight "
         "m equal to the mean number of measurements per subject. Let c be the indicator "
         "T centered by its curvature-weighted mean.")
    formula("z = Σᵢ wᵢ gᵢ cᵢ       v = Σᵢ wᵢ hᵢ cᵢ²       M = Σᵤ (Σᵢ∈ᵤ wᵢ √hᵢ cᵢ)²")
    body("Under a common standardized shock within each subject and uncorrelated shocks "
         "across subjects, M is the working variance of z. Choose the largest factor A at "
         "most one such that the variance of Az is at most the scaled curvature Av.")
    formula("A² M ≤ Av       A = v / max(v, M)       1/m ≤ A ≤ 1")
    body("Cauchy-Schwarz within each subject gives M at most mv. This proves the lower "
         "bound for equal total weights. The two panels on page 2 attain the bounds. "
         "Both the size of the subject and its distribution across the split matter.")
    h("Consequences for a Newton step")
    body("With ridge strength lambda the independent jump and twice the optimized gain are")
    formula("jump = z / (v + λ/A)             gain = (Az)² / (Av + λ).")
    body("Literal replication of each row r times with one subject per original row gives "
         "A equal to 1/r. For fixed gradients, curvatures, eligibility and threshold the "
         "adjusted pair restores the original jump and score. Full refits can still change "
         "through binning, row-count minima, initialization and stopping.")
    body("When several parents share a threshold we pass each adjusted pair into the "
         "WeaveBoost profile. The contrast penalty uses a diagonal noise approximation. "
         "If a subject spans parents, covariance terms can change that approximation in "
         "either direction. The result above applies before adaptive selection.")
    h("One pass through ordered bins")
    body("For each subject keep the total load B and prefix load L, with row load equal "
         "to the weight times the square root of curvature. At left curvature fraction p, "
         "the working variance is the sum of squares of the differences L minus pB. Maintaining "
         "the three sums below takes constant work for each row crossing the boundary.")
    formula("M = Σ L² − 2p Σ LB + p² Σ B²")
    end()


def synthetic():
    begin(4, "Simulation", "A signal can vary within a subject")
    body("We drew 96 training subjects and 384 new subjects in each of 128 repetitions. "
         "Each subject has four or twelve measurements. Four predictors are constant within "
         "the subject and four vary by visit. All predictors are standard normal. One "
         "uniform draw per subject generates its responses from the specified probabilities.")
    h("Expected log loss on new subjects")
    sims = data("simulation")
    rows = []
    for key, name in (("null", "No signal"), ("stable", "Subject signal"), ("visit", "Visit signal")):
        s = {r["adjustment"]: r for r in sims if r["scenario"] == key}
        rows.append([name, number(s["local"], "bayes", 4), number(s["local"], "intercept", 4),
                     *(number(s[m], "loss", 4) for m in ("none", "global", "local"))])
    table(["Source of signal", "Bayes", "Intercept", "None", "Global", "Local"], rows,
          [126, 67, 85, 68, 68, 68], height=24, fs=9.0)
    p.note("None uses equal subject mass without split adjustment. Global multiplies every split "
           "by 1/8. Local computes A per parent and candidate. Bayes uses the true probabilities. "
           "The intercept uses the training prevalence. All performance metrics weight subjects equally.")
    body("For either nonzero signal, the true logit is 1.5 times the first relevant predictor "
         "minus the second. We integrate over new outcomes given the test covariates. "
         "The experiment uses one path of 24 trees with depth four, without tables, "
         "validation stopping or final calibration.")
    h("Paired changes from the global control")
    items = [r for r in sims if r["adjustment"] == "local"]
    table(["Scenario", "Local minus global", "MC error", "Wins / 128"],
          [[r["scenario"].capitalize(), number(r, "delta_global"), number(r, "se_delta_global"),
            r["wins_global"]] for r in items], [107, 145, 105, 88], height=22)
    p.note("Monte Carlo standard errors use paired differences across the 128 draws. The same "
           "covariates and uniforms generate each comparison within a draw.")
    body("With visit signal the local rule also wins 124 times against no adjustment. "
         "With stable subject signal that count falls to 12. Under the null the local "
         "rule reduces overfitting relative to both tree controls, yet a single intercept "
         "performs better. A fixed tree count reveals a cost to suppressing subject-level "
         "evidence when it carries genuine signal.")
    h("Complexity at a fixed tree count")
    body("Under the null the local learner averages 288 splits. Global averages 237 "
         "and no adjustment averages 231. The lower loss of the local learner under the "
         "null cannot be attributed simply to growing fewer splits.")
    end()


def design():
    begin(5, "Evaluation", "Which tasks can test the mechanism?")
    body("The development panel comes from study 263. Four tasks have repeated observations "
         "with known subject IDs. Each test fold holds out complete groups. Connected "
         "components also link identical predictor profiles. Three test folds per task "
         "cover each subject once. IDs are unnecessary at prediction time.")
    table(["Source", "Unit", "Units", "Rows", "Fields", "Outcome"], [
        ["CirCor", "Patient", "872", "942", "5", "Visit status"],
        ["Mice", "Animal", "72", "1,080", "77", "Genotype"],
        ["Musk 2", "Molecule", "102", "6,598", "166", "Class"],
        ["Parkinson", "Participant", "252", "756", "752", "Class"]],
        [92, 83, 55, 62, 54, 95], height=22, fs=8.9)
    p.note("Each subject receives the same total weight in its task. Losses of separate records "
           "within a subject are averaged. A molecule can have 1 to 1,044 conformations. "
           "CirCor has 70 patients with two visits, including 13 with different outcomes.")
    h("Two changes and their controls")
    body("CohortBoost combines equal subject mass with the local information factor. "
         "The weights-only control sets A to one. The global control sets A to the ratio "
         "of subjects to rows. We retain the original WeaveBoost score as a baseline and "
         "also fit the local adjustment with equal row weights.")
    body("Balancing alone has no effect on Mice or Parkinson because every subject has the "
         "same number of rows. On CirCor and Musk, CatBoost, LightGBM and XGBoost are "
         "refitted with matching weights for training, stopping and calibration. We reuse "
         "their earlier scores when every weight equals one.")
    h("What stays fixed")
    body("Six settings in each of two directions share the same training rows. Half of "
         "validation controls stopping with patience 50 and a cap of 1,536 rounds. The other "
         "half calibrates the prediction. Exchanging these roles and averaging the two logits "
         "keeps the protocol of study 263.")
    body("The five further tasks cover two Toronto services, future gas sensor batches, "
         "intensive care and wildlife translocation. Each row is a scoring unit. These tasks "
         "check the identity with WeaveBoost. A day or batch ID remains separate from a "
         "subject ID. All nine sources count once in the full comparison.")
    h("Scope of the weight change")
    body("Weights enter the starting logit, derivatives, stopping loss, centering and "
         "calibration. The categorical maps, dictionary of matches, bin boundaries and "
         "minimum of three rows per child use their existing construction.")
    end()


def explanations():
    begin(7, "Field attribution", "What changes in the explanations?")
    body("The fitted model combines trees and small tables. Each tree predicate still depends "
         "on one original field. Averaging the field contributions against a fixed set of "
         "training references gives an additive decomposition of the deployed logit.")
    for panel, title in (("repeated", "Four tasks with repeated measurements"), ("all", "All nine sources")):
        s = summary(panel)
        h(title)
        table(["Method", "Mass 90", "Stable", "Free", "Residual"],
              [[NAMES[m], *(pct(s[m], k) for k in ("mass90", "fixed10", "free10", "relative"))]
               for m in (*CORE, "weave")], [122, 85, 82, 82, 86], ["CohortBoost"], height=19, fs=8.6)
    p.note("Mass 90 is the fraction of fields carrying 90% of absolute attribution. Stable counts "
           "queries retaining the three leading fields and signs under transfers of up to 10% of "
           "reference mass at a fixed baseline. Free allows the baseline to move. Residual gives "
           "the relative absolute logit gap after restoring the three leading fields on reference rows.")
    body("CohortBoost has more compact and more stable explanations on average than the "
         "three libraries on the four repeated tasks. Across all nine sources, CatBoost "
         "has more stable signed lists and XGBoost needs a smaller fraction of fields. "
         "The full comparison therefore fails both explanation requirements.")
    h("Checking the common game")
    games = data("games", method="cohort")
    gap = mean(abs(float(r["fixed10"])-float(r["exact_fixed10"])) for r in games if r["kind"] == "sample")
    body("The comparison uses 32 queries and eight references per split. At most ten fields "
         "allow exact enumeration. Wider inputs use four shared permutations and their "
         "reversals for each query and reference. CohortBoost can also compute exact values. "
         f"Across 13 wide splits, the mean absolute change in stability from using its exact "
         f"values is {100*gap:.3f} percentage points. This check covers this model alone.")
    body("LightGBM has no active lists on Translocation, scoring zero stability and 100% "
         "Mass 90 under the protocol. All four metrics concern a field replacement game. "
         "They measure neither user comprehension nor the plausibility of hybrid records.")
    end()


def discussion():
    begin(8, "Scope and replication", "What the experiment establishes")
    h("Compute on tasks with repeated measurements")
    items = []
    for m in ("cohort", "global", "replica", *LIBS):
        r = [v for v in data("resources", method=m) if v["task"] in TASKS]
        items.append(["WeaveBoost" if m == "replica" else NAMES[m], len(r),
                      *(f"{mean(float(v[k]) for v in r):,.1f}" for k in ("cpu", "evaluated", "deployed"))])
    table(["Method", "Splits", "CPU seconds", "Evaluated", "Deployed"], items,
          [105, 55, 97, 92, 92], ["CohortBoost"], height=19)
    p.note("Means per split on a shared Intel i7-14700KF with one compute thread per learner. "
           "Evaluated counts rounds across twelve paths. The two stopping directions can share "
           "tree prefixes at deployment in the research models. Library timings cover only "
           "CirCor and Musk. Training costs differ across tasks and exclude the attribution audit.")
    h("Interpretation and limitations")
    body("All nine tasks informed development. The four tasks with repeated rows provide "
         "four votes. Even four wins give a two-sided sign probability of 0.125. Observations "
         "from the same subject and scores from overlapping training folds are dependent. "
         "New sources and direct comparisons with mixed-effects methods are priorities.")
    body("The algebra relates to scalar magnitude adjustment and clustered score methods. "
         "The implementation recomputes working variances for every threshold and updates "
         "the shared tree profile. The appendix specifies assumptions, counterexamples and "
         "related methods. These results cannot establish general superiority on tabular data.")
    h("Evidence and pointers")
    body("A fresh fit reproduced 900 training paths, 96 scores and 30 new attribution audits. "
         "The offline check reconstructs nine tables from two studies. Simulation inputs, "
         "tests, source definitions and the Python API are in the archive.")
    p.p("<b>python -BS research/cohort264/verify.py</b>", 9.5, 13, 7, "V")
    for label, page in [("Information bounds, derivation and computational complexity", "theory"),
                        ("Prior work on clustered trees, estimating equations and boosting", "related"),
                        ("Full design of the synthetic study and Monte Carlo errors", "simulation"),
                        ("Reproduction guide and example with subject IDs", "reproduce")]:
        url = URL.replace("/tree/", "/blob/")+"/"+page+".md"
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.25, 13, 4, "V")
    for title, url in [
        ("Ribatet, Cooley and Davison (2012). Magnitude adjustment, section 2.1.",
         "https://www3.stat.sinica.edu.tw/statistica/oldpdf/A22n217.pdf"),
        ("Rabinowicz and Rosset (2022). Tree methods for correlated data.",
         "https://jmlr.org/papers/volume23/21-0885/21-0885.pdf"),
        ("Fokkema and Zeileis (2024). Cluster-level score aggregation in trees.",
         "https://link.springer.com/article/10.3758/s13428-024-02389-1")]:
        p.p(f'<link href="{url}" color="#00685D">{title}</link>', 9.25, 13, 4, "V")
    end()


def overview():
    begin(1, "Study 264   /   Binary classification", "CohortBoost and repeated observations")
    body("<b>The local rule helped most on Mice.</b> "
         "Each candidate threshold receives an information factor that depends on where "
         "it sends the measurements of each subject. The algorithm also gives every subject "
         "equal total weight during fitting, stopping and calibration.")
    s, r = summary(), paired()
    a = summary("repeated")
    table(["Method", "Four tasks", "All nine", "Brier", "AUC", "Wins", "Holm p"],
          [[NAMES[m], number(a[m]), number(s[m]), number(s[m], "brier", 5),
            number(s[m], "auc", 4), *(["-", "-"] if m == "cohort" else
            [r[m]["wins"]+" / 9", number(r[m], "holm3", 4)])] for m in CORE],
          [103, 80, 80, 70, 57, 48, 63], ["CohortBoost"], height=23, fs=8.5)
    p.note("First two numerical columns show mean log loss on four tasks with repeated measurements "
           "and on all nine tasks. Other columns refer to all nine. Wins count lower losses for "
           "CohortBoost against each library. Lower loss and Brier and higher AUC are preferable.")
    h("Can weighting alone explain the effect?")
    body("Mean loss on the four tasks falls from 0.559576 with WeaveBoost to 0.525343 "
         "with subject weights alone and 0.520313 with the local correction. The local "
         "rule beats the global adjustment on three tasks. It improves on weights alone "
         "only on Mice. Both average gains reverse without this task. The prespecified "
         "mechanism criterion fails.")
    body("With the original row weights, CatBoost averaged 0.484663 on the nine tasks. "
         "Matching the subject weights lowers its loss to 0.467280. CatBoost then wins "
         "all four comparisons on repeated observations. CohortBoost has lower mean loss "
         "than LightGBM and XGBoost across the nine sources. The joint criterion fails.")
    h("Two different criteria")
    body("The development criterion asks for lower mean loss and at least three wins out of "
         "four against both weighting alone and global adjustment. The broader criterion "
         "requires lower mean loss and five wins or more against each library on all nine "
         "tasks. A two-sided sign test must pass Holm correction at 0.05 for all three "
         "comparisons. Differences up to 1e-12 count as ties.")
    body("For the broader criterion we also require at least as stable a signed list of the "
         "three leading fields and no greater field fraction for 90% of attribution mass. "
         "Study 263 informed this design. We treat this as development evidence.")
    end()


def results():
    begin(6, "Mechanism checks", "What did the local adjustment change?")
    scores = {(r["task"], r["method"]): r for r in data("by_task")}
    models = ("weave", "balanced", "row_local", "global", "cohort")
    table(["Source", "WeaveBoost", "Weights", "Local only", "Global", "CohortBoost"],
          [[name, *(number(scores[t, m], "loss", 5) for m in models)] for t, name in TASKS.items()],
          [83, 91, 73, 82, 71, 94], height=22, fs=8.6)
    p.note("Log loss by source. Weights applies subject balancing only. Local only corrects splits "
         "with equal row weights. Global uses balancing and a fixed multiplier. CohortBoost "
           "combines balancing with a local multiplier. All models use match tables.")
    body("On Mice every animal contributes exactly 15 measurements. Weighting leaves the "
         "loss unchanged. The local rule reduces it by 0.02585 nats, closing 68% of the "
         "gap to CatBoost. On Musk, balancing alone reduces loss by 0.13769. Adding the "
         "local rule raises loss by 0.00301. The two improvements have different origins.")
    h("How much information reaches the fitted splits?")
    records = {r["task"]: r for r in data("mechanism")}
    table(["Task", "Smallest A", "Mean A", "Reduced", "Curvature"],
          [[name, number(records[t], "minimum", 4), number(records[t], "alpha", 4),
            pct(records[t], "reduced"), pct(records[t], "retained")] for t, name in TASKS.items()],
          [108, 94, 79, 85, 94], height=22)
    p.note("Reduced counts the fraction of selected splits with A below one by more than 1e-10. "
           "Curvature divides the sum of adjusted split curvatures by their original sum. "
           "We count merged prefixes once per setting and split before calibration.")
    h("Sensitivity to task choice")
    r = paired("repeated")
    table(["Comparator", "Difference", "Wins", "Omit any one source"],
          [[NAMES[m], number(r[m], "delta"), r[m]["wins"]+" / 4",
            f'{float(r[m]["low1"]):+.5f} to {float(r[m]["high1"]):+.5f}']
           for m in ("balanced", "global", "weave")], [115, 86, 62, 165], height=20)
    p.note("Difference subtracts comparator loss from CohortBoost loss. Ranges give the smallest "
           "and largest means after deleting one task. Negative numbers favor CohortBoost.")
    body("Recalibrating without the match tables increases average loss by 0.00635 on "
         "the four tasks. The tables make the largest difference on Parkinson, where they "
         "lower loss by 0.01462.")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("CohortBoost and repeated observations")
    c.setSubject("Working variance of a Newton split for clustered binary outcomes")
    for page in (overview, illustration, method, synthetic, design, results, explanations, discussion):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
