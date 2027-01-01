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
from research.offset256 import proof, trace

OUT = ROOT / "output/pdf/OffsetBoost.pdf"
DATA = ROOT / "results/256"
MODELS = dict(offset="OffsetBoost", catboost="CatBoost", lightgbm="LightGBM",
              xgboost="XGBoost", smooth="Smooth", encoded="Encoded", cold="Cold",
              hard="Hard", bare="Bare", native="CatBoost native")
CORE = ("offset", "catboost", "lightgbm", "xgboost", "native")
CONCLUSION = ("OffsetBoost attained lower average loss and more compact, stable "
              "field attributions than the three numeric baselines. Native CatBoost "
              "had the lowest mean loss. No primary loss comparison survived Holm "
              "correction. The benefit of category statistics reversed when Amazon "
              "was removed. The joint criterion failed.")
SMOOTHING = ("The positive start reduced mean loss by 0.000045 relative to Cold, "
             "with wins on seven of 18 tasks. Removing the penalty while keeping "
             "category statistics gave a further 0.000207 reduction. The penalty "
             "concentrated attribution mass on fewer fields in 15 tasks, with one "
             "tie, but failed the loss condition of the mechanism check.")


def read(name, **filters):
    with (DATA/f"{name}.csv").open(encoding="utf-8", newline="") as src:
        return [v for v in csv.DictReader(src) if all(v[k] == s for k, s in filters.items())]


def summary(rule="mean"):
    return {r["method"]: r for r in read("summary", rule=rule)}


def paired(rule="mean"):
    return {r["rival"]: r for r in read("paired", rule=rule)}


def number(row, field="loss", digits=6):
    return f"{float(row[field]):.{digits}f}"


pdfmetrics.registerFont(TTFont("Math256", str(Path(matplotlib.get_data_path())/
                                              "fonts/ttf/DejaVuSans.ttf")))


def formula(s):
    p.y -= 14
    text((L+R)/2, p.y, s, 11., "Math256", INK, "mid")
    p.y -= 13


def symbols(s):
    return "".join(f'<font name="Math256">{v}</font>' if v in "τΣ√λ≥≤θ²" else v for v in s)


def note(s):
    p.note(symbols(s))


def body(s):
    p.p(symbols(s), 12.5, 17.8, 10)


def end():
    print(f"Page {p.page}, space left {p.y-49:.1f} pt")
    if p.y < 49:
        raise ValueError(f"Page {p.page} overflow")
    line(L, 43, R, 43)
    text(L, 27, "OffsetBoost    /    Smooth field regularization    /    Study 256", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   08", 8, "VB", TEAL, "right")
    c.showPage()


def method():
    begin(2, "Method", "How a weak field can enter the tree")
    body("A split uses a common threshold across the eligible parents at a level. "
         "Each parent gets its own logit jump b, centered using the fraction q of its "
         "curvature that falls to the right. The two increments are -qb and (1 - q)b "
         "before multiplying by the learning rate. Write G and H for the negative "
         "gradient sum and the curvature sum in the parent, with subscript R for its "
         "right child. Let λ be a ridge penalty on each jump.")
    formula("q = H_R / H       z = G_R − qG       d = λ + Hq(1 − q)       a² = Σ z² / d")
    body("The sum spans parents that can put at least eight rows in each child. "
         "A parent that cannot use the winning threshold stops. We stabilize the "
         "logistic objective around the initial logit with curvature 0.05 divided "
         "by the square root of the training size.")
    h("A smooth cost for reusing an original field")
    body("Each field starts with norm h. Its current norm u contains h² and all "
         "earlier squared jumps weighted by d under one square root. A proposed "
         "level adds r² to the squared norm. Its best penalized improvement in the "
         "quadratic approximation is given below, in twice-loss units.")
    formula("r² = Σ db²       Vᵤ(a) = max over r ≥ 0 of  2ar − r² − 2τ (√(u² + r²) − u)")
    body("Cauchy-Schwarz gives the optimal direction b = (r/a)z/d for a positive "
         "signal. Only the winning field changes state. The scalar solution is "
         "unique for h positive. The profile increases with a, so only the best "
         "threshold of each encoded column needs a scalar solve.")
    formula("v = √(u² + r²)       r (1 + τ/v) = a       u ← v")
    h("What changes at the first split")
    body("At a zero start, the first jump has magnitude max(0, a - τ). Many weak "
         "signals can therefore all be suppressed. At h = 2τ every positive offer "
         "has positive score. The jump and score each retain at least two thirds "
         "of their unpenalized counterparts, before numerical tolerances.")
    formula("r ≥ 2a/3       Vᵤ(a) ≥ 2a²/3       τ = 0.2 √(2 log(max(2, p)))")
    note("The bound on the jump follows from v ≥ h. For the score, bound the "
         "increase in norm by r²/(2u) and optimize the resulting quadratic. "
         "The constant is approached by weak first offers. A positive score "
         "does not ensure that a field wins the level. Here p counts original fields.")
    h("Implementation")
    body("The derivative of the stationarity equation in r is at least one. "
         "Fifty bisections between max(0, a - τ) and a solve for the magnitude. "
         "The selected level updates the norm before shrinkage by the learning "
         "rate. Only one scalar per original field carries this history across trees.")
    end()


def curve():
    left, right, top, bottom = L+51, R-11, p.y-19, p.y-138

    def x(u):
        return left+(right-left)*(u+1)/6

    def y(v):
        return bottom+(top-bottom)*v/1.1

    text(L, top+11, "Worst relative loss in quadratic gain (%)", 8.6, "VB", MUTED)
    for k in range(5):
        h0 = y(k/4.)
        line(left, h0, right, h0)
        text(left-7, h0-3, f"{k/4.:.2f}", 8., "V", MUTED, "right")
    for k in range(-1, 6):
        label = f"{10.**k:,.1f}" if k < 0 else f"{10**k:,}"
        text(x(k), bottom-9, label, 8., "V", MUTED, "mid")

    def value(u):
        m = 10.**u
        return 100*(1-proof.envelope(m, 2., 1.)/proof.solve(math.sqrt(m), 2., 1.)[1])

    prev = None
    for i in range(301):
        u = i/50-1
        pt = x(u), y(value(u))
        if prev is not None:
            line(*prev, *pt, TEAL, 1.65)
        prev = pt
    peak = math.log10(54.60598757)
    u, v = x(peak), y(value(peak))
    c.setFillColor(BROWN)
    c.circle(u, v, 3.4, stroke=0, fill=1)
    line(u+4, v, u+30, v+9, BROWN)
    text(u+33, v+7, f"{value(peak):.5f}%", 8.4, "VB", BROWN)
    text((left+right)/2, bottom-25, "Normalized total raw gain M / τ², logarithmic scale",
         8.5, "Math256", MUTED, "mid")
    p.y = bottom-40


def bounds():
    begin(3, "Theory", "The worst cost of sequential decisions")
    body("Fix the candidate thresholds and quadratic terms for one field. Let M be the sum of their "
         "raw gains a². The penalty telescopes to twice τ times the change in norm. "
         "A retrospective optimizer can refit every jump on this same list at once. "
         "Its gain J is the one-step profile at initial norm h and signal √M.")
    h("Sharp envelope over all finite list lengths")
    body("Let S sum the optimized sequential scores. Define x as the unique root "
         "of B(x) = M on x ≥ h. The lower bound is an infimum approached by "
         "dividing the available mass into many equal gains. A single offer "
         "attains the upper endpoint.")
    formula("B(x) = x² − h² + 4τ(x − h) + 2τ² log(x/h)")
    formula("C(x) = x² − h² + 2τ(x − h)      C(x) ≤ S ≤ J")
    body("For a step from u to v, subtract θ times its raw gain from its score, "
         "where θ = x/(x + τ). The derivative in v has the sign of v - x. "
         "Integrating its negative part over the entire interval from h to x "
         "bounds the sum below by C(x) - θB(x). The full proof and a rational "
         "certificate for the sharp ratio accompany this report.")
    curve()
    h("A guarantee for fixed offers")
    body("At h = 2τ, the infimum of S/J exceeds 99.03% for positive mass. "
         "The largest possible relative loss occurs near M/τ² = 54.606. "
         "At h = 0, enough tiny offers can yield zero despite a positive joint gain.")
    a = trace.verify()
    note(f"On {a['fields']:,} field histories from {a['paths']} fitted models, an independent "
         f"scalar solver gave a minimum ratio of {100*a['min_ratio']:.4f}% and a ratio "
         f"of sums of {100*a['ratio']:.5f}%. A different early split changes future gradients "
         "and partitions. Neither bound compares entire retrained trees or their test losses.")
    end()


def design():
    begin(4, "Design", "What was held fixed")
    body("We use the third official three-fold repeat of 18 binary TabArena tasks "
         "previously studied in BoostPaths. The data sources are familiar. Test "
         "features are used for duplicate-profile checks. Whole profiles are drawn "
         "for validation, targeting 20% of the remaining rows before further collision "
         "removal. Training dictionaries, thresholds "
         "and target statistics use the inner training split alone.")
    h("Six configurations for every method")
    table(["Setting", "1", "2", "3", "4", "5", "6"],
          [["Depth", 8, 8, 6, 4, 6, 3], ["Learning rate", ".05", ".09", ".12", ".07", ".07", ".10"],
           ["Jump ridge", 6, 2, 2, 6, 3, 1]], [1.7, 1, 1, 1, 1, 1, 1], height=20)
    note("Rows give OffsetBoost settings. Library-specific grids are recorded in protocol.json "
         "and native_protocol.json. The number of attempts is matched. CPU time is unrestricted.")
    body("Each trajectory keeps the earliest validation log loss minimum, with "
         "patience 50 and a cap of 1,536 rounds. We average six logits. Secondary "
         "rules retain only the first setting or the validation winner. Shared "
         "numeric inputs serve all models. OffsetBoost also uses category statistics. "
         "A fourth comparison gives the original categorical fields to CatBoost.")
    h("Out-of-fold evidence for each eligible field")
    body("A categorical field represented by one column with at least three "
         "training levels gets two extra columns. Divide distinct profiles into "
         "five folds without using labels. For each training row use counts from "
         "the other folds. For its category let n be the total and s the positives. "
         "Let P be the positive rate of those folds with a half count per class.")
    formula("log((s + 10P) / (n − s + 10(1 − P))) − log(P / (1 − P))       log(1 + n)")
    body("At inference we use the full training maps. Unseen keys get two zeros. "
         "Full maps can change count scales. All columns of one field share a "
         "norm and one sampling decision. We sample 80% of original fields at "
         "each level, rounded up, and use at most 128 bins per column.")
    h("One vote and one weight per task")
    body("Average natural log loss over rows, then folds, then tasks. A paired "
         "two-sided exact sign test drops absolute differences up to 1e-12. "
         "Holm correction covers four library comparisons. The test assumes "
         "independent fair signs under the null and addresses the direction of "
         "differences. The protocol is locally hashed without external timestamping.")
    end()


def overview():
    begin(1, "Binary classification", "OffsetBoost\nSmooth penalties for field reuse")
    p.p("When one field contributes many weak updates, a hard entry threshold can "
        "reject every update. We derive a smooth split criterion and a sharp limit "
        "on what sequential fitting can lose when the candidates are fixed.",
        12., 17.6, 14, "V", TEAL)
    h("Results on 18 binary tasks")
    s, a = summary(), paired()
    body("The primary comparison averages six early-stopped logits. CatBoost appears "
         "twice to separate the shared numeric representation from its own handling "
         "of categories. All methods use the same observation splits.")
    table(["Method", "Log loss", "AUC", "Brier", "Mass 90", "Stable 3"],
          [[MODELS[m], number(s[m]), *[number(s[m], k, 4) if s[m][k] else "—"
              for k in ("auc", "brier", "mass90", "fixed10")]] for m in CORE],
          [1.65, 1., .9, .88, 1., 1.], ("OffsetBoost",), height=21)
    note("Mass 90 is the share of fields needed for 90% of absolute attribution mass. "
         "Stable 3 is the share of queries retaining the signed top three under 10% reference "
         "mass transfers preserving the reference logit. Lower Mass 90 and higher Stable 3 are preferred.")
    h("Paired comparisons")
    table(["Rival", "Mean gap", "Median", "W / T / L", "Sign p", "Holm p"],
          [[MODELS[m], number(a[m], "delta"), number(a[m], "median"),
            " / ".join(a[m][k] for k in ("wins", "ties", "losses")), number(a[m], "p", 5),
            number(a[m], "holm4", 5)] for m in CORE[1:]], [1.53, 1.15, 1.12, 1., .94, .94], height=20)
    note("Gaps subtract the rival’s log loss from OffsetBoost’s. W / T / L counts task wins, ties "
         "and losses for OffsetBoost. The joint criterion requires a negative mean, at least ten "
         "wins and Holm p at most 0.05 against every rival, plus both descriptive explanation "
         "conditions against each numeric library.")
    h("What the evidence supports")
    body(CONCLUSION)
    end()


def tasks():
    begin(5, "Outcomes", "All tasks and alternative selection rules")
    d = {(r["task"], r["method"]): r for r in read("by_task", rule="mean") + read("native", rule="mean")}
    columns = sorted(t for t, m in d if m == "offset")
    table(["Task", "Offset", "CatBoost", "LightGBM", "XGBoost", "Cat native"],
          [[t, *[number(d[t, m]) for m in CORE]] for t in columns],
          [1.47, 1.1, 1.1, 1.1, 1.1, 1.1], ("amazon",), height=18, fs=8.35)
    note("Log loss on each task, averaged over its three outer folds. Amazon was singled out "
         "in the plan because the numeric comparison had missed a large categorical effect "
         "in the preceding study. This subset and preprocessing differ from a leaderboard run.")
    h("The same six configurations under three selection rules")
    table(["Rule", "Offset", "CatBoost", "LightGBM", "XGBoost", "Cat native"],
          [[label, *[number(summary(rule)[m]) for m in CORE]]
           for rule, label in (("mean", "Mean logit"), ("first", "First only"), ("best", "Best valid."))],
          [1.47, 1.1, 1.1, 1.1, 1.1, 1.1], ("Mean logit",), height=19, fs=8.35)
    h("Sensitivity to task selection")
    z = paired()["native"]
    body(f"Against native CatBoost, the mean gap ranges from {number(z, 'low1')} to "
         f"{number(z, 'high1')} after deleting one task. Deleting any two gives a range "
         f"from {number(z, 'low2')} to {number(z, 'high2')}. These are exact extremes "
         "over subsets of the observed tasks. They carry no population coverage guarantee.")
    end()


def mechanisms():
    begin(6, "Ablations", "Separate the penalty from the encoding")
    s = summary()
    table(["Variant", "Strength", "Start", "Evidence", "Log loss", "Mass 90", "Stable 3"],
          [[MODELS[m], scale, start, flag, number(s[m]), number(s[m], "mass90", 4),
            number(s[m], "fixed10", 4)] for m, scale, start, flag in (
              ("offset", ".2", "2x", "yes"), ("cold", ".2", "zero", "yes"),
              ("encoded", "0", "zero", "yes"), ("smooth", ".2", "2x", "no"),
              ("hard", ".4", "zero", "no"), ("bare", "0", "zero", "no"))],
          [1.4, 1., .78, 1., 1.08, .95, .95], ("OffsetBoost",), height=20, fs=8.35)
    note("Strength multiplies the square root of twice the log field count. A 2x start sets "
         "the initial norm to twice the resulting penalty scale. Every variant has the "
         "same seed and six configurations. Only Cold isolates the starting norm at "
         "the primary strength with category statistics enabled.")
    body(SMOOTHING)
    h("The seven tasks with additional columns")
    rows = [r for r in read("mechanism") if int(r["eligible"])]
    table(["Task", "Fields", "Use (%)", "Offset gap", "Encoded gap"],
          [[r["task"], r["eligible"], f'{100*int(r["evidence"])/int(r["levels"]):.1f}',
            number(r, "loss_offset_smooth"), number(r, "loss_encoded_bare")] for r in rows],
          [1.55, .81, .92, 1.18, 1.23], ("amazon",), height=19)
    note("Fields counts eligible original fields. Use denotes the share of selected OffsetBoost "
         "levels splitting directly on added columns. Each gap compares evidence on versus "
         "off, with the same penalty. Negative values favor adding statistics.")
    effects = {(r["cohort"], r["contrast"]): r for r in read("sensitivity")}
    a, b = [effects["eligible", k] for k in ("loss_offset_smooth", "loss_encoded_bare")]
    x, y = [effects["eligible_ex_amazon", k] for k in ("loss_offset_smooth", "loss_encoded_bare")]
    body(f"On the seven tasks, the mean changes are {number(a, 'delta')} and "
         f"{number(b, 'delta')}. Without Amazon, they are {number(x, 'delta')} "
         f"and {number(y, 'delta')}. On the other eleven tasks, switching on "
         "evidence changes no validation path, test score, structure or explanation "
         "record in either comparison.")
    h("Where the aggregate gain comes from")
    body("Amazon accounts for the direction of both mean effects. With the "
         "smooth penalty, evidence improves its loss from 0.196339 to 0.163282. "
         "Native CatBoost reaches 0.148704. On Coupon, adding evidence increases "
         "loss by 0.005386. Each comparison favors evidence on three of seven tasks.")
    end()


def interpretation():
    begin(7, "Interpretation", "Explain the deployed predictor by field")
    body("We explain changes in log odds between a query x and a fixed reference z. "
         "For a set of original fields A, form a hybrid row with those fields from x "
         "and the rest from z. Its predicted logit is the value of the coalition. "
         "A Shapley contribution averages the marginal change on adding a field "
         "over all orders of the fields.")
    h("A sufficient condition for exact grouping")
    body("Freeze the fitted encoding T. Suppose every output block uses just one "
         "original field. Each block then commutes with replacing that field. "
         "Write H for the hybrid operation on fields or their encoded blocks.")
    formula("T(H_A(x, z)) = H_A(T(x), T(z))")
    body("Both games give the same logit for every coalition, even with collisions "
         "in the fitted category map. Their field contributions therefore agree. "
         "This holds for any common average over references and for our logit mixture. "
         "All reference rows, including training observations, must pass through "
         "the full deployment map. Reusing fold-specific training encodings could "
         "change the game.")
    h("Sensitivity to changing reference rows")
    s = summary()
    table(["Method", "Mass 90", "Fixed base", "Free base", "Trees"],
          [[MODELS[m], *[number(s[m], k, 4) for k in ("mass90", "fixed10", "free10")],
            number(s[m], "trees", 1)] for m in (*CORE[:4], "encoded", "hard")],
          [1.55, 1., 1.12, 1.12, 1.], ("OffsetBoost",), height=19)
    note("Average trees per ensemble. For 32 queries per fold we move up to 10% reference "
         "weight from four equally weighted training rows to four reserve rows. All weights "
         "are capped at one quarter. Fixed base preserves the model’s reference logit. "
         "Free base removes that constraint. Stability requires the same top three fields "
         "with the same signs under all allowed moves. Order within the three is immaterial.")
    h("What is still unknown")
    body("These measures assess concentration and sensitivity to a specific change of "
         "reference. They leave human comprehension, causal validity and resilience "
         "to retraining untested. The fixed-base constraint also defines a different "
         "set of admissible changes for every model. We report native CatBoost only "
         "for predictive metrics.")
    end()


def sources():
    begin(8, "Methods and limitations", "What can be claimed")
    h("Relation to earlier work")
    body("Tree-based feature selection already charges for introducing new "
         "features. Smooth group norms, out-of-fold logit contrasts and coalitions "
         "of encoded columns also have precedents. The narrower contribution here "
         "is a field norm for shared Newton thresholds, its exact sequential "
         "envelope and a sharp ratio to a retrospective optimum on frozen offers. "
         "The literature review is targeted. Priority remains open.")
    h("Limits of the comparison")
    body("The benchmark includes binary tasks with 2,000 to 50,000 rows and "
         "4 to 100 input fields. We revisited the same sources after inspecting "
         "earlier repeats. New splits cannot remove dependence on the datasets "
         "that motivated the method. No result here establishes performance "
         "on regression, multiclass tasks or unseen populations.")
    body("The next independent comparison needs unexamined sources, external "
         "registration of the frozen implementation, strong native categorical "
         "baselines and parallel evaluation under matched compute budgets. "
         "A separate user study would be needed to test whether compact field "
         "attributions improve actual decisions.")
    h("Reproduction")
    body("The main study logged 2,916 validation trajectories and refitted the "
         "models for evaluation and a fresh replay. We checked 324 additional "
         "native CatBoost trajectories by refitting, then reloaded the serialized "
         "models to reproduce predictions. A separate audit refitted the 324 "
         "primary models and reconstructed fixed-field gains without test rows.")
    note("The archive contains aggregate logs and code. Run python -BS research/offset256/verify.py "
         "with Python 3.13 for an offline audit. Full refitting requires the pinned OpenML data "
         "and the numerical environment. The sharp ratio and the field trace audit are supplementary.")
    h("Selected sources and supporting material")
    for label, url in [
        ("Xu et al. (2014). Gradient boosted feature selection.",
         "https://www.cs.cornell.edu/~kilian/papers/gbfs.pdf"),
        ("Lu, Lin and Yan (2015). Smoothed mixed norms, equation 10.",
         "https://zhouchenlin.github.io/Publications/2015-TIP-SmoothedLRR.pdf#page=3"),
        ("Zumel and Mount (2019 revision). vtreat, sections 3.2 and 3.4.",
         "https://arxiv.org/pdf/1611.09477#page=28"),
        ("Prokhorenkova et al. (2018). CatBoost and ordered target statistics.",
         "https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf"),
        ("Amoukou, Salaün and Brunel (2022). Grouping encoded fields.",
         "https://proceedings.mlr.press/v151/amoukou22a/amoukou22a.pdf#page=3"),
        ("Erickson et al. (2025). TabArena and its evaluation protocol.", "https://arxiv.org/abs/2506.16791"),
        ("BoostPaths 256. Proofs, protocol, implementation and reproduction.",
         "https://github.com/AdamCage/BoostPaths/tree/v0.86.0/research/offset256")]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.35, 12.6, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("OffsetBoost. Smooth penalties for field reuse")
    c.setSubject("Sharp sequential gain guarantees and binary tabular classification")
    for page in (overview, method, bounds, design, tasks, mechanisms, interpretation, sources):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
