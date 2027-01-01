"""Rebuild the English research report with ReportLab and the published tables."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.shift239 import paper as p
from research.shift239.paper import (c, begin, text, table, line, h, L, R,
                                     TEAL, MUTED, BROWN, INK, LIGHT)
from research.loom257 import proof, trace

OUT = ROOT / "output/pdf/LoomBoost.pdf"
DATA = ROOT / "results/257"
MODELS = dict(loom="LoomBoost", catboost="CatBoost", lightgbm="LightGBM",
              xgboost="XGBoost", offset="OffsetBoost", solo="Solo", detached="Detached",
              targets="Targets", flat="Flat", native="CatBoost native")
CORE = ("loom", "catboost", "lightgbm", "xgboost", "native")
CONCLUSION = ("LoomBoost beat XGBoost on 15 of 18 tasks and passed the Holm threshold "
              "for this comparison. The other three loss tests did not pass. Native "
              "CatBoost had the lowest mean loss. Both descriptive conditions on field "
              "attributions held against all three numeric libraries. The joint criterion failed.")


def read(name, **filters):
    with (DATA/f"{name}.csv").open(encoding="utf-8", newline="") as src:
        return [v for v in csv.DictReader(src) if all(v[k] == s for k, s in filters.items())]


def summary(rule="mean"):
    return {r["method"]: r for r in read("summary", rule=rule)}


def paired(rule="mean"):
    return {r["rival"]: r for r in read("paired", rule=rule)}


def number(row, field="loss", digits=6):
    return f"{float(row[field]):.{digits}f}"


pdfmetrics.registerFont(TTFont("Math257", str(Path(matplotlib.get_data_path())/
                                              "fonts/ttf/DejaVuSans.ttf")))


def formula(s):
    p.y -= 14
    text((L+R)/2, p.y, s, 11., "Math257", INK, "mid")
    p.y -= 13


def symbols(s):
    return "".join(f'<font name="Math257">{v}</font>' if v in "τΣ√λ≥≤θ²γΔᵢⱼ−" else v for v in s)


def note(s):
    p.note(symbols(s))


def body(s):
    p.p(symbols(s), 12.5, 17.8, 10)


def end():
    print(f"Page {p.page}, space left {p.y-49:.1f} pt")
    if p.y < 49:
        raise ValueError(f"Page {p.page} overflow")
    line(L, 43, R, 43)
    text(L, 27, "LoomBoost    /    Overlapping field penalties    /    Study 257", 8, "V", MUTED)
    text(R, 27, f"{p.page:02d}   /   09", 8, "VB", TEAL, "right")
    c.showPage()


def overview():
    begin(1, "Binary classification", "LoomBoost\nWhen a split depends on two fields")
    p.p("Can one tree split depend on two categories while sharing the history of "
        "both? We give a split criterion, a sharp sequential guarantee and an exact "
        "attribution algorithm that handles overlapping pairs.",
        12., 17.6, 14, "V", TEAL)
    h("Results on 18 binary tasks")
    s, a = summary(), paired()
    body("The primary comparison averages six early-stopped logits. CatBoost appears "
         "twice to separate the shared numeric representation from its own handling "
         "of categories. All methods use the same observation splits.")
    table(["Method", "Log loss", "AUC", "Brier", "Mass 90", "Stable 3"],
          [[MODELS[m], number(s[m]), *[number(s[m], k, 4) if s[m][k] else "-"
              for k in ("auc", "brier", "mass90", "fixed10")]] for m in CORE],
          [1.65, 1., .9, .88, 1., 1.], ("LoomBoost",), height=21)
    note("Mass 90 is the share of fields needed for 90% of absolute attribution mass. "
         "Stable 3 is the share of queries retaining the signed top three under 10% reference "
         "mass transfers preserving the reference logit. Lower Mass 90 and higher Stable 3 are preferred.")
    h("Paired comparisons")
    table(["Rival", "Mean gap", "Median", "W / T / L", "Sign p", "Holm p"],
          [[MODELS[m], number(a[m], "delta"), number(a[m], "median"),
            " / ".join(a[m][k] for k in ("wins", "ties", "losses")), number(a[m], "p", 5),
            number(a[m], "holm4", 5)] for m in CORE[1:]], [1.53, 1.15, 1.12, 1., .94, .94], height=20)
    note("Gaps subtract the rival’s log loss from LoomBoost’s. W / T / L counts task wins, ties "
         "and losses for LoomBoost. The joint criterion requires a negative mean, at least ten "
         "wins and Holm p at most 0.05 against every rival, plus both descriptive explanation "
         "conditions against each numeric library.")
    h("What the evidence supports")
    body(CONCLUSION)
    end()


def tasks():
    begin(6, "Outcomes", "All tasks and alternative selection rules")
    d = {(r["task"], r["method"]): r for r in read("by_task", rule="mean") + read("native", rule="mean")}
    columns = sorted(t for t, m in d if m == "loom")
    table(["Task", "Loom", "CatBoost", "LightGBM", "XGBoost", "Cat native"],
          [[t, *[number(d[t, m]) for m in CORE]] for t in columns],
          [1.47, 1.1, 1.1, 1.1, 1.1, 1.1], ("amazon",), height=18, fs=8.35)
    note("Log loss on each task, averaged over its three outer folds. Amazon was specified "
         "for a separate sensitivity check because it drove the mean encoding effect "
         "in the preceding study. This subset and preprocessing differ from a leaderboard run.")
    h("The same six configurations under three selection rules")
    table(["Rule", "Loom", "CatBoost", "LightGBM", "XGBoost", "Cat native"],
          [[label, *[number(summary(rule)[m]) for m in CORE]]
           for rule, label in (("mean", "Mean logit"), ("first", "First only"), ("best", "Best valid."))],
          [1.47, 1.1, 1.1, 1.1, 1.1, 1.1], ("Mean logit",), height=19, fs=8.35)
    h("Sensitivity to task selection")
    z = paired()["native"]
    body(f"Against native CatBoost, the mean gap ranges from {number(z, 'low1')} to "
         f"{number(z, 'high1')} after deleting one task. Deleting any two gives a range "
         f"from {number(z, 'low2')} to {number(z, 'high2')}. These are exact extremes "
         "over subsets of the observed tasks. They carry no population coverage guarantee.")
    body("Against XGBoost and LightGBM, LoomBoost retains a lower mean loss after "
         "deleting any two tasks. Against numeric CatBoost, removing Amazon alone "
         "reverses the mean difference. Native CatBoost wins the primary comparison "
         "by mean loss and loses the single-setting comparison.")
    end()


def method():
    begin(2, "Method", "One split, two field histories")
    body("For a particular book, the author and the publisher can each be common "
         "while their combination is rare. A test of joint frequency can detect "
         "that difference. It creates a new question for a regularized tree. "
         "Which original field should pay for using this threshold?")
    h("A common threshold with a separate jump in each parent")
    body("Write G and H for sums of negative logit gradients and positive "
         "curvatures in one parent. Subscript R denotes its right child. Define "
         "q as the right fraction of curvature. A centered jump b moves left "
         "and right logits by -qb and (1 - q)b before the learning rate. Sum "
         "over parents with at least eight rows in each child.")
    formula("q = H_R/H       z = G_R − qG       d = λ + Hq(1 − q)       a² = Σ z²/d")
    body("The best jump vector for given squared magnitude r² = Σ db² has "
         "entries (r/a)z/d for positive a. A zero signal takes zero jump. "
         "To regularize this step let each original field i have a current norm "
         "uᵢ. A single-field feature has weight one. A feature derived from a "
         "pair has weight one half on each source.")
    h("Maximize the gain after charging both sources")
    formula("V = max over r ≥ 0 of  2ar − r² − 2τ Σᵢ (√(uᵢ² + wᵢ r²) − uᵢ)")
    formula("vᵢ = √(uᵢ² + wᵢ r²)       r (1 + τ Σᵢ wᵢ/vᵢ) = a")
    body("The left side of the stationarity equation increases with derivative "
         "at least one. Its root determines both the score and the deployed "
         "jump. Only a winning split changes the norms, replacing each uᵢ by "
         "vᵢ. The cost telescopes across levels and trees. All increments are "
         "accounted for before the learning rate.")
    h("A weak offer can still compete")
    body("Let p count original fields and set τ = 0.2 √(2 log(max(2, p))). "
         "Every field starts at h = 2τ. Then r ≥ 2a/3 by stationarity. Bounding "
         "each norm increment above by wᵢ r²/(2h) gives V ≥ 2a²/3 after "
         "optimization. The guarantees hold for an available candidate. A "
         "different candidate can still win the level.")
    note("The kernel compares the best raw threshold of each column because the "
         "profile is increasing in a for fixed source fields. Fifty bisections "
         "suffice for the reported runs. Columns are binned at up to 128 training bins.")
    h("A pair with two fresh fields")
    body("For a jump of fixed size, the cost on two unused fields exceeds "
         "the cost of charging one unused field by concavity of the square root. "
         "Their ratio approaches √2 for large jumps. Previous use of both "
         "fields can reverse the ordering.")
    end()


def bound():
    begin(3, "Theorem", "The sharp bound survives overlap")
    body("Freeze a list of thresholds, gradients and curvatures. Offer j has "
         "signal aⱼ and nonnegative field weights summing to one. The sequential "
         "algorithm fixes one magnitude rⱼ at a time. Its score S is compared "
         "with the joint maximum J over all nonnegative magnitudes on that same "
         "list. Earlier changes cannot trigger new split searches in this comparison.")
    formula("J = maxₜ  Σⱼ (2aⱼ tⱼ − tⱼ²) − 2τ Σᵢ (√(h² + Σⱼ wᵢⱼ tⱼ²) − h)")
    h("Theorem    /    Arbitrary overlap and normalized weights")
    body("At h = 2τ the largest universal factor γ in S ≥ γJ lies strictly "
         "between 0.9903472644261834100 and 0.9903472644261834101. "
         "Even a connected cycle of two-field offers attains this ratio in the limit.")
    h("Proof by field copies")
    body("After the sequential run, let vᵢⱼ be the norm immediately after offer "
         "j for field i. Attach one virtual magnitude and one virtual input to "
         "every nonzero incidence. The following choice uses the actual solution.")
    formula("bᵢⱼ = √wᵢⱼ rⱼ       cᵢⱼ = bᵢⱼ (1 + τ/vᵢⱼ)       Σᵢ √wᵢⱼ cᵢⱼ = aⱼ")
    body("The last identity follows from stationarity. A separate sequential "
         "run on each field’s virtual inputs reproduces exactly these magnitudes. "
         "Now keep the virtual inputs fixed. For any proposed joint solution t, "
         "tie the copies to √wᵢⱼ times tⱼ. The linear terms agree by the last "
         "identity, the quadratic terms by weight normalization and the penalties "
         "by construction. Thus the original objective is the restriction of "
         "the independent field objectives to this subspace.")
    formula("S = Σᵢ Sᵢ       J ≤ Σᵢ Jᵢ       S ≥ γ Σᵢ Jᵢ ≥ γ J")
    body("The final inequality uses the sharp single-field theorem of study 256. "
         "The reduction matters because splitting the raw input in proportion "
         "to the square roots of the weights alone generally fails to reproduce "
         "the sequential trajectory.")
    note("If D is the Euclidean distance of the independent joint maximizer to the tied "
         "subspace, the negative squared norm and convexity of the penalty give the "
         "stronger upper bound J ≤ Σᵢ Jᵢ − D². The joint and sequential scores refer "
         "only to the frozen quadratic problems.")
    h("An independent numerical comparison")
    a = trace.verify()
    body(f"Direct joint refits on {a['paths']} primary trajectories give a minimum "
         f"path ratio of {100*a['min_ratio']:.4f}%. Of {a['levels']:,} selected levels, "
         f"{a['uses']:,} used pairs. On the {a['paired_paths']} trajectories with "
         f"such levels, the ratio of summed scores is {100*a['paired_ratio']:.5f}%. "
         f"The projection correction closes {100*a['distance']/(a['relaxed']-a['joint']):.2f}% "
         "of the gap between the relaxed upper bound and the joint score in aggregate.")
    end()


def cycle():
    begin(4, "Sharpness", "A worst case with three overlapping pairs")
    body("Let M denote total raw gain. Write E(m) for the least sequential "
         "single-field score at mass m, allowing limits of finite lists. With "
         "x at least h, the single-field result gives the following parametrization.")
    formula("B(x) = x² − h² + 4τ(x − h) + 2τ² log(x/h)       E(B(x)) = x² − h² + 2τ(x − h)")
    body("E is convex and increasing. The total virtual mass is M plus the "
         "nonnegative sum of squared magnitudes times τ² times the weighted "
         "variance of inverse updated norms. Jensen’s inequality across p "
         "fields therefore gives S ≥ p E(M/p).")
    h("Repeated equal offers approach the bound")
    body("On three fields, cycle through AB, BC and CA. Split the raw mass "
         "equally among 3k offers. The joint optimum has uniform magnitudes "
         "by stationarity and strict concavity. Every field then has the same "
         "final norm. The joint gain equals three times the optimum on one "
         "field at a third of the mass.")
    r = proof.check()
    table(["Cycles", "Offers", "Sequential / joint", "Relative gap (%)"],
          [[f"{k:,}", f"{3*k:,}", f"{v:.10f}", f"{100*(1-v):.6f}"]
           for k, v in zip(r["triangle_blocks"], r["triangle_ratios"])],
          [1., 1., 1.6, 1.5], height=20)
    note("Each field has normalized mass M/(3τ²) near 54.60598757, the minimizer "
         "in the single-field theorem. The limiting relative gap is approximately 0.965274%.")
    body("Within each block, the change in each squared norm is bounded "
         "by the mass of that block. Because every field has equal total "
         "weight per block, a Lipschitz bound on the update makes the spread "
         "between fields vanish as k grows. Each virtual mass tends to M/3 "
         "with vanishing step size. The sum tends to 3E(M/3). The full proof "
         "also covers longer balanced cycles.")
    h("Limits of the result")
    body("This extremal sequence concerns competing ways to set the magnitudes "
         "of a fixed list. In a training run each new split can change future "
         "derivatives, parents and candidate scores. The result gives no bound "
         "on how training or test risk changes after retraining.")
    end()


def design():
    begin(5, "Design", "When to add categorical information")
    body("The shared input uses training-only dictionaries. Small categories are "
         "already represented by binary indicators. Scalar categorical fields with "
         "at least three keys receive additional columns. Up to the smaller of 64 "
         "and the integer square root of the training size we use indicators. "
         "Larger vocabularies receive a log count and smoothed log odds relative "
         "to the class prior. The odds use the other four folds of whole profiles, "
         "with prior strength ten and half a count per class for the prior.")
    h("Two columns per selected pair")
    body("Consider two scalar categorical fields, at least one with three or more "
         "keys. The joint vocabulary must be larger than either vocabulary and "
         "the size threshold above. Rank pairs by the number of cells appearing "
         "in at least two distinct training profiles. Retain up to 18 with positive "
         "counts. The screen only sees training features.")
    formula("Support = log(1 + c)       Contrast = log(1 + c) − log(1 + ab/max(1,n))")
    body("For the current pair, c counts joint matches, a and b count the two "
         "marginal matches, and n is the population size. All these counts exclude "
         "the entire current profile on training rows. Prediction uses full training "
         "tables. If two known categories never occurred together, support is zero "
         "and the contrast is negative. An unseen constituent gives two zeros.")
    h("Benchmark and controls")
    body("Use the fourth official three-fold repeat of 18 binary TabArena tasks "
         "previously explored in this project. Whole profiles are assigned to "
         "validation, targeting 20% of the remaining rows. Feature collisions "
         "with test profiles are removed from fitting and validation. Analysis "
         "averages natural log loss over rows, then folds, then tasks.")
    body("Use six early-stopped configurations per method, up to 1,536 rounds "
         "with patience 50. The proposed family uses a different seed per path. "
         "At each level, sample 80% of original fields rounded up. Both parents "
         "must be sampled for a pair to enter. The controls retain the same "
         "sampling masks. The native CatBoost comparison covers quality only.")
    note("The paired sign test drops gaps within 1e-12 of zero, assumes independent fair "
         "signs under the null and addresses the direction of effects. Holm correction "
         "covers the four library comparisons. The protocol is locally hashed without "
         "an external timestamp. Configuration counts are equal, CPU budgets can differ.")
    table(["LoomBoost setting", "1", "2", "3", "4", "5", "6"],
          [["Maximum depth", 8, 8, 6, 4, 6, 3], ["Learning rate", ".05", ".09", ".12", ".07", ".07", ".10"],
           ["Ridge on jumps", 6, 2, 2, 6, 3, 1]], [2., 1, 1, 1, 1, 1, 1], height=20)
    end()


def effects():
    begin(7, "Ablations", "Do the pairs and their shared cost help?")
    s = summary()
    table(["Method", "Pair information", "Penalty", "Log loss", "Mass 90", "Stable 3"],
          [[MODELS[m], feat, cost, number(s[m]), number(s[m], "mass90", 4), number(s[m], "fixed10", 4)]
           for m, feat, cost in (("loom", "Counts", "Shared"), ("solo", "None", "Shared"),
                                 ("detached", "Counts", "Separate"), ("flat", "Counts", "Zero"),
                                 ("targets", "Counts + odds", "Shared"), ("offset", "None", "Shared"))],
          [1.32, 1.53, 1., 1.14, 1., 1.], ("LoomBoost",), height=20)
    note("Solo removes pairs. Detached assigns each pair its own independent penalty history. "
         "Flat removes all field charges. Targets adds out-of-fold log odds for pairs. "
         "OffsetBoost uses the previous study’s single-field representation with this "
         "study’s seeds. Each comparison uses the mean of six logits.")
    h("Where the pair screen was active")
    active = [r for r in read("mechanism") if int(r["pairs_max"])]
    table(["Task", "Pairs", "Use (%)", "vs Solo", "vs Detached", "vs Offset"],
          [[r["task"], r["pairs_max"], f'{100*int(r["uses"])/int(r["levels"]):.1f}',
            *[number(r, "loss_loom_"+k) for k in ("solo", "detached", "offset")]] for r in active],
          [1.42, .72, .87, 1.03, 1.2, 1.04], ("amazon",), height=19, fs=8.3)
    note("Pairs is the largest count in the three folds. Use is the percentage of accepted "
         "LoomBoost levels actually using a pair. Gaps subtract the control’s loss. "
         "Negative values favor LoomBoost.")
    group = {(r["cohort"], r["contrast"]): r for r in read("sensitivity")}
    def gap(cohort, rival):
        return number(group[cohort, "loss_loom_"+rival], "delta")
    body(f"Across the {len(active)} tasks, the mean gap to Solo is {gap('pairs', 'solo')} "
         f"and the gap to Detached is {gap('pairs', 'detached')}. Without Amazon, these "
         f"gaps are {gap('pairs_ex_amazon', 'solo')} and {gap('pairs_ex_amazon', 'detached')}. "
         "The remaining tasks have identical complete evaluation records for these "
         "three variants, apart from the method label.")
    h("Adapting the single-field representation")
    body(f"Seven tasks gain extra columns. Relative to OffsetBoost, the mean gap "
         f"on these seven is {gap('eligible', 'offset')}. Excluding Amazon gives "
         f"{gap('eligible_ex_amazon', 'offset')}. This comparison includes both "
         "changes to single-field features and the availability of pairs.")
    h("Two sources with opposing changes")
    body("On Amazon, LoomBoost improves on Solo by 0.008700. The additional "
         "pair log odds in Targets reduce loss further to 0.145500, below native "
         "CatBoost at 0.147071. On Churn, the pairs raise loss by 0.005685 relative "
         "to Solo. Targets is a secondary control. The primary method remains "
         "the one specified before evaluation.")
    end()


def interpretation():
    begin(8, "Interpretation", "Why two endpoint predictions can mislead")
    body("For a query and a reference, a coalition selects entire original fields "
         "from the query and takes the rest from the reference. Its value is the "
         "predicted logit of the hybrid. When a split uses a two-field lookup, the "
         "two endpoints alone cannot determine this game.")
    h("Example    /    A unit leaf increment when a pair has count above five")
    table(["Source of A", "Source of B", "Pair count", "Leaf logit"],
          [["Reference", "Reference", 2, 0], ["Query", "Reference", 9, 1],
           ["Reference", "Query", 1, 0], ["Query", "Query", 2, 0]],
          [1.4, 1.4, 1., 1.], height=20)
    body("Both endpoints predict zero. When A enters before B its marginal "
         "contribution is one, otherwise it is zero. B has marginal contribution "
         "minus one when entering second. The Shapley values are therefore "
         "+0.5 for A and -0.5 for B. Treating the pair as a single column would "
         "miss both effects.")
    h("Exact traversal")
    body("Evaluate every pair threshold on all four combinations. When a field "
         "is assigned, keep that assignment for all its occurrences along the "
         "path. A leaf region requiring k query fields and d - k reference fields "
         "represents a Boolean conjunction. Its marginal weights for required "
         "query and required reference fields follow from random permutation order.")
    formula("Positive weight = (k−1)! (d−k)! / d!      Negative weight = −k! (d−k−1)! / d!")
    note("Use each expression only for a field of the corresponding type. Unbound fields "
         "receive zero in this term. Summing over the disjoint regions, trees and paths "
         "gives the exact fixed-reference game. The number of regions per query-tree "
         "can grow as four to the power of the depth.")
    h("Sensitivity to reference changes")
    s = summary()
    table(["Method", "Mass 90", "Fixed base", "Free base", "Trees"],
          [[MODELS[m], *[number(s[m], k, 4) for k in ("mass90", "fixed10", "free10")],
            number(s[m], "trees", 1)] for m in CORE[:4]], [1.55, 1., 1.12, 1.12, 1.], ("LoomBoost",), height=18)
    note("For 32 queries per fold, move up to 10% weight from four equally weighted "
         "training references to four reserve rows, with all weights capped at one quarter. "
         "We require preservation of the signed top three, allowing reordering. The fixed "
         "case also preserves the model’s reference logit. Trees counts all six models.")
    end()


def sources():
    begin(9, "Discussion", "What remains open")
    h("Relation to earlier work")
    body("OpenFE already constructs frequencies of combined features. CatBoost "
         "uses categorical combinations and ordered statistics. The contrast in "
         "this work is a smoothed pointwise comparison against independence. "
         "Overlapping group penalties and tree attribution algorithms also have "
         "direct precedents. The narrower question here is how to fit one jump "
         "against multiple field histories and bound the cost of committing to it.")
    h("Which results can travel")
    body("The mathematical result applies to any fixed list with normalized "
         "nonnegative weights. The empirical comparison covers a much narrower "
         "setting. Only five familiar tasks actually use two-field features. "
         "Their results cannot establish behavior across new industries, more "
         "diverse vocabularies, regression or multiclass targets.")
    body("Attribution mass and reference stability measure properties of a game. "
         "A counterfactual combination can be absent from the population. Stability "
         "under reference changes gives no guarantee under retraining. Human "
         "comprehension and causal effects were outside the protocol.")
    h("Reproduction")
    body("We logged 2,916 validation trajectories, checked the full curves during "
         "refitting and repeated the evaluation from scratch. A separate native "
         "CatBoost series refitted 324 models and repeated predictions after "
         "reloading them. The 324 primary refits for the joint solver require "
         "training and validation rows only. An offline verifier reconstructs "
         "the joint optimum from raw gain totals by field support.")
    note("The release includes aggregate logs and code. Run python -BS research/loom257/verify.py "
         "with Python 3.13 for an offline audit. Full refitting requires the pinned inputs "
         "and numerical environment. The literature comparison is targeted and priority is open.")
    h("Selected sources and supporting material")
    for label, url in [
        ("Zhang et al. (2023). OpenFE and combined frequencies.",
         "https://proceedings.mlr.press/v202/zhang23ay/zhang23ay.pdf#page=20"),
        ("Church and Hanks (1990). Word association and mutual information.",
         "https://aclanthology.org/J90-1003/"),
        ("Prokhorenkova et al. (2018). CatBoost and ordered target statistics.",
         "https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf"),
        ("Jenatton, Audibert and Bach (2011). Structured variable selection.",
         "https://jmlr.org/papers/v12/jenatton11b.html"),
        ("Laberge and Pequignot (2022). Interventional TreeSHAP.",
         "https://arxiv.org/abs/2209.15123"),
        ("Erickson et al. (2025). TabArena and its evaluation protocol.", "https://arxiv.org/abs/2506.16791"),
        ("BoostPaths 256. Single-field envelope and sharp constant.",
         "https://github.com/AdamCage/BoostPaths/tree/v0.86.0/research/offset256"),
        ("BoostPaths 257. Proofs, protocol and reproduction.",
         "https://github.com/AdamCage/BoostPaths/tree/v0.87.0/research/loom257")]:
        p.p(f'<link href="{url}" color="#00685D">{label}</link>', 9.35, 12.6, 4, "V")
    end()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    c.setTitle("LoomBoost. When a split depends on two fields")
    c.setSubject("Overlapping jump penalties, categorical support and exact Shapley values")
    for page in (overview, method, bound, cycle, design, tasks, effects, interpretation, sources):
        page()
    c.save()
    content = p.stream.getvalue()
    if args.build:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(content)
    if OUT.read_bytes() != content:
        raise ValueError("PDF mismatch")
