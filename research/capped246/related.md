# RelayBoost and the role of the first two-field decision

The [study plan](plan.md) asks whether validation data can distinguish the predictive value of **entering a branch through a two-field test** from that of the **remaining decisions inside that branch**. The most defensible contribution is the particular way RelayBoost shares parameters across nodes, trees and paths. Several parts of this construction have close precedents, including the boundary itself and the ability to write a correction back into the leaves.

## A boundary defined by the fitted representation

For each route in each selected Flat tree, let \(s_\ell\) be its leaf score, including the learning rate. Let \(p\) be the first node using an explicit two-field predicate and \(q\) its chosen child. The [implementation](../../src/boostpaths/capped_paths/model.py) partitions the score into

\[
 (U,V,W)=(s_p,\ s_q-s_p,\ s_\ell-s_q).
\]

The first term includes the root score. The last includes *every* subsequent jump, even at ordinary univariate tests. A route without a pair contributes \((s_\ell,0,0)\). Below, the same letters denote sums over trees. This partition uses stored node values from [study 245](../angle245/theory.md). Within-tree centering under fitting weights gives no general orthogonality of the three ensemble columns on validation rows.

[Ishwaran (2007), Definition 2 and Lemma 1, pp. 522–524](https://projecteuclid.org/journals/electronic-journal-of-statistics/volume-1/issue-none/Variable-importance-in-binary-regression-trees-and-forests/10.1214/07-EJS039.pdf#page=4) already isolates disjoint maximal subtrees rooted at the first split on a given variable. His importance measure randomizes routing from that point onward, including later splits on other variables. [Ishwaran et al. (2010), Fig. 1](https://ishwaran.org/papers/IKGML.JASA.2010.pdf#page=3) also use the nesting of maximal subtrees to study potential interactions. [Hornung and Boulesteix, Interaction Forests, §§3.2.4 and 3.3, Fig. 1](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=9) consider bivariate corner and diagonal splits and use randomized routing at selected split types to assess importance. RelayBoost marks maximal subtrees by predicate type, preserves routing, and estimates separate multipliers for entry and continuation. Within this project, [study 220](../220.md) previously distinguished retaining a particular regime split from retaining its descendants by collapsing subtrees in a post hoc experiment.

**The distinction depends on the representation.** A single XOR predicate and a depth-two tree of univariate tests can encode identical logits. Only the former has a nonzero entry increment when its child scores differ from the parent. Conversely a two-field corner test can carry main effects. Thus \(V\) and \(W\) do not identify pure interaction effects or their causal contribution. [Lengerich et al. (2020), §1.1](https://proceedings.mlr.press/v108/lengerich20a/lengerich20a.pdf#page=1) illustrate the related ambiguity in separating main and interaction terms for Boolean functions.

## Validation fitting and the closest algebraic antecedent

With training prior logit \(b\) and frozen score \(f=b+U+V+W\), the corrected logit is

\[
 f_\theta=f+a+c(f-b)+dV+eW.
\]

The fit minimizes summed validation logistic loss plus \((16a^2+16c^2+64d^2+64e^2)/2\). The positive ridge gives a unique optimum even with redundant columns. Setting \(d=e=0\) gives the global affine control. [Niculescu-Mizil and Caruana (2005), Eqs. (1)–(2)](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf#page=2) studied fitting a sigmoid to classifier scores on held-out data, including boosted trees. [Leathart et al. (2017), §4](https://proceedings.mlr.press/v77/leathart17a/leathart17a.pdf#page=5) fit local logistic calibration maps in a learned partition of covariate space. RelayBoost can separate equal raw scores and reorder examples. A reduction in log loss alone cannot distinguish improved reliability from improved discrimination, as clarified by [Dimitriadis, Gneiting and Jordan, §5](https://arxiv.org/pdf/2008.03033#page=9).

The design also fits the tradition of linear models on tree-derived features. [Friedman and Popescu (2008), §3.1, Fig. 1](https://arxiv.org/pdf/0811.1679#page=6) extract root-to-node rules. [He et al. (2014), Fig. 1](https://quinonero.net/Publications/predicting-clicks-facebook.pdf#page=3) encode reached boosted-tree leaves for a linear classifier. RelayBoost compresses those feature spaces by fixing the relative jump sizes within each of three groups. [Agarwal et al. (2022), Eq. (1)](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=3) already shrink parent-to-child differences and rewrite leaves while preserving tree topology. Their factors depend on parent sample counts.

The closest precedent for compilation is [Devos et al. (2025), LOP](https://proceedings.mlr.press/v267/devos25a.html). At an active tree level they fit an affine transformation of every leaf below each active node, with an absolute-value penalty on the slope enabling pruning [§3.1, Eqs. (1)–(2)](https://lirias.kuleuven.be/retrieve/1106074d-0df5-4041-8bf0-0ace672f2d7f#page=3). Indeed, substituting the three increments above gives RelayBoost's compiled leaf

\[
 \widetilde s_\ell=(1+c+e)s_\ell+(d-e)s_q-ds_p .
\]

This is an affine subtree transformation on a cut at varying depths. All such subtrees share a slope and their offsets are constrained by two stored node scores and shared coefficients. Routes without a pair use \((1+c)s_\ell\). The ensemble bias becomes \(b+a\) once. Compilation follows algebraically for every input in real arithmetic. It adds no decision at inference, although the estimator retains the original model for inspection.

## Exact explanations and tests of the mechanism

For the same field groups and fixed reference game, linearity gives

\[
 \phi(f_\theta)=(1+c)\phi(f)+d\phi(V)+e\phi(W).
\]

The base value is evaluated separately on the corrected model. [Laberge and Pequignot (2022), §4, Eqs. (16)–(18)](https://arxiv.org/pdf/2209.15123#page=9) use linearity across trees and paths for input-reference Shapley values. Here pointwise equality includes all hybrid inputs, so the existing [two-field path evaluator](../../src/boostpaths/canopy_paths/explain.py) applies directly. Exactness concerns the corrected logit. Signs and ranks may change. The [objective-gap certificate](certificate.md) addresses fixed-path changes in calibration parameters, distinct from varying the background in [study 244](../horizon244/audit.md).

The decisive comparison freezes the same raw winner for global and Relay corrections. Validation already selected length and configuration, so the calibration sample is reused. Further controls should test \(d=e\) to pool entry and continuation, omit each in turn, and give the same number of coefficients to a depth-based boundary or a boundary matched for training mass and depth. A separate calibration split would test sensitivity to selection reuse.

## What the CPU comparison establishes

[Gijsbers et al., AMLB, p. 13](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf#page=13) specify time and core budgets. [Erickson et al., TabArena, Figs. 5–6](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf#page=8) examine tuning time and validation strategy. In [246](search.py) the common task cap is the largest cost of completing three trials across eleven procedures, using the larger of two cumulative single-thread CPU measurements per prefix. Each procedure receives its longest affordable complete prefix of twelve. Updating the raw incumbent incurs the applicable correction cost, including Relay decomposition and compilation. Test prediction and explanations are timed outside search. This retrospective cap permits different raw winners and unused budgets. The primary comparison concerns uncorrected Flat against three libraries on eleven tasks. RelayBoost is secondary. Its fixed-winner contrast isolates the correction more directly than the budgeted comparison.
