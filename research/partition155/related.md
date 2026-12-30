# 155. PartitionTableBoost in relation to earlier work

**The strongest research question concerns how to select and scale a refinement of a shared grid.** Boosted decision tables, multiway splits, tensor-product histograms and out-of-sample split selection all have direct precedents. The narrower candidate contribution is to score a whole level by transferring parent-centred Newton updates in both directions between two subsamples, then use the fitted scalar to shrink a full-data update. The references below establish the overlap. This focused review cannot establish priority for the combination.

## What the implementation fits

[PartitionTableBoost](../../src/boostpaths/partition_table.py) fits a weighted sum of six logistic boosting paths. Each path fixes its [empirical bin boundaries](../../src/boostpaths/contrast_kernel.py) before growing tables. A level adds the same column to every current cell. At the root, some paths also allow two columns at once. The result is a Cartesian product of bins with a real value for every cell. Each column occurs at most once per table. Current path settings permit two to four columns and the default cap is 4,096 cells, including empty cells.

The search draws up to 32 nonconstant columns per table. Root pairs come from the first 12 of these in random order, at most 66 pairs. A joint root can therefore model a signal that has no marginal effect, provided the pair is proposed and fits the cell budget. A pair with a strong main effect can also win. The code never requires a joint candidate to improve upon the sum of its separately fitted main effects.

### Comparisons that matter for novelty

| Earlier work | Substantial overlap | Distinction in this implementation |
|---|---|---|
| [Frank and Witten, *Selecting Multiway Splits in Decision Trees*, 1996](https://researchcommons.waikato.ac.nz/entities/publication/92a9085f-782e-419a-8947-bf94d7756943) and [Hatano, *A Simple Boosting Algorithm Using Multi-Way Branching Decision Trees*, 2004](https://link.springer.com/article/10.1007/s00224-003-1064-z) | Numeric multiway branching and boosting with multiway tests have long histories. Frank and Witten study choosing the number of intervals. Hatano analyses construction of a multiway tree using multiclass weak hypotheses. | The arity follows predetermined bins. One global refinement updates all parents in a table. Hatano's weak-learning guarantees do not transfer to this stagewise logistic fit. |
| [Lou and Obukhov, *BDT*, KDD 2017, §§1–3](https://yinlou.github.io/papers/lou-kdd17.pdf) | The closest representation. Their gradient-boosted decision table indexes a real-valued array by shared Boolean tests and has an equivalent oblivious tree. Their work includes greedy growth and backfitting of tests. | A column here contributes all its bin levels in one step. The address uses mixed radices. Growth retains previous columns and adds shrunk changes to inherited parent values. A Boolean table can encode the same function using additional tests, often with many unreachable addresses. This is a distinction in search and representation cost. |
| [Prokhorenkova et al., *CatBoost*, NeurIPS 2018, §4](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf) | Symmetric trees share a split across a level. Ordered boosting uses permutations to address prediction shift. | Here permutations choose rows for a local transfer score. Residuals come from the current fit on the training sample. The algorithm does not construct prefix-specific predictors or ordered target statistics. |
| [Lou et al., *Accurate Intelligible Models with Pairwise Interactions*, KDD 2013, §§3–4](https://www.cs.cornell.edu/~yinlou/papers/lou-kdd13.pdf) and the [InterpretML EBM implementation](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) | GA²M ranks interactions with FAST after fitting main effects. EBM accumulates binned term scores. Modern EBM accepts explicit higher-order terms and supports greedy updates. | Here a fresh random subset of columns competes at each boosting iteration. A pair can enter at the first level alongside singles. Subsequent levels can add further columns. The mere ability to represent third- or fourth-order terms is insufficient to distinguish this method from modern EBM. |
| [Wick, Kerzel and Feindt, *Cyclic Boosting*, §3](https://arxiv.org/pdf/2002.03425) and [Cai et al., *Boosted Histogram Transform for Regression*, ICML 2020](https://proceedings.mlr.press/v119/cai20a.html) | Cyclic Boosting already updates binned effects, including combinations of features. Boosted histogram transforms combine piecewise-constant learners on transformed grids. | The present search grows selected low-order products on the original axes. Cyclic Boosting revisits specified terms. Cai et al. randomise grid geometry with rotations, scaling and translation. Their regression rates do not establish rates for this classifier. |
| [Wood, *Low-Rank Scale-Invariant Tensor Product Smooths*, 2006](https://doi.org/10.1111/j.1541-0420.2006.00574.x) ([abstract](https://pubmed.ncbi.nlm.nih.gov/17156276/)) and [Schmid and Hothorn, *Boosting Additive Models Using Component-Wise P-Splines*, 2008](https://doi.org/10.1016/j.csda.2008.09.009) | A bin indicator is a degree-zero spline basis function up to the convention at a knot. Products of such indicators span the whole table. Tensor products and component-wise spline boosting are established constructions. | Wood uses marginal smoothness penalties. This code penalises the magnitude of child updates, with no penalty on differences between adjacent bins. It imposes no continuity, monotonicity or low-rank tensor factorisation. Once the bins are fixed, the update formula is insensitive to their order. |

## Where the score differs

The local logistic quadratic and ridge denominator are standard in [Chen and Guestrin, *XGBoost*, KDD 2016, §2](https://arxiv.org/pdf/1603.02754). For a child $j$, let $g_j$ sum $y-p$ and $h_j$ sum the floored logistic curvatures. In each parent, `_detail` solves

$$
\max_d \sum_j \left(g_j d_j-\tfrac12(h_j+\lambda)d_j^2\right)
\quad\text{subject to}\quad \sum_j h_j d_j=0.
$$

Thus $d_j=(g_j-\mu h_j)/(h_j+\lambda)$, with $\mu=\sum_j h_jg_j/(h_j+\lambda)\big/\sum_j h_j^2/(h_j+\lambda)$ when the parent has positive mass. Empty children receive zero increment, so they inherit the parent value. The constraint preserves the curvature-weighted parent mean at this stage. Final clipping to $[-4,4]$ before the path learning rate can break that identity.

For each sampled half, fit these increments with half the ridge penalty. Transfer to the other half and subtract the receiving parent's curvature-weighted mean from the transferred vector. Call each resulting entry $v_j$. Sum over both directions, parents and children to obtain

$$
A=\sum_j g_j v_j,\qquad E=\sum_j h_jv_j^2,\qquad
s=\operatorname{clip}_{[0,1]}\!\left(\frac{A}{1+E}\right),\qquad
Q=sA-\tfrac12s^2(1+E).
$$

This is the maximum of a penalised scalar quadratic over the unit interval. The unit term is an extra penalty on scale. The best positive $Q$ chooses a refinement, and its single $s$ scales a new constrained fit on all training rows with the full ridge penalty. The score is a surrogate. Refitting, clipping and the path learning rate all separate it from the eventual change in test log loss.

### Cross-validation, honesty and bias

* [Sabato and Shalev-Shwartz, JMLR 2008](https://www.jmlr.org/papers/v9/sabato08a.html) address categorical feature ranking through estimated generalisation performance. [Painsky and Rosset, ALOOF](https://arxiv.org/abs/1512.03444) use leave-one-out variable selection in trees. [Adler and Painsky, CVB, §3](https://www.mdpi.com/1099-4300/24/5/687) carry cross-validated feature selection into boosted trees. The unit scored here is a shared multiway refinement across parents, and the score produces a reusable scale as well as a ranking.
* [Zhang, Zhang and Li, UnbiasedGBM, IJCAI 2023, §§5.1–5.2](https://www.ijcai.org/proceedings/2023/0515.pdf) separate threshold search, feature choice and a further gain check. Their zero-expectation result under a null depends on a specific validation estimator. Here the same two halves determine the scale and the winning candidate. Previous boosting rounds and already selected columns also depend on these observations.
* [Athey and Imbens, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4941430/) ([author version](https://arxiv.org/abs/1504.01132)) define honest estimation by separating partition construction from estimation within leaves. Here all training rows contribute to the final fit of a chosen partition. The two halves are random row samples within a round, without group or temporal separation. Only the candidate increments are transferred across halves.

**A null counterexample.** Fix the current logit at zero and one binary root candidate with two observations in each bin in each half. Let all eight labels be independent fair coin flips. In each half take the number of positive labels in the first bin minus that in the second, giving contrasts $a,b$. Each bin has curvature $1/2$, so the fitted increments in the first half are $\pm a/(1+\lambda)$, with analogous values for $b$. Thus

$$
A=\frac{2ab}{1+\lambda},\qquad E=\frac{a^2+b^2}{(1+\lambda)^2}.
$$

The raw alignment has mean zero. The optimised score $Q$ is positive whenever both contrasts have the same nonzero sign and zero otherwise. Of 16 label assignments per half, five give each sign and six give zero. Hence $\Pr(Q>0)=2(5/16)^2=50/256$. Enumerating all 256 assignments for $\lambda=4$ gives $\mathbb E[Q]=5749/172800$, about 0.03327. This rules out claiming zero expected gain under the null even before comparing candidates. The calculation conditions on a fixed grid, half assignment and logit. It does not estimate the overfitting of a trained ensemble.

## Interpretation and experiments needed for a paper

Parent centring removes one weighted level in each parent. A two-column root only has one such constraint. Its table may contain both main effects and interactions. [Lengerich et al., AISTATS 2020](https://proceedings.mlr.press/v108/lengerich20a.html) address the stronger identifiability problem through functional ANOVA purification. The code's grouped coalition enumeration implements a fixed-reference logit game of the kind discussed by [Sundararajan and Najmi, ICML 2020](https://proceedings.mlr.press/v119/sundararajan20b.html). With at most four distinct groups per table, at most 16 coalition values per row and table suffice. Exact additivity for that game does not establish a unique global decomposition or human comprehensibility. The default reference is a column mean, which can be invalid for one-hot fields. Grouping affects explanations only.

1. **Separate selection from shrinkage.** Compare pooled ranking, transferred ranking with scale fixed at one for refitting, and transferred ranking with fitted scale. Hold bins, candidate draws, cell budgets and path settings fixed. The supplied pooled option changes both ranking and scaling.
2. **Measure the representation trade-off.** Compare against binary oblivious tables, an EBM with automatic pairs and an EBM with specified higher-order terms. Report allocated and occupied cells, CPU and prediction cost. A four-column table with 16 bins per column would require 65,536 cells, so the default cap excludes it. The nominal order can greatly exceed the effective order.
3. **Test selection under noise.** Vary cardinality, duplicate groups and the number of candidate pairs. Measure selected arities, held-out gains and calibration. The default mixture uses cross scoring on five of six paths, and permits root pairs on three. The single-column search can still produce interactions at later levels. [Validation-based path weighting](../../src/boostpaths/pathcontrast.py) changes the mixture after each ablation. Report matched individual paths alongside the final ensemble.
