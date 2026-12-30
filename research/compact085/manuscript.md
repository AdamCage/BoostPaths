# Can heterogeneous boosting retain exact local explanations?

*Working manuscript. Binary classification on finite numerical matrices. [Algorithms and derivations](method.md) · [Threshold recovery proof](../recovery091/theory.md) · [Related work](related.md) · [Replication](reproduce.md)*

## Abstract

A nonlinear correction in a boosted model can use the current margin as an input. This expands its effective support to include earlier trees and complicates exact attribution. We study CompactBoost, which uses the current margin to *learn* low-dimensional corrections and excludes it from their evaluation at inference. The logit is a sum of oblivious trees, sparse projections, smooth quadratic contrasts and threshold products. For a fixed reference row, grouped Shapley values require at most 16 coalition evaluations per nonlinear correction and 256 per tree in the six-path version. Under independence, known support, balanced initialization and a correct threshold-product model, a single population coordinate sweep identifies the true cuts. Dependence can produce a strict suboptimal coordinate maximum.

On a locally registered panel of 30 additional binary tasks, the two-path model attained mean log loss 0.38187. Its adjusted interval excluded zero against LightGBM alone among three libraries. A subsequent six-configuration sensitivity analysis yielded losses of 0.38117 for CompactBoost, 0.38746 for CatBoost, 0.38616 for LightGBM and 0.38718 for XGBoost. The exploratory paired intervals favored CompactBoost in all three comparisons. This pattern reversed on average across four larger cohorts from the same sources. Exact local computation also coexisted with uncertain stability under refitting. Four of nine matched explanation checks met the working non-inferiority margin.

## 1. Research question

The contribution of a tree to a boosted logit can be evaluated independently of the earlier prediction given a fixed trained ensemble. A neuron of the form $\tanh(a^\top z + b F_{t-1})$ has a different property. Replacing a single group of columns can alter its entire input through the prefix $F_{t-1}$. On one earlier task, a fast secant allocation disagreed with a common permutation estimate by more than 150% in relative absolute error despite summing to the logit difference [079](../079.md). Replaying the prefix on counterfactual inputs improves this diagnostic [081](../081.md).

We ask how much prediction quality is available if *each additional nonlinear term* has bounded support. Three questions are empirically distinct. Does a heterogeneous update improve the prediction of an otherwise comparable tree booster? Does the final ensemble beat established software under a fixed training procedure? Can the explanation be computed accurately, and do its leading features recur under refitting?

[MBoost](https://ijcai.org/proceedings/2007/0185.pdf) compares different learners on a fraction of each boosting sample. [SnapBoost](https://proceedings.neurips.cc/paper/2020/hash/7fd3b80fb1884e2927df46a7139bb8bf-Abstract.html) studies heterogeneous Newton boosting. [Kégl and Busa-Fekete](https://icml.cc/Conferences/2009/papers/231.pdf) already optimize products of simple classifiers iteratively. [Hu and Wang](https://arxiv.org/abs/2309.02417) study efficient SHAP computation using additive structure. Our experiments evaluate a particular combination of support restrictions, comparison to a proposed tree, and selective re-use of rows. These precedents limit any claim of priority for the ingredients.

## 2. Estimator

Each trajectory starts at a smoothed prevalence logit. On a round, construct a symmetric histogram tree on 70% of a random sample of at most 16,384 rows. On search rounds construct alternative functions on the same rows. The ridge projection adds up to four coordinates by the exact incremental objective after refitting the previous coordinates. It also supplies a normalized tanh neuron. A second smooth function compares squared projections along the extreme eigenvectors of a restricted off-diagonal residual cross-moment matrix. Separately, screen up to 96 sign products per order, from two through four, on at most 768 proposal rows. Keep the highest ranked group of each order, refine its cuts on the entire construction subset and retain the original candidate as well.

Let $F$ denote the current margin, $u=0.07T$ the proposed tree increment at the default learning rate, and $v_j=0.35H_j$ a candidate correction. On the other rows in the batch, set $b=F+u$ and choose $d=-su+tv_j$ with $(s,t)\in[0,1]^2$ to maximize

$$
 (y-\sigma(b))^\top d-\tfrac12\sum_i q_i d_i^2-\gamma_\ell\sqrt{\sum_i q_i d_i^2},
 \quad q_i=\frac{\tanh(b_i/2)}{2b_i},\quad q_i(0)=1/4 .
$$

The objective is a lower bound on the decrease of summed empirical log loss relative to $b$ on these rows. The origin remains feasible. The [solver](../fast076/method.md) uses an interior solution and four one-dimensional boundary problems. The penalty starts at 0.5 and increases by $2.2\ell/(\ell+15)$ on the default hybrid path. Search is intermittent, with a gap doubling on misses up to 16 rounds. On a round without a search the remaining rows contribute to terminal estimates at fixed splits. Training labels can affect subsequent proposals via the current margin, so the bound is local to the empirical step.

Both the tree-only and hybrid trajectories produce validation curves. For each curve use a normalized prior proportional to $1/(20+t)$ on its observed rounds. Weight each round by the prior times the exponential of negative summed validation loss. Refit each path at its conditional median length. Mix logits in proportion to total evidence by path. The exploratory six-path variant uses three tree and three hybrid paths with distinct learning rates and regularization. [All settings](../../src/boostpaths/compact_six.py) and [control configurations](../search083/run.py) are available.

## 3. Two properties of the fitted functions

**Grouped reference explanations.** A coalition switches entire feature groups from a fixed reference to the query. Restrict a uniformly random group permutation to the groups present in one summand. The induced order is uniform, and all other groups make zero contribution to that term. By linearity, summing the local permutation averages with the fitted path weights gives the exact logit game. The largest term depends on at most eight threshold tests, including repeated columns. For a fixed number of paths, local enumeration has exponential dependence on the term dimension, plus a linear pass over the encoded input. The [derivation](method.md) accounts for grouping and local address tables. Neither a small global feature count nor agreement across fitted samples follows from this property.

**Recovery given the correct support.** Suppose features are independent and the class probability equals $\mu+\theta T$ for a nonzero coefficient and a product $T$ of true threshold signs. Assume fixed grids containing the true and balanced cuts, and a constant starting logit. Up to monotone transformation the population gain is the absolute covariance of a candidate product with the label divided by its regularized standard deviation. Starting at the balanced cuts, one sweep of exact coordinate maximization recovers every true cut in any fixed order. While another unvisited balanced factor remains, the candidate mean is zero, so nested threshold sets give the true optimum. The last update reduces to comparing endpoints of two intervals on which the squared objective is convex. [Propositions and counterexample](../recovery091/theory.md) give the proof and a conservative finite-grid bound. Its numerical lower bound on success was zero in every tested finite setting.

## 4. Study design

We distinguish model development, a frozen external evaluation, and follow-up analyses.

* [085](../085.md) selected the lowest mean loss among 24 designs on 53 known tasks in three successive stages. [086](../086.md) compared six component changes on 78 additional tasks with previously known benchmark outcomes. [089](../089.md) and [091](../091.md) examined synthetic mechanisms.
* [088](../holdout088/plan.md) fixed 30 additional tasks, software, splits and decision rules locally before fitting. Nine sources came from OpenML, four from UCI and 17 from Rdatasets. The median task size was 1,377 with a range of 235 to 20,000. [Eligibility, labeling rules and limitations](../holdout088/sources.md) document manual selection. Repeated numerical profiles remain on the same side of each outer split. One-hot levels are fitted on the outer training portion. Common numerical inputs preclude drawing conclusions about native categorical performance.
* Each method receives two configurations, up to 768 rounds per configuration and patience 50. For each task average three outer losses first, then average tasks equally. For a difference in log loss, negative favors CompactBoost. The primary comparison uses paired two-sided t intervals at $1-0.05/3$ against the libraries and $1-0.05/2$ against internal controls. A claim additionally requires a negative mean after dropping any one task. We treat classes of comparisons separately. An additional budget procedure repeats entire fits subject to measured CPU cost.
* [090](../090.md) subsequently enlarges each configuration list to six on the same 30 tasks. [092](../092.md) uses previously excluded observations from four capped sources. Its 376,523 rows have no exact profile overlap with 088. Each source contributes one new split. [094](../094.md) investigates a weakness identified in 092.
* [095](../095.md) uses 20 familiar tasks with two refits and the same 32 test examples per task. The six-path competitors share four reference rows and a common permutation design. The mean fraction of features accounting for 90% of absolute attribution measures concentration. Overlap of two top-three sets measures refit stability. The probability that masking the leading triple changes the logit more than masking a random triple measures sensitivity. Non-inferiority requires an upper one-sided paired t bound below 0.03 with correction over nine comparisons. These are operational proxies. No human evaluation was performed.

## 5. Results

| Method | Primary loss | CPU-capped loss | Six-path loss | Six-path AUC | Six-path fit CPU (s) | Larger cohorts, six paths |
|---|---:|---:|---:|---:|---:|---:|
| CompactBoost | 0.381872 | 0.381032 | 0.381167 | 0.76417 | 3.08 | 0.314567 |
| PulseBoost | 0.380123 | 0.379275 | 0.379287 | 0.76395 | 3.23 | 0.315076 |
| CatBoost | 0.387536 | 0.387536 | 0.387455 | 0.76455 | 6.52 | 0.310586 |
| LightGBM | 0.386941 | 0.384578 | 0.386160 | 0.75807 | 0.59 | 0.311208 |
| XGBoost | 0.386937 | 0.384992 | 0.387181 | 0.75817 | 0.96 | 0.311071 |

**Primary outcome.** On the 30 additional tasks CompactBoost won 19, 24 and 22 cases against CatBoost, LightGBM and XGBoost. Their adjusted intervals were [−0.012709, 0.001381], [−0.009416, −0.000723] and [−0.010702, 0.000572]. Only the LightGBM comparison passed. The internal tree-only loss was 0.383763, with adjusted difference interval [−0.004117, 0.000335]. All intervals against libraries included zero under the secondary CPU protocol. The 2,668 attempts were replayed with the original allocation.

**Larger search.** In the six-path sensitivity analysis the corresponding win counts were 22, 23 and 23. Adjusted intervals for these follow-up comparisons were [−0.012400, −0.000176], [−0.009344, −0.000643] and [−0.011196, −0.000833]. The relative reductions of 1.62%, 1.29% and 1.55% were point estimates. None of the corresponding bounds established a reduction of at least 1%. The within-method 99% interval for going from two to six paths included zero for every method. CompactBoost ranked first on average among five methods, while PulseBoost attained the lowest mean loss. Omitting gallstone reversed their ordering by mean loss. These results include that task.

**Sensitivity to size.** In a [post-hoc analysis](../usage090/robustness.md), the six-path advantage against CatBoost was 0.009654 on the 19 smaller tasks and 0.000474 on the 11 with more than 2,000 training rows. Weighting by average test size reduced the overall advantage from 0.006288 to 0.000815. On the four larger cohorts CatBoost attained the lowest loss three times. On airservice, the sixth tree-only trajectory received effectively all the weight, and CompactBoost lagged CatBoost by 0.015506. Estimating terminal values on all training rows and scaling the split penalty by sampling fraction recovered 0.006734 of this gap in a follow-up ablation.

**Mechanism.** On 78 familiar tasks the mean loss of CompactBoost was 0.423079. Removing all projection candidates raised it to 0.424179. Removing sign products lowered it to 0.422564. Neither difference excluded zero at the adjusted level. On symmetric synthetic XOR laws, threshold refinement helped all 24 paired trials. On a shifted fourth-order product the oracle support gave 98.30% sign agreement after refinement, but ordinary search found that support in only 15 of 320 scenarios. In the fixed-grid experiment, one sweep recovered all four shifted cuts in 114 of 256 trials with 512 examples. A second sweep increased the count to 232. These are distinct obstacles to useful higher-order updates.

**Explanations.** Across 48 small games the largest absolute discrepancy from exhaustive evaluation of CompactBoostSix was $2.49\times10^{-14}$. In the matched comparison the common estimator gave the following task means.

| Model | Fraction for 90% ↓ | Top-three overlap ↑ | Masking win rate ↑ |
|---|---:|---:|---:|
| CompactBoostSix | 47.39% | 87.60% | 77.12% |
| CatBoost | 50.11% | 86.41% | 76.07% |
| LightGBM | 45.81% | 90.00% | 76.70% |
| XGBoost | 47.18% | 87.86% | 76.67% |

All three masking comparisons passed, along with concentration relative to CatBoost. No stability comparison passed. The upper bound for concentration relative to XGBoost was 3.059 percentage points. Keeping the margin at three points leaves this comparison unresolved.

## 6. Interpretation

The strongest replicated observation here is numerical reproducibility under fixed protocols. The strongest predictive signal is the six-path comparison on predominantly small tasks. Equal configuration counts did not yield equal cost. Larger samples, native categorical handling, flexible independent hyperparameter searches and dependent source populations remain important limitations. Validation evidence may concentrate almost entirely on a single path, substantially reducing the role of the proposed corrections. The current component experiments do not establish that the most distinctive ingredients caused the aggregate gains.

A decisive follow-up would fix the six-path estimator before selecting new sources, stratify sample size and feature type, compare tuned native libraries at matched budgets, and include direct heterogeneous and interpretable model baselines. The explanation analysis would need a separate design powered for the agreed non-inferiority margins and, for claims about human understanding, actual user outcomes. [Reproduction instructions](reproduce.md) include source hashes, paired journals and public-estimator checks.
