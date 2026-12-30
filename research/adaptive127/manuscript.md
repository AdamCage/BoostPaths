# Transferring sibling contrasts for multivariate boosting on tabular data

**Working paper.** Experiments 127–142. Binary classification. The confirmatory analysis and subsequent model changes are distinguished throughout.

[Implementation](method.md) · [Proofs](../transfer133/theory.md) · [Related work](related.md) · [Primary benchmark](../../results/131/Benchmark.html) · [Repeated comparison](../../results/142/Tradeoffs.html) · [Reproduction](reproduce.md)

## Abstract

We study how to compare univariate and multivariate predicates in a symmetric Newton tree. A proposed predicate transfers a fitted difference between sibling cells to a comparison sample, where the parent level is profiled out. We derive the associated score, a conditional selection bound and a discrete example in which retaining the pilot centering yields asymptotically incorrect selection for this objective. We implement this search in one of six validation-weighted boosting paths. On a previously unused panel of 20 binary tasks with three outer splits, the ensemble attains mean log loss 0.395220. Its three prespecified paired comparisons with CatBoost, LightGBM and XGBoost on common numeric inputs pass a familywise criterion. The advantage over a closely related axis-only control is uncertain. Native categorical processing weakens the comparison with CatBoost. Five of nine automatic explanation criteria pass. A subsequent projection based on grouped contributions passes nine of nine criteria under a matched three-refit budget on the same panel, with predictive intervals crossing zero for two of the three libraries. We give bounds on the scope of both results and release an arithmetic audit of the aggregate records.

## 1. Research question and prior work

Consider a tree that uses one predicate at each level, with distinct outputs for the combinations of predicate values. An axis threshold is cheap and often reliable. A parity condition may expose an interaction with little marginal signal. An oblique or radial predicate can represent a curved or tilted boundary with fewer levels. A large dictionary improves approximation capacity while increasing selection opportunities on noise. Our question is whether a slope extracted from one group of rows remains useful within the current parent cells of another group.

There are close precedents for the ingredients. Selection among univariate, linear and quadratic tests was studied in [omnivariate trees](https://www.cmpe.boun.edu.tr/~ethem/files/papers/yildiz_ecml05.pdf). [SPORF](https://jmlr.org/papers/volume21/18-664/18-664.pdf) uses sparse projections. The shared tests of [CatBoost](https://arxiv.org/abs/1706.09516) and the conditioning of [boosted random ferns](https://www.iri.upc.edu/files/scidoc/1322-Bootstrapping-boosted-random-Ferns-for-discriminative-and-efficient-object-classification.pdf) precede the present table construction. [Hierarchical shrinkage](https://proceedings.mlr.press/v162/agarwal22b.html) treats tree regularization through an internal stump basis. [UnbiasedGBM](https://ijcai.org/proceedings/2023/515) and [cross-validated split selection](https://arxiv.org/abs/2109.05468) already separate steps in feature evaluation across observations. The averaging rule for validation weights is related to [Pseudo-BMA+](https://arxiv.org/abs/1704.02030).

We examine a specific choice of regularized quantity and comparison objective. Curvature imbalance governs ridge shrinkage of the sibling difference. On the comparison sample we remove the offset caused by changing branch frequencies. Multivariate predicates enter the address that later tests refine. A separate investigation asks how much an agreement-based projection can reduce the number of fields needed to explain the final predictor. We make no priority claim for the individual ingredients.

## 2. A transfer criterion

Let $g_i=y_i-p_i$, $h_i=\max(10^{-6},p_i(1-p_i))$, and let $G$ and $H$ denote sums in a cell. Within a parent, let $b_i$ be the indicator of the right child. On block $D$ write

$$
\pi_D=H_R/(H_L+H_R),\quad z_{Di}=b_i-\pi_D,\quad
U_D=\frac{H_LG_R-H_RG_L}{H_L+H_R},\qquad V_D=\frac{H_LH_R}{H_L+H_R}.
$$

Zero child mass contributes no contrast. The local objective for difference $c$ is $U_Dc-(V_D+\lambda)c^2/2$. Consequently $c$ before clipping equals the unregularized sibling Newton difference times $V_D/(V_D+\lambda)$. With no penalty the optimized gain reduces to the usual unpenalized split improvement. With ridge, an imbalanced split receives extra attenuation at the same parent curvature.

Sample up to 16,384 rows each round. The first 70% form $A$ and the remaining rows form $B$. Each of the two families nominates one map and threshold by maximizing the sum of $U_A^2/(V_A+\lambda)$ over current cells. Clip each slope estimated in $A$ to $[-8,8]$. The comparison score for a predicate reading $k$ columns is

$$
J=L-E/2-\gamma(k-1),\qquad
L=\sum_P c_{AP}U_{BP},\qquad E=\sum_P c_{AP}^2 V_{BP}.
$$

The fitted level uses slopes re-estimated on the pooled rows and multiplied by $0.35+0.65\operatorname{clip}_{[0,1]}(L/(1+E))$. The fraction being clipped optimizes a one-dimensional ridge quadratic. A separate opening proposal of two sign predicates can be enabled. It is disabled in the model chosen for the primary test. The [implementation specification](method.md) covers the penalty, grids, row caps, degenerate cases and the distinction between the standalone and ensemble defaults.

### 2.1. Profiling and finite-sample behavior

Let $\Pi$ project onto parent-constant functions under the comparison curvature inner product, and $Q(f)=g^\top f-\|f\|_h^2/2$. For the transferred slope function $f_i=c_{AP}b_i$, the uncharged score satisfies

$$
Q((I-\Pi)f)=\max_{a\in {\rm im}\Pi} Q(f+a)-\max_{a\in {\rm im}\Pi} Q(a).
$$

To see this, decompose $f$ into its weighted mean per parent and an orthogonal remainder. In the first maximum the projection combines with $a$ to range over exactly the second optimization domain. The common optimum cancels. Orthogonality applies recursively to a fixed sequence of levels under a common curvature measure, before terminal clipping. For a fixed pilot-centered prediction the extra parent offset is $\delta_P=c_{AP}(\pi_{BP}-\pi_{AP})$. The resulting score differs by $\sum_P(\delta_PG_{BP}-\delta_P^2H_{BP}/2)$. This term can reverse the chosen geometry.

For a finite set of transferred predictions $v_j$ and charges fixed independently of comparison responses, assume independent Bernoulli responses conditional on these inputs. Let $*$ maximize conditional expected score and write $\Delta_j=E[J_*-J_j]$. The chance of choosing an inferior candidate is at most

$$
\min\left(1,\sum_{j:\Delta_j>0}\exp\left(-2\Delta_j^2/\|v_j-v_*\|_2^2\right)\right).
$$

The random gap is a linear combination of centered Bernoulli variables. Their tilted variances are at most one quarter, giving the exponent by exponential Markov and a union bound. Identical predictions separated by a deterministic penalty contribute zero. A finite list of possible past decisions allows a further union bound. The [full proof and discrete calculation](../transfer133/theory.md) spell out the dependence issue. In the implementation, training labels enter the initial logit, earlier rounds and ancestor choices. A single fixed-candidate guarantee does not apply to the entire adaptive history.

### 2.2. A counterexample with a complementary failure case

A balanced pilot contains four cells indexed by an axis sign $X$ and a product sign $Z$, with 100 observations per cell and positive fractions $0.5+0.08X+0.20Z$. Use a fixed zero logit and ridge two. On the comparison sample keep $X$ balanced, shift $\Pr(Z=1\mid X)$ to $7/8$ and add $s$ to all response probabilities. For 1,024 rows the expected profiled gap favors the product by 22.258. At $s=-0.20$ the fixed-centering expected gap is −45.693. Exact summation of four binomial laws gives error probabilities 0.001307 and 0.999904 for recentered and fixed selection respectively. Their limits along this design are zero and one. At $s=0$ the fixed rule has smaller error, $1.57\times10^{-8}$ versus 0.00543. Invariance to offsets protects the objective in one regime and discards a helpful signal in another. This constructed example isolates the estimator's target. It does not measure typical shifts on the data panel.

## 3. Ensemble and explanation game

AdaptiveTableBoost couples this search to five inherited boosting paths. Training and validation profiles are disjoint during selection. Each path stops at 768 steps or after 50 nonimproving steps. An equal prior across paths and a decreasing length prior are multiplied by exponentiated negative total validation losses. Sixteen pairs of opposite row-weight changes each preserve total mass. Normalize candidate masses for each change and average. Marginal masses weight paths and the conditional median chooses the refit length. Refit on all training rows and smooth the five inherited sets of tables using cross-path agreement. The adaptive path votes in that agreement. Individual path weights alone therefore understate indirect effects.

Given a reference row, a coalition substitutes query values for all encoded columns of selected original fields. The value is a logit. Each adaptive table reads at most eight distinct columns, with at most four per predicate. Enumerating all coalitions on the active groups is sufficient because the other players are dummies. A uniform permutation induces a uniform relative order on this subset. Linearity gives exact contributions for the weighted predictor using the existing path-specific routines. This game depends on the reference and can evaluate rare or infeasible field combinations.

In a subsequent variant we take the mean of three refits. Across a training sample of at most 256 rows, center grouped contributions, average across fits, and compute the RMS signal for each field. Retain each table predicate with reliability equal to the smallest participating field score after scaling by 0.65 times the RMS across fields and capping at one. A common uniform cutoff defines nested retained subsets. Integrate the conditional table means over the cutoff and preserve the original table at full resolution. This changes actual predictions. A field entering predicates with maximum retention $q$ can change a projected table by at most $q$ times its original range. The [derivation](../concentrate139/method.md) handles unobserved addresses and gives a counterexample to monotone shrinkage of every attribution. Non-table components are unchanged.

## 4. Study design

We distinguish model development, a frozen external comparison and additional analyses of its data. Model development used 14 synthetic laws with eight seeds and nine variants, then 12 ensemble configurations on the first splits of 50 previously examined tasks. The selected configuration minimized development mean loss at 0.431677. The difference from the preceding PairedTableBoost was 0.000049. The direction varied across development panels.

The [external registry](../holdout131/sources.md) specifies 20 previously unused sources and 58,512 rows. The number of original fields ranges from four to 22. Nineteen sources contain categories. Three outer group splits per task hold out approximately a quarter of the groups. Equal numeric profiles and specified entity identifiers stay together at the outer boundary. The inner split groups equal profiles and can separate different rows from one entity. Indicator vocabularies use the outer training sample. For each library we use [six configurations](../search083/run.py), the same inner indices and a common validation-based mixture, with full-data refits. Native CatBoost is a separate control. Comparison budgets count trajectories. Costs in seconds differ.

The [primary protocol](../holdout131/plan.md) and [explanation protocol](../audit132/plan.md) were frozen locally before fitting. Average log loss over outer splits and then over tasks. A paired Student interval on task differences uses coverage $1-0.05/3$ for each of the three libraries. A prediction comparison passes if the upper endpoint and every leave-one-task-out average are negative. For explanations we require the simultaneous one-sided upper bounds on harm to be below three percentage points, with Bonferroni correction across nine comparisons. The three measures are fraction of fields needed for 90% of absolute attribution mass, overlap of top-three fields across refits and top-three masking wins against random triples. All methods use the same permutation design on 32 test examples, four references and matched replacement rows. Exact decompositions are audited separately.

## 5. Results

### 5.1. Mechanism and external prediction

On the deliberately interaction-rich [synthetic panel](../127.md), the standalone search with the two-level opening attained expected log loss 0.42228 versus 0.45188 for the prior paired learner, 0.47938 without the opening and 0.51614 for axes alone. The opening matters most for concealed parity. All variants struggled without an initial signal among 100 signs. Development selected the single-level variant for the six-path estimator.

| Primary method | Log loss | Brier | AUC | Mean rank | Fit CPU seconds |
|---|---:|---:|---:|---:|---:|
| AdaptiveTableBoost | 0.395220 | 0.127549 | 0.790890 | 2.30 | 3.25 |
| PairedTableBoost | 0.395665 | 0.127661 | 0.790305 | 2.30 | 3.57 |
| CatBoost | 0.399161 | 0.128563 | 0.789440 | 3.20 | 4.15 |
| LightGBM | 0.399771 | 0.128679 | 0.785624 | 3.65 | 0.43 |
| XGBoost | 0.400311 | 0.129088 | 0.785575 | 3.55 | 0.79 |

[Primary differences](../../results/131/effects.csv) were −0.003941 against CatBoost (98.33% interval −0.006946 to −0.000936), −0.004552 against LightGBM (−0.008804 to −0.000299) and −0.005092 against XGBoost (−0.008327 to −0.001856). Respective wins were 14, 15 and 15 of 20. The average remained negative after any single task omission. Reductions relative to mean library loss were 0.99%, 1.14% and 1.27%. No interval established a reduction of at least 1%. The 95% interval against PairedTableBoost was −0.001061 to +0.000171. Using original categories for CatBoost wherever available gave a 95% interval of −0.007972 to +0.000469. Evaluation latency was higher for the proposed estimator than for all four numeric comparators.

### 5.2. What accounts for the advantage?

A [factorial follow-up](../136.md) compared three geometry choices under two rules for validation weights. The adaptive path had average weight 0.210. Allowing multivariate predicates reduced loss by 0.000311 relative to an axis-only third path (98.75% interval for the difference −0.000724 to +0.000101). Applying opposite weight changes reduced it by 0.000145 (−0.000394 to +0.000105). Adding the two-level bid increased loss by 0.000218 (−0.000226 to +0.000662). The full comparison does not isolate a unique driver of improvement.

[Matching the weight rule for the libraries](../137.md) reduced each of their mean losses, to 0.398761, 0.399357 and 0.400166 respectively. The LightGBM upper endpoint then reached −0.00000572. A [sign-flip sensitivity analysis](../138.md) enumerated all $2^{20}$ assignments under a symmetry assumption. Bonferroni-adjusted two-sided mean statistics gave p-values of 0.00669, 0.03075 and 0.00163. Removing any two tasks preserved the sign of the original mean differences. For LightGBM, 105 of 190 recalculated intervals included zero. These additional comparisons use the same test observations.

### 5.3. Explanation quality and the cost of concentration

On the first outer design [five of nine conditions](../132.md) passed for the original AdaptiveTableBoost. The largest grouped reconstruction error was $2.56\times10^{-13}$. Enumeration in 68 small games verified individual contributions to within $3.11\times10^{-14}$. Exactness did not ensure comparable concentration or stability against LightGBM and XGBoost.

We then developed ConcentratedTableBoost after inspecting the original results. On one outer split it passed eight of nine conditions against matched three-refit libraries. We repeated this comparison on the remaining outer splits, holding the projection threshold fixed. The following [pooled results](../../results/142/combined.csv) average task-level scores over all three outer designs. Both proposed rows use the same fitted components. Each library also has three refits per prediction and two independently seeded predictions per split.

| Three refits per prediction | Log loss | Fraction of fields ↓ | Top-three overlap ↑ | Masking wins ↑ |
|---|---:|---:|---:|---:|
| Mean AdaptiveTableBoost | 0.394394 | 55.59% | 93.00% | 68.32% |
| ConcentratedTableBoost | 0.394768 | 50.11% | 93.70% | 69.83% |
| CatBoost | 0.396938 | 56.61% | 91.74% | 68.06% |
| LightGBM | 0.398265 | 52.97% | 93.19% | 68.82% |
| XGBoost | 0.398432 | 54.62% | 92.78% | 68.26% |

The projection reduced the required fraction of fields on all 20 tasks. The mean log-loss increase over the unprojected mean was 0.000374 (95% interval −0.000919 to +0.001667). All nine explanation criteria passed for this exploratory pooled comparison. The largest upper bound on harm was 1.68 percentage points. For predictive loss, the concentrated estimator's interval against LightGBM was below zero, while those against CatBoost and XGBoost included zero. Separate successful endpoints for different estimators cannot be combined into a simultaneous claim.

## 6. Limitations and replication

The tasks were selected manually, some labels are thresholded outcomes, and some grouped temporal splits allow later periods in training. Inference across tasks relies on assumptions about source independence. The protocols are locally recorded and lack independent timestamps. Repeated development cycles and the post hoc concentration study require external replication. No human comprehension study was performed. The margin of three percentage points is operational. A wider independent tuning search and comparisons with equal CPU budgets remain open.

On [six larger development tasks](../135.md), mean loss was 0.249007 versus 0.247112 for LightGBM and 0.248713 for XGBoost. Validation logits alone consumed up to 633 MiB. The adaptive path accounted for nearly half of fit CPU. These results restrict the practical claim to the tested small and medium binary tasks. Regression, multiclass classification and routine deployment at million-row scale remain untested here.

The [standard-library audit](verify.py) reconstructs the paired criteria from stored summaries, including the 1,440 component fits and 600 explanation records in the matched repetition study. [Reproduction instructions](reproduce.md) include source checksums, frozen environments, example code and archive verification. The dataset records and trained objects are not redistributed.
