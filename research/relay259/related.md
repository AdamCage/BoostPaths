# SieveBoost in relation to earlier work

Study 259 asks whether categorical pairs can improve a starting logit enough to justify including them before growing trees. Its distinguishing step is to choose **one vector of nonnegative weights for corrections estimated on opposite halves of a grouped sample**. The optimization uses a simultaneous lower bound on the conditional log-loss reduction of those frozen predictions. The [mathematical note](theory.md) specifies the probability statement. It applies to a particular scoring calculation. The deployed predictor uses refitted tables and additional trees.

## Three different uses of the response

**Encoding a category.** [Micci-Barreca (2001)](https://doi.org/10.1145/507533.507538) uses empirical Bayes smoothing and blends estimates across levels of a known hierarchy. [Zumel and Mount, vtreat, Eq. 2 and §3.4](https://arxiv.org/pdf/1611.09477#page=12) describe log-odds contrasts and cross-validated feature construction. [Pargent et al. (2022)](https://link.springer.com/article/10.1007/s00180-022-01207-6) study cross-validated encoders based on generalized linear mixed models (GLMMs). Their random intercepts pool levels with regularization estimated from the data.

SieveBoost keeps the [marginal encoder of study 256](../../src/boostpaths/offset_paths/encoding.py). For $s$ successes in $n$ rows and a training prevalence $p_0$, the smoothed proportion $(s+10p_0)/(n+10)$ has a beta-binomial posterior-mean interpretation if the prior parameters are taken as fixed. The encoded contrast subtracts the logit of $p_0$. Estimating $p_0$ from the construction sample makes this a plug-in rule. The concentration 10 is prescribed. This feature and a log count are inputs to trees for larger categorical fields.

**Fitting an additive logit.** The [pilot](../../src/boostpaths/sieve_paths/gate.py) fits several main effects jointly, with fixed ridge regularization and a small number of damped Newton sweeps. Updating one field uses fitted probabilities that already reflect the other fields. This differs from combining separately computed marginal contrasts. A quadratic penalty on logit effects admits a Gaussian prior interpretation. The pilot neither estimates a random-effect variance nor integrates out random effects. [Volfovsky and Hoff](https://arxiv.org/abs/1208.1726) illustrate how a full hierarchical array prior can instead learn relationships between factor levels and share information across orders of an ANOVA.

**Proposing corrections.** For a cell $C$ and fitted probabilities $q_i$, the direct proposal is

$$
d_C=\operatorname{clip}_{[-2,2]}\!\left(
\frac{\sum_{i\in C}(y_i-q_i)}
     {1+\sum_{i\in C}q_i(1-q_i)}\right).
$$

Before clipping, this is the ridge Newton leaf weight on a fixed partition in [Chen and Guestrin (2016), Eq. 5](https://arxiv.org/pdf/1603.02754#page=3). Low-information cells receive a smaller step than the unregularized update. A second proposal pools residuals across cells of the same pair by the number of distinct groups that support each cell. A construction row in a cell with $s$ such groups contributes to bucket $\lfloor\log_2 s\rfloor$. A new group with $s$ previously observed groups uses $\lfloor\log_2(1+s)\rfloor$. An unseen cell thus has zero direct correction but can share a correction with singly supported cells. Rows still contribute individually to the gradient and curvature. The two proposals have separate weights.

[OpenFE's CombineThenFreq](https://proceedings.mlr.press/v202/zhang23ay/zhang23ay.pdf#page=20) and [LoomBoost in 257](../loom257/related.md) already use joint counts. In 257 the main pair features are support and association statistics offered to tree splits. Its `targets` variant adds a cross-fitted pair log-odds contrast. In 259 the effect of recurrence itself is learned from residuals and enters the starting logit. [CatBoost](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf#page=7) constructs combinations during tree growth and estimates ordered target statistics from permutation prefixes. Its ordered boosting mechanism addresses a separate source of prediction shift.

## Interaction models and predictive selection

[FAST and GA²M, Lou et al. (2013)](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf#page=3), already rank pairs on residuals from an additive fit. [Explainable Boosting Machines](https://interpret.ml/docs/ebm.html) use boosted shape functions and selected pair terms. [NODE-GAM and NODE-GA²M](https://arxiv.org/abs/2106.01613) impose low-order structure on neural oblivious trees. [GAMI-Net](https://arxiv.org/abs/2003.07132) uses staged fitting, pruning, weak heredity and a marginal clarity penalty. [glinternet](https://doi.org/10.1080/10618600.2014.938812) imposes strong hierarchy through group lasso, including for categorical interactions. In SieveBoost the main and pair tables give a low-order starting function. Subsequent trees can introduce higher-order dependence. Shrinking a pair update toward an additive prediction imposes no requirement that both parent effects have been selected.

[AutoCross, Luo et al. (2019), §4.3.1](https://arxiv.org/abs/1904.12857) evaluates candidate crosses by fitting their logistic weights with the current terms fixed. Combining held-out predictions by optimizing a loss also has a long history in [Super Learner](https://pubmed.ncbi.nlm.nih.gov/17910531/). [XGBoost's base margin](https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html) already supports starting from another predictor's raw score. The question here concerns how much to charge for selecting a vector of pair corrections using the same scoring labels.

The [encoder](../../src/boostpaths/sieve_paths/encoding.py) screens for recurring cells using the training design and group identifiers only. When there are eligible categorical main effects, each outer encoding fold receives an offset from other groups. Within that construction set the two halves exchange proposal and scoring roles. Their scores and charges are combined to choose the weights. The categorical statistics and coefficients used for deployment are estimated again on the available training sample. With no eligible fields, [tree fitting](../../src/boostpaths/sieve_paths/model.py) starts from a common intercept.

[Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881) discuss blocked validation under dependence. Keeping a group together prevents direct label reuse across that boundary. Independence between distinct groups remains an assumption. In particular, inherited [CARTE partitions](../carte258/sources.md) used the labels for balancing. Label-blind inner splits alone cannot establish the probability model for those data.

## Where the statistical guarantee comes from

| Precedent | Quantity assessed | Change in 259 |
|---|---|---|
| [066, SignalPairBoost](../signal066/model.md) and its [conditional test](../signal066/honest.md) | Held-out evidence for a proposed pair. The separate likelihood-ratio calculation conditions on a class count and assumes correct relative odds under the null. | The baseline can be misspecified. The target is conditional gain on fixed scoring inputs. |
| [069](../policy069/model.md) and [070](../renew070/model.md) | Whether to repeat a pair search or weight a projected expert from out-of-fold predictions | The entire vector of cell and support corrections is optimized together. |
| [075, §3](../step075/manuscript.md) and [076, Proposition 2](../fast076/manuscript.md) | Simultaneous one-step guarantees for scalar displacements and two-dimensional update planes | The new bound uses independent group totals, an observation-dependent second bound and the exact joint logistic loss. |
| [188](../188.md) | Independent scoring labels for likelihood ratios mixed over proposed prunings | The mixture here ranges over betting rates for one projected label sum at a time. |

For a fixed direction, the random part of its log-loss gain is linear in the labels. The [implementation](../../src/boostpaths/sieve_paths/bounds.py) complements the labels where the direction is negative. This gives nonnegative group totals $U_g$ without changing the centered error. One bound uses [Hoeffding (1963), Theorem 2](https://doi.org/10.1080/01621459.1963.10500830) with group ranges. The second uses **the product in [Mineiro (2022), Definition 1, Eq. 1](https://arxiv.org/pdf/2210.11133#page=2)**. In the notation of 259 its factor for one group is

$$
\exp\{\lambda(q_{g\lambda}-E U_g)\}
[1+\lambda(U_g-q_{g\lambda})].
$$

Here $q_{g\lambda}$ uses the pilot forecast capped at $0.9/\lambda$. The cap keeps the bracket positive for the chosen rates. The elementary expectation argument works for these rates even when they exceed one. Arithmetic averaging of e-values is standard [Vovk and Wang (2021)](https://arxiv.org/abs/1912.06116). [Henzi and Ziegel](https://arxiv.org/abs/2103.08402) and [Choe and Ramdas](https://arxiv.org/abs/2110.00115) also compare forecasts through score differences with sequential guarantees. Study 259 uses fixed scoring blocks. It spends error probability across the two bounds, columns and scoring halves. It does not multiply evidence from overlapping fits.

## What counts as a false addition

Let $G$ denote conditional gain and $B$ its simultaneous lower bound. On the same event, for **every** $0\le b'\le b$ coordinatewise,

$$
G(b)-G(b')\ \ge\ B(b)-B(b').
$$

Indeed the estimation error in this difference uses the same coordinate errors multiplied by $b-b'\ge0$. This also works for a data-dependent deletion. Taking $b'$ to zero out both columns of one pair measures the incremental benefit of that pair with the other weights fixed. An exact maximizer has nonnegative deletion margins. A numerical optimizer needs a margin check or its optimization-gap allowance. Separate one-column margins need not add to a two-column margin. The coverage level applies per specified calibration procedure. Reusing the method for multiple fits does not give the same simultaneous level for all fits or for a refitted ensemble.

The comparison differs from retraining without an input as in [leave-one-covariate-out inference](https://arxiv.org/abs/1604.04173). It also differs from controlling the false discovery rate of non-additive interactions using knockoffs, as in [Diamond, Chen et al. (2025)](https://www.nature.com/articles/s42256-025-01086-8).

A residual table can repair a missing main effect. For example, the screen permits a binary field paired with a three-level field, while the additive pilot includes categorical fields with at least three levels. A cell table constant across the three levels can recover the binary main effect alone. It has no zero-marginal constraint such as those studied in [functional ANOVA purification](https://proceedings.mlr.press/v108/lengerich20a.html). [Study 235](../conditional235/theory.md) gives a separate example in which marginalization creates a logit interaction. A positive deletion margin supports a predictive correction at the frozen design. It does not establish a structural interaction, gain on new inputs, or gain after refitting.

## Explanations

For a fixed reference the starting logit is a sum of univariate functions and pair tables. Linearity and the dummy-player property reduce a pair's contribution to its two-player Shapley calculation using both mixed inputs. Overlapping pairs contribute additively to the same original field. The tree component uses the grouped univariate maps of [256](../offset256/related.md). For the underlying reference game see [Laberge and Pequignot, Algorithm 2](https://arxiv.org/pdf/2209.15123#page=17) and the [257 traversal](../loom257/related.md). These are ordinary field attributions. Their exactness does not establish human comprehensibility or causal meaning.

This targeted comparison supports a contribution at the level of the combined procedure and its conditional guarantee. It provides no priority claim for target encoding, residual screening, offsets, betting factors or Shapley decomposition in isolation.
