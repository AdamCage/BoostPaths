# CrestBoost and earlier work on shrinking fitted trees

## What ties the coefficients together?

The [implementation](../../src/boostpaths/crest_paths/basis.py) ranks original fields by decreasing energy of the retained Newton jumps, including the squared learning rate. On the path through a given edge, let $r$ be the largest field rank and $h$ the number of distinct fields. A budget $(a,b)$ stops before the first split that would violate either limit. Both statistics are nondecreasing along the path, so the multiplier on the child-minus-parent increment is

$$
s(r,h)=\sum_{a\ge r,\ b\ge h}w_{ab},\qquad w_{ab}\ge0.
$$

Within one calibration fit, edges with the same pair of statistics share a multiplier across trees. Increasing either requirement weakly reduces it. Moreover, $s(r,h)-s(r+1,h)-s(r,h+1)+s(r+1,h+1)=w_{rh}$, taking absent weights as zero. Thus the budget representation imposes more structure than monotonicity alone. The [optimizer](../../src/boostpaths/crest_paths/calibrate.py) penalizes deviations of total weight from one. With positive total weight, the multiplier equals that total times a survival probability and can exceed one.

## Shrinkage, pruning and refitting

[Agarwal et al., equation (1)](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=3) shrink each path increment by $N/(N+\lambda)$ using the parent sample count $N$. They also rewrite predictions without changing the tree structure. [CART cost-complexity pruning](https://cran.r-project.org/web/packages/rpart/vignettes/longintro.pdf#page=12) selects a subtree by charging for terminal nodes. [Breiman's stacked regressions](https://statistics.berkeley.edu/tech-reports/367) already use cross-validation to learn nonnegative combinations of regression trees of different sizes. [Maniwa et al.](https://arxiv.org/pdf/2402.06386#page=2) average predictions over subtrees in a Bayesian construction that also supports boosting.

[Breiman's nonnegative garrote](https://doi.org/10.1080/00401706.1995.10484371) rescales fitted coefficients. [Yuan, Joseph and Zou, §2](https://www.columbia.edu/~my2550/papers/svs.final.pdf#page=4) impose linear constraints on those scales to encode heredity. An especially close precedent is **Forest Garrote**. [Meinshausen, equation (3)](https://arxiv.org/pdf/0906.3590#page=3) assigns parent-to-child increments to node rules and [equations (11)–(12)](https://arxiv.org/pdf/0906.3590#page=8) fit nonnegative multipliers for groups of rules sharing signed interaction patterns. CrestBoost groups by rank and field count and couples the groups through the same budget weights.

[Deng and Runger, equations (3)–(5)](https://arxiv.org/pdf/1209.6425#page=9) use forest importance to penalize introducing new variables during tree growth. [Nan, Wang and Saligrama](https://proceedings.neurips.cc/paper_files/paper/2016/file/3948ead63a9f2944218de038d8934305-Paper.pdf) prune fitted forests to trade predictive accuracy against feature acquisition costs, accounting for reuse. CrestBoost counts distinct fields within each path. The compiled predictor can still visit every original split, so small budgets need not reduce acquisition cost or latency.

For boosted trees, [Cui et al.](https://arxiv.org/abs/2304.13761) refit leaf indicators with ridge or lasso penalties. [Devos et al., §3.1](https://lirias.kuleuven.be/retrieve/1106074d-0df5-4041-8bf0-0ace672f2d7f#page=3) learn affine transformations of leaf values under each active node and prune when the slope vanishes. The [CrestBoost implementation](../../src/boostpaths/crest_paths/model.py) writes weighted stopped values into the existing nodes and combines matching trajectory prefixes without adding trees for the budget grid.

## Which explanations should survive?

[Agarwal et al., Figure 6](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=8) study SHAP variance across retrained forests. [Laberge et al., Definitions 3–5](https://www.jmlr.org/papers/volume24/23-0149/23-0149.pdf#page=11) compare signs and relative importance across well-performing models. [Cifuentes et al., §3](https://arxiv.org/pdf/2401.12731#page=4) study sign and dominance under uncertain product distributions. [Wang et al.](https://arxiv.org/abs/2104.02297) incorporate Shapley regularization into neural network training.

CrestBoost varies weights on whole reference rows. By [Merrick and Taly, Proposition 1](https://arxiv.org/pdf/1909.08128#page=8), the attribution is a weighted average over single-reference games. At each fixed set of reference weights it is also linear in the budget weights on the logit scale. Freezing the original top set and its signs makes each comparison with either sign of an outsider a linear margin. Calibration penalizes the worst shortfall over allowed transfers and the squared contributions outside that set. These are soft penalties on training queries. The two validation halves can induce different target sets, so stability after merging and on new inputs requires separate evaluation.

## Closest BoostPaths studies

[116–117](../six116/projection.md) and [139](../concentrate139/method.md) average conditional predictions after ordering tests by attribution agreement or field strength. Their retained tests can skip an earlier weak split. CrestBoost stops the path there. [177](../subtree177/related.md) averages prunings during boosting. [246](../capped246/related.md) fits shared validation coefficients around the first two-field decision and compiles them into leaves. [255](../energy255/theory.md) supplies the jump-energy statistic. [149](../ranks149/manuscript.md), [244](../horizon244/related.md) and [247](../guarded247/checks.md) examine signed rank preservation under compression, reference changes and model reweighting. Comparing the same stopped predictors with and without explanation penalties estimates the combined effect of the margin and tail terms. Isolating either term requires another control.
