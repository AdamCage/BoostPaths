# LoomBoost and prior work

Study 257 asks how to use a feature derived from two categorical fields while keeping each original field as a unit of regularization and explanation. The [experiment](plan.md) separates the effect of making pairs available from the effect of charging both source fields for a split.

## What a pair count measures

[Zhang et al. (ICML 2023, p. 20)](https://proceedings.mlr.press/v202/zhang23ay/zhang23ay.pdf#page=20) define OpenFE's CombineThenFreq operator by forming a joint categorical key and counting its frequency. [Tschalzev et al. (NeurIPS 2024, appendix)](https://papers.neurips.cc/paper_files/paper/2024/file/ae00e5ce7142d02e30a8235ede1ec6fc-Paper-Datasets_and_Benchmarks_Track.pdf#page=19) document frequency encoding of categorical interactions in a competition pipeline. [CatBoost's documentation](https://catboost.ai/docs/en//concepts/algorithm-main-stages_cat-to-numberic) describes feature combinations and a target-independent Counter statistic based on category prevalence. These are direct precedents for using joint counts as predictors.

For joint count $c$, marginal counts $a,b$ and sample size $n>0$, independence predicts $e=ab/n$ occurrences. The log ratio $\log(c/e)$ is empirical pointwise mutual information (PMI) when both counts are positive. [Church and Hanks (1990)](https://aclanthology.org/J90-1003/) use this association measure for word pairs. In tabular learning, the [TANGO manuscript, p. 4](https://openreview.net/pdf/aa148678feb7bde22c7d1c3065faed9292d624f6.pdf#page=4) uses positive PMI to weight links between categorical values in a graph.

The [LoomBoost encoder](../../src/boostpaths/loom_paths/encoding.py) supplies trees with both $\log(1+c)$ and $\log((1+c)/(1+e))$. The latter preserves the sign of PMI and shrinks its magnitude toward zero. It stays finite for an unseen pair of known categories. For example, four observed occurrences give the same support for two pairs, yet expected counts of one and sixteen yield opposite signs. The screen ranks pairs by how many joint keys recur across distinct training profiles. Each training row's counts exclude its entire profile, while prediction uses full training counts. This exclusion applies to the counts. The screen itself uses all training profiles.

## Pair target statistics

[Prokhorenkova et al. (NeurIPS 2018, sections 3 and 5)](https://papers.nips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf#page=7) describe ordered target statistics and the greedy construction of categorical combinations during tree growth. In 257 the pair vocabulary is fixed before tree growth. Only the targets variant adds a smoothed log-odds contrast for each pair, using the other folds of training profiles. The primary method uses no labels to construct **pair** columns. Large individual categorical fields still receive cross-fitted target statistics as in [study 256](../offset256/related.md).

## Overlapping groups

[Jenatton, Audibert and Bach (JMLR 2011)](https://jmlr.org/papers/v12/jenatton11b.html) study sums of Euclidean norms over overlapping subsets of coefficients. [Obozinski, Jacob and Vert (2011)](https://arxiv.org/abs/1110.0413) optimize a decomposition into latent group-specific vectors. In the [LoomBoost objective](theory.md), a selected pair has one jump vector. Half its squared magnitude enters each field's smoothed norm. The two histories determine a common multiplier. The detached control gives each pair a separate history and keeps the same eligibility masks.

The proof introduces copies with fixed relative magnitudes. Releasing those ties gives an upper bound on the joint optimum. This step transfers the [single-field bound](../offset256/constant.md) to overlapping groups for a fixed sequence of quadratic objectives. The bound does not cover recomputing splits or gradients after changing an earlier decision.

## Exact attribution with shared inputs

[Laberge and Pequignot (2022, Algorithm 2)](https://arxiv.org/pdf/2209.15123#page=17) derive interventional TreeSHAP by tracking the query and reference features required along each path. [Muschalik et al. (AAAI 2024)](https://arxiv.org/abs/2401.12069) compute higher-order Shapley interaction indices. Our output is one ordinary Shapley value per original field, even when a split uses a two-field statistic.

The [traversal](../../src/boostpaths/loom_paths/explain.py) evaluates each such threshold on all four combinations of query and reference inputs. Equal decisions at the two endpoints can conceal different mixed decisions. Once the traversal assigns a field, that assignment applies to every later occurrence, including in another pair. [Exhaustive tests](../../tests/test_loom257_explain.py) compare the result with replacing original fields before encoding. Exactness concerns this reference game. A hybrid can still describe a combination absent from the population.
