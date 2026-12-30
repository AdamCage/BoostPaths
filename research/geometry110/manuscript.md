# When do multivariate splits need descendants in gradient boosting?

*Working paper. Binary classification. [Estimator](../../src/boostpaths/geometry.py) · [Tree viewer](../../results/110/GeometryBoost.html) · [Technical specification](method.md) · [Prior work](related.md) · [Replication](reproduce.md)*

## Abstract

A boosted tree can split on a nonlinear predicate and fit different functions on the resulting branches. What does this buy over adding a nonlinear term to the score? We study a restricted setting in which each test reads up to four columns and each path reads up to eight. We prove a population log-loss separation for two successive predicates and derive an upper bound on the chance that uniform candidate sampling can exploit it. The path limit also makes exact reference-based grouped attribution feasible by direct evaluation of small leaf games.

On a controlled distribution with eight relevant signs and a detectable first split, a depth-two learner attained mean risk 0.53831 against a lower bound of 0.61086 for the restricted alternatives. The same greedy search failed in all 16 repetitions without a first-split signal. With 100 eligible signs and 512 sampled quadruples per tree, even proposing a suitable pair in 768 depth-two trees has probability below 0.046%. On 26 previously examined real tasks, allowing multivariate splits in one of six paths improved log loss on 21 tasks versus an otherwise matched axis control. The mean advantage over a strong hybrid precursor was 0.000028 at 2.57 times its training CPU cost. Refit stability remains unresolved. Our results identify conditions under which continued branching is useful and two distinct reasons why this representational advantage can disappear.

## 1. Question and scope

Consider a binary interaction that chooses which of two fields matters. A split can represent this choice by routing different observations to different descendants. A sum of functions on limited supports can fail to express that dependence even when the ensemble collectively uses every field. We ask three questions.

1. Can continued branching lower the best attainable population log loss at fixed depth?
2. When can a finite search find a suitable sequence of tests?
3. Does the resulting classifier retain compact and stable explanations on shared reference games?

Local selection among univariate, linear and quadratic tests appeared in [Yıldız and Alpaydın (2005)](https://www.cmpe.boun.edu.tr/~ethem/files/papers/yildiz_ecml05.pdf). [Tomita et al. (2020)](https://jmlr.org/papers/volume21/18-664/18-664.pdf) study sparse projection forests. [Gabidolla and Carreira-Perpiñán (2022)](https://openaccess.thecvf.com/content/CVPR2022/papers/Gabidolla_Pushing_the_Envelope_of_Gradient_Boosting_Forests_via_Globally-Optimized_Oblique_CVPR_2022_paper.pdf) learn oblique trees in boosting. Products of stumps can already be boosted as separate terms [Kégl and Busa-Fekete (2009)](https://icml.cc/Conferences/2009/papers/231.pdf). The object of study here is the relationship between the number of columns per predicate, the number per path, the chance of proposing both predicates and the cost of exact attribution. We make no priority claim for multivariate tests, family selection, Boolean queries or Shapley decomposition.

## 2. Learning rule

GeometryBoost fits additive logits on finite numerical matrices. At each round it forms $g_i=y_i-\sigma(F_i)$ and $h_i=\max(10^{-6},\sigma(F_i)(1-\sigma(F_i)))$. A random sample of up to 16,384 rows is partitioned into proposal and comparison blocks in a 70 to 30 ratio. Sibling nodes optimize their own tests. The training median and standard deviation define the standardized input $z$.

At each node one proposal per family can advance. The five families are thresholds on individual columns, projections, squared radii, products and sign parities of orders two through four. For each pair the projections include the normalized sum, difference and a unit direction proportional to the pair's coordinates in

$$
b=\sum_{i\in A} z_i(g_i-h_i\bar r),\qquad \bar r=\frac{\sum_{i\in A}g_i}{10^{-12}+\sum_{i\in A}h_i},
$$

where $A$ denotes the proposal rows at the node. We search at most 96 pairs, 512 triples and 512 quadruples per tree. A multivariate support is admissible only when its union with previous columns leaves room for one new column at each remaining level. Axis thresholds retain access to every column. For each candidate we maximize the regularized sum of squared child gradients divided by child curvature plus a penalty. Multivariate cuts are screened on up to 256 proposal rows. The leading proposal in each family is checked on all of $A$.

Let $d_c$ be the child Newton update on $A$ clipped to $[-4,4]$. We compare surviving proposals on the other rows $C$ reaching the node, falling back to $A$ when fewer than eight comparison rows arrive under default settings. The score for a candidate of arity $a$ in a family with $M$ trials is

$$
\sum_{i\in C}(g_i d_{c(i)}-h_i d_{c(i)}^2/2)
-\frac{\lambda |C|}{2|A|}(d_L^2+d_R^2)
-\mathbf 1_{\mathrm{multi}}\gamma(a-1+\log(1+M)).
$$

The default charge uses $\gamma=0.25$. The count excludes the multiplicity of cut thresholds and the axis family pays no charge. Leaves are re-estimated on both blocks and shrunk. Split selection on another block has precedents in [Zhang et al.](https://arxiv.org/pdf/2305.10696). Reuse across ancestors and boosting rounds precludes treating the comparison score as independent evidence of generalization. There is no unsplit contender when an admissible split exists. [The specification](method.md) gives tie breaking, grids and count constraints.

## 3. Representability and proposal probability

**Proposition 1.** Let $X$ consist of independent fair signs and let $A,B$ be products of disjoint sets of four signs each. Suppose $p_*=\Pr(Y=1\mid X)=1/2+uA+vAB$ with $u\ge0$, $v>0$ and $u+v<1/2$. For any finite sum of logit terms each omitting at least one of the eight relevant signs, the population log loss $R(F)$ satisfies

$$
R(F)=H(1/2+u)+\mathbb E\,D_{\rm KL}(\operatorname{Bern}(1/2+uA)\Vert \operatorname{Bern}(\sigma(F))).
$$

Here $H$ is binary entropy in nats. To prove this, condition on training and integrate each term against $AB$. The omitted sign has mean zero independently of that term, so $\mathbb E[ABF]=0$. Replacing $p_*$ by $1/2+uA$ in $\mathbb E[\log(1+\exp F)-p_*F]$ preserves the risk. The cross-entropy identity gives the result.

**Proposition 2.** An unrestricted choice of four leaf values in a depth-two tree testing $A$ followed by $B$ attains the Bayes risk $R_*=[H(1/2+u+v)+H(1/2+u-v)]/2$, strictly below $L=H(1/2+u)$. Set each leaf to the appropriate conditional log odds and use strict concavity of entropy. In contrast, any depth-two tree using at most one four-column test and otherwise axis tests expands into leaf indicators involving at most five columns. Arbitrarily many additive rounds of these trees and separate terms using up to four columns satisfy Proposition 1. This argument also applies to trees using only two-column predicates at depth two. It gives no lower bound for unrestricted library boosters or the full six-path models. [Proof and scope](../depth112/theory.md)

**Proposition 3.** Suppose each depth-two tree draws one uniform list of $m$ quadruples without replacement among $N=\binom p4$ possibilities, independently between trees. To attain risk below $L$, at least one list must contain a pair covering all eight relevant columns. The eight columns admit 35 complementary pairs. The 70 candidate indices occur once each. Inclusion-exclusion with descending factorials gives the one-list probability

$$
q=\sum_{j=1}^{\min(35,\lfloor m/2\rfloor)}(-1)^{j+1}\binom{35}j\frac{(m)_{2j}}{(N)_{2j}} .
$$

Since the risk is at least $L$ when coverage fails and at least $R_*$ otherwise, $\mathbb E R(\widehat F)\ge L-\left[1-(1-q)^T\right]\,(L-R_*)$ for at most $T$ rounds. Even without independence between lists, the success probability is at most $35T m(m-1)/(N(N-1))$ by a union bound. Under this rule a fixed proposal budget loses power rapidly with dimension. The bound was derived after the experiments. [Independent counting check and numerical examples](coverage.md)

There is a converse limit. With one sign per input column, every leaf in the proposed learner omits a relevant sign on a pure nine-sign parity. The same orthogonality argument bounds the population risk below by $\log 2$ for the eight-column path budget.

## 4. Exact grouped contributions to the logit

For query $x$ and reference $r$, replace each coalition of fields in $r$ with their values in $x$ and evaluate the logit. This is a fixed-baseline game in the sense of [Sundararajan and Najmi (2020)](https://proceedings.mlr.press/v119/sundararajan20b.html). Expand the score as an intercept plus one weighted path indicator per leaf. All fields outside a path are dummies for that term. Restricting a uniformly random permutation to the path's distinct fields preserves uniformity. By linearity one may compute exact Shapley values in each reduced game and add them, as in the small-component decomposition of [Wang et al.](https://arxiv.org/pdf/2104.02297).

Every occurrence of a field shares a coalition bit. All leaves must be included since a hybrid row can reach a leaf reached by neither endpoint. With $s_l\le8$ distinct fields and depth $d_l$ the work per reference and query is $O(\sum_l2^{s_l}(4d_l+s_l))$. The limit of 256 coalition values applies per leaf. It places no limit on the total number of fields in an ensemble. Taking the same reference for each path gives the corresponding six-path explanation by weighted addition. Exactness concerns the chosen logit contrast. Cross-field substitutions can be unrealistic, and feature contributions can cancel.

## 5. Experimental design and results

### 5.1. How much does continued branching buy?

[Experiment 110](../110.md) crosses 11 synthetic laws, four seeds and 17 configurations. Each fit uses 3,072 training observations with 12 independent uniform fields and 8,192 new test inputs. Evaluation integrates over the known Bernoulli response at each test input. Monte Carlo error in the inputs remains. The panel includes boundaries from the model's dictionary. We used the first nested-XOR replicate for debugging and the first branch-specific replicate for a script check. These are mechanism tests.

| Configuration | Mean expected log loss |
|---|---:|
| Axis, depth three | 0.476298 |
| Axis, depth four | 0.456709 |
| Stop after a multivariate test | 0.402986 |
| Allow multivariate tests only at the root | 0.402985 |
| Fixed maps, including summed and differenced columns | 0.399691 |
| Omit the complexity charge | 0.399892 |
| Compare candidates on the proposal rows | **0.398965** |
| All families and safeguards | 0.399232 |
| Earlier six-path CompactBoostSix | 0.426219 |

The full learner improved over the terminal restriction on nine laws. In each nested-XOR repetition its first tree recovered the intended root pair and both child fields. In all four branch-specific repetitions it recovered an axis root and the intended radial and oblique child supports. These checks cover structure, allowing different cut values. Removing parity increased mean loss by 0.026899. Removing radial, projection and product tests increased it by 0.014118, 0.004442 and 0.002212 respectively. A product at threshold zero can still express a two-way sign interaction away from ties.

The difference from the fixed dictionary was small. That ablation changes the charge when it removes a direction. The comparison block also failed to improve average loss. These results give little evidence that either gradient adaptation or holding out comparison rows explains most of the synthetic gain. Training took 3.23 CPU seconds per full fit versus 0.24 for its axis control.

### 5.2. Can the learner reach the richer class?

In [experiment 112](../112.md) we varied $u$ with $v=0.4-u$, used 12 signs and generated 4,096 noisy training responses per fit. Training columns are independently shuffled balanced signs to set the medians to zero. Test risk is the exact population expectation over all 4,096 sign vectors. Seven estimators run for 16 rounds at depth two on 16 seeds per setting. The two full learners differ only in the number of rows used for screening. Parentheses give repetitions below the theoretical floor for restricted sums.

| $u$ | Floor | Terminal | Separate corrections | Full, 256 rows | Full, 1,024 rows | Bayes |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.69315 | 0.69411 | 0.69451 | 0.69444 (0/16) | 0.68749 (1/16) | 0.32508 |
| 0.08 | 0.68029 | 0.68601 | 0.68754 | 0.57951 (14/16) | 0.50385 (16/16) | 0.44907 |
| 0.20 | 0.61086 | 0.61775 | 0.63941 | 0.53831 (16/16) | 0.52081 (16/16) | 0.50912 |

All 240 restricted fits satisfied the risk bound and had zero eight-way logit coefficient to numerical precision. All 495 quadruples were proposed in each tree. At $u=0$ every four-sign root has zero first-round population correlation with the residual. With root signal the standard learner often exploits conditional structure. Without it, exhaustive support coverage alone rarely suffices. At 100 active columns the opposite limitation applies. Proposition 3 gives only 0.04573% coverage in 768 lists of 512 supports. This extrapolation describes a specific depth-two distribution.

### 5.3. Previously examined real tasks

We used [26 public binary tasks](../holdout100/sources.md), with 151,341 rows in total, 214 to 20,000 per task. The [original split protocol](../holdout100/plan.md) keeps identical numerical profiles together and fits categorical indicators on the outer training rows. These tasks had already informed model development. All intervals below are descriptive, conditional on task selection and approximate independence of their effects.

In [111](../111.md) we compared five single-path methods on the first split, with at most 160 steps, patience 24 and refitting. Full GeometryBoost reached 0.445543 versus 0.446756 for its axis control and 0.447225 under terminal restriction. The earlier hybrid achieved 0.445003. All four adjusted intervals included zero. Of 10,695 internal nodes, 3,750 used multivariate predicates. Of these, 2,898 occurred below the root and 2,029 had at least one internal child. The distinction between encoded columns and fields mattered in 99 cases that used several indicators of the same field.

In [113](../113.md) we replaced just the fourth of six CompactBoostSix paths with a depth-three GeometryBoost path. Each method used six configurations, at most 768 steps per path, patience 50 and the same internal split. The five unchanged paths agreed in stopping lengths with the original archive. Joint normalization can change all weights. The new path received mean weight 0.212. Library controls use the common encoded matrix. We average three outer scores before giving equal weight to each task.

| Method | Log loss | ROC AUC | Training CPU seconds | Tasks won by GeometryBoostSix | Adjusted interval for loss difference |
|---|---:|---:|---:|---:|---:|
| GeometryBoostSix | **0.445099** | 0.73307 | 12.35 | — | — |
| Axis replacement | 0.445409 | 0.73247 | 5.75 | 21 | [−0.000660, +0.000039] |
| CompactBoostSix | 0.445127 | **0.73404** | 4.81 | 15 | [−0.000878, +0.000822] |
| CatBoost | 0.447990 | 0.73319 | 5.54 | 19 | [−0.007509, +0.001727] |
| LightGBM | 0.448266 | 0.72679 | 0.61 | 21 | [−0.006431, +0.000098] |
| XGBoost | 0.448053 | 0.72771 | 1.14 | 18 | [−0.006838, +0.000931] |

Intervals use paired task differences, the proposed method minus the comparator, with two-sided Student quantiles at level $1-0.05/6$. The sixth contrast compares the axis replacement with CompactBoostSix. Repeated splits do not increase the task count. The mean advantage over the axis replacement persisted after removing any single task. The advantage over CompactBoostSix changed sign under some deletions. On the 15 tasks with over 2,000 training rows the proposed model averaged 0.411518, behind all three libraries at 0.410991 to 0.411338. The six-configuration design leaves training costs unequal. Controls came from archived runs under different machine loads.

### 5.4. Accuracy of computation and stability under refitting

[Experiment 114](../114.md) matches 32 observations per task, two independently tuned fits and four shared training references. For all methods we use the same 32 permutation paths per observation to estimate field contributions. We measure the fraction of fields accounting for 90% of absolute attribution mass, the overlap of the two top-three sets divided by three, and the frequency with which masking the leading triple changes the absolute logit contrast more than a random triple. Four other references are reserved for masking. The [protocol](../external101/plan.md) specifies ties and degenerate cases.

| Method | Fraction of fields ↓ | Top-three overlap ↑ | Masking wins ↑ |
|---|---:|---:|---:|
| GeometryBoostSix | 57.85% | 87.62% | **64.01%** |
| CompactBoostSix | 57.44% | 88.14% | 63.48% |
| CatBoost | 58.90% | 88.70% | 63.77% |
| LightGBM | 56.28% | 89.22% | 63.45% |
| XGBoost | **55.74%** | **89.58%** | 62.32% |

A working non-inferiority check requires a one-sided upper bound on average harm below three percentage points, Bonferroni-adjusted over nine external comparisons or three internal comparisons. Four external and all three internal checks passed. None of the three external stability checks passed. Using the proposed model's exact group contributions instead yields 87.74% overlap. In 96 small games exhaustive evaluation of the entire ensemble agreed with the exact implementation to within $2.67\cdot10^{-15}$ per contribution. The tolerance has no user-study calibration.

## 6. Implications and limitations

The strongest evidence concerns the gap between a representation and the search needed to learn it. A useful first gate, adequate candidate coverage and a path budget that admits the union are separate requirements. Continued branching can matter even when the ability to model an individual interaction is shared. On the real panel the matched six-path change is economically small relative to its computational cost. The previous hybrid remains a competitive default.

A confirmatory comparison would need untouched sources, fixed CPU budgets as well as fixed configuration counts, sparse oblique boosting, a booster on an expanded fixed dictionary and native categorical controls. A direction-matched random control would isolate the covariance proposal. An informative next test would vary candidate coverage and root signal independently, recording survival through screening and final node selection. A separate human evaluation would be needed to relate field stability to actual understanding. The present results do not establish general superiority or human interpretability.

## Availability

The repository includes [code and protocols](reproduce.md), [task definitions](laws.md), [comparison to primary sources](related.md), individual-seed logs, aggregate tables and numerical tests. The [interactive viewer](../../results/110/GeometryBoost.html) shows the first tree of each synthetic example. Its decision slices represent a single update. The performance tables refer to complete fitted ensembles.
