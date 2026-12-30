# When does it pay to search beyond a tree in gradient boosting?

*Working manuscript · PulseBoost · Studies 076–084*

## Abstract

A greedy tree may overlook a predictive interaction when its constituent variables have little marginal signal. Searching for projections and higher-order interactions at every boosting step is expensive. We propose PulseBoost, a binary classifier that decides how much of a tree to retain and how much of one additional function to add. It compares candidates on rows omitted from their current construction and increases the interval between searches after unsuccessful attempts. We give a two-dimensional optimizer, a conditional one-step bound for independent labels, and a diagnostic that separates the probability of proposing an interaction from that of ranking it correctly. In a retrospective study of 56 datasets, intermittent search used 39% less mean training CPU time than searching at every step. On 22 additional datasets, replacing one of two tree trajectories with a hybrid trajectory lowered average log loss by 0.00215 (paired 95% interval 0.00029 to 0.00400). Mean loss was also lower than that of the three library comparators, but each multiplicity-adjusted interval included zero. A separate attribution audit identified large feature-level errors from propagating local slopes through recurrent updates. Replaying the trajectory on perturbed inputs substantially reduced those errors. Our findings identify a regime of useful hybrid updates and a severe limitation of uniform interaction search on wide tables.

## 1. Motivation and scope

A single partition may encode an abrupt threshold efficiently and approximate a smooth trend poorly. A projection may capture the trend but miss the discontinuity. This raises two questions. Should an additional function compete for the entire learning step? At what frequency is the search worth repeating?

Heterogeneous base learners have a substantial literature. [KTBoost](https://link.springer.com/article/10.1007/s11063-021-10434-9) selects a tree or a kernel update by empirical risk. [SnapBoost](https://proceedings.neurips.cc/paper/2020/hash/7fd3b80fb1884e2927df46a7139bb8bf-Abstract.html) randomizes the base learner class. [UnbiasedGBM](https://www.ijcai.org/proceedings/2023/0515.pdf) separates selection stages in tree construction. Neural updates and explicit sparse interactions also have precedents in [GrowNet](https://arxiv.org/abs/2002.07971) and [boosting sparse parity functions](https://ojs.aaai.org/index.php/AAAI/article/download/9020/8879). Our contribution under investigation is the combination of two independent step coefficients, an intermittent search policy, and a matched comparison with a protected tree trajectory. We make no priority claim for the base learner families or concentration arguments.

## 2. Procedure

Write $F$ for the current logits. At each step sample at most 16,384 observations without replacement. Use 70% to fit an oblivious tree to the Newton residuals on a random 80% of active columns. Each leaf has a ridge-regularized Newton update clipped to $[-4,4]$. The remaining sampled rows compare this particular tree with an augmented version whenever a search is due.

On search iterations the construction rows also yield up to eight scalar alternatives. A regularized linear projection over at most 48 standardized coordinates defines a linear function and three tanh functions with current-logit coefficients $0,1/2,-1/2$. Extreme eigenvectors of a residual-weighted covariance matrix define a tanh of the difference of two squared projections. Products of signs at approximately balanced thresholds provide an independent candidate of each order two to four. At most 96 groups per order compete on a screen of at most 768 rows. Each alternative receives a fitted intercept and a regularized Newton slope on the construction rows. Full details are in the [dictionary specification](../hybrid071/model.md) and [code](../../src/boostpaths/pulse.py).

Let $b=F+u$ denote the tree reference, with $u=0.07T$. For the $j$th alternative let $v_j=0.35H_j$ and $D_j=[-u,v_j]$. The search maximizes

$$
B_j(a)=(D_ja)^\top(y-\sigma(b))-\tfrac12\|D_ja\|_q^2-\gamma\|D_ja\|_q,
\qquad a\in[0,1]^2,
$$

where $\|d\|_q^2=\sum_i q_i d_i^2$, $q_i=\tanh(b_i/2)/(2b_i)$ with $q_i=1/4$ at zero, and $\gamma=0.9$. The update is $b+D_ja$. Zero is always feasible. A positive second coefficient triggers a new search on the next step. Otherwise the interval doubles to a maximum of 16. The first step always probes. Trees continue to be fitted between searches.

Two logit paths are fitted. A separate depth-six tree path with leaf penalty 3 provides an alternative to the depth-four hybrid with leaf penalty 6. Both use a maximum of 768 steps and stop searching for a horizon after 50 non-improving steps on an inner validation set. We use validation likelihood weights over observed prefixes with a prior proportional to $1/(20+t)$ normalized within each path. The weighted median determines each refit length. Path marginal weights combine the full-data refits in logit space. The same selection rule applies to the two configurations of each library and to the two-tree control.

## 3. Analysis

**Proposition 1.** At a fixed step, every feasible value of $B_j$ lower-bounds the observed reduction in summed logistic loss relative to $b$. The maximum can be found by testing one unconstrained candidate and four edges per proposal.

The quadratic tangent majorizer of the logistic cumulant gives the inequality before the nonnegative norm charge is subtracted. Whiten the two coefficients with the Gram matrix $D_j^\top\operatorname{diag}(q)D_j$. In these coordinates the unconstrained solution is radial soft thresholding. A constrained maximizer either coincides with that solution or lies on an edge. At singularity a null direction reduces the objective to a linear function on a segment reaching the boundary. The [mathematical supplement](method.md) provides the formulas, complexity and edge solver.

**Proposition 2.** Suppose all logits and proposals are fixed before obtaining independent Bernoulli labels with true means $p_i$. Set $q_i=1/4$ and $\gamma=\sqrt w$, with $w>2$ satisfying $w-2-2\log(w/2)=2\log(K/\alpha)$ for $K$ proposals. With probability at least $1-\alpha$ the bound holds simultaneously for the expected gain of every feasible coefficient pair.

The random error in gain for displacement $d$ is exactly $d^\top(Y-p)$. Only the projection of label noise onto each proposal plane enters. The [rank-two proof](method.md) applies a Gaussian moment argument of the type developed by [Hsu, Kakade and Zhang](https://arxiv.org/abs/1110.2842). Regular training reuses labels, including in its initial logit. It has only the empirical bound in Proposition 1. In a [fixed-state experiment](../../results/076/trial.csv) with 122,880 fresh label draws the theoretical rule chose a change in 37.73% of cases and recorded no decreases in expected quality relative to the tree. The empirical rule changed 93.52% of steps and increased expected loss in 8.87%. The latter nevertheless achieved greater average expected gain, 0.02107 versus 0.01776 per observation.

## 4. Evaluation

We selected the default penalty and scale using [53 previously studied datasets](../../results/076/tuning.csv). We separated all remaining analyses by data provenance. The [retrospective panel](../077.md) includes the other 56 datasets from an earlier study. The [additional panel](../validation078/sources.md) contains 22 tasks from OpenML, UCI and Rdatasets, including two simulations, totaling 216,632 observations. Its [protocol](../../results/078/protocol.json) was hashed locally before training. It has no independent timestamp or external registration.

Three outer splits per task share training and test rows across methods. Identical feature profiles stay together. For the additional panel, one-hot encoders are fitted on the outer training split. We use the same numeric matrix for all methods. The main estimand is the mean of within-task mean log losses, with equal task weights. Paired intervals use tasks as units. Three library comparisons use Bonferroni-adjusted two-sided 98.33% t intervals. A separate matched tree comparison uses a 95% interval. The decision requires a negative upper endpoint and a negative mean difference after dropping any one task.

### Additional panel

| Method | Log loss | PulseBoost minus comparator | Interval | PulseBoost wins | ROC AUC | Mean CPU s |
|---|---:|---:|---:|---:|---:|---:|
| PulseBoost | 0.394516 | | | | 0.78853 | 1.780 |
| Tree control | 0.396661 | −0.002145 | [−0.004002, −0.000288] | 15/22 | 0.78575 | 1.117 |
| CatBoost | 0.396983 | −0.002467 | [−0.008597, 0.003663] | 11/22 | 0.79024 | 3.114 |
| LightGBM | 0.398275 | −0.003758 | [−0.007870, 0.000353] | 15/22 | 0.78188 | 0.413 |
| XGBoost | 0.397342 | −0.002826 | [−0.005878, 0.000226] | 15/22 | 0.78313 | 0.693 |

The matched tree comparison passed the decision rule. No library comparison did. CatBoost achieved the highest mean AUC. The climate simulation accounted for 79% of the total loss difference against CatBoost. A post hoc analysis dropping both simulations reduced that difference to −0.000657. Source selection was manual and the tasks have related themes. The intervals describe variation within a limited panel.

A [secondary comparison](../../results/078/cost.csv) allowed repeated fits up to a shared CPU ceiling based on the slowest initial fit, with at most 16 attempts and recorded discarded overruns. PulseBoost averaged 0.393326 loss with 2.27 accepted members. The best comparator averaged 0.396243. All paired intervals then included zero. The test excluded inference costs. The predicted probabilities, splits, weights and logit hashes were reproduced with the recorded attempt counts.

The [six-configuration sensitivity analysis](../083.md) retained the same ordering of PulseBoost versus the libraries by mean loss on both panels. On the additional panel PulseBoost averaged 0.394629, compared with 0.397162 for CatBoost, 0.397090 for LightGBM and 0.397926 for XGBoost. The broader grid reused the same sources and was designed after observing the main results.

### Mechanism and scale

On the 56 retrospective tasks, intermittent search averaged 0.850 CPU seconds versus 1.396 for per-step search. Corresponding losses were 0.434723 and 0.435490. The interval for their difference included zero. Suppressing recurrent inputs actually reduced mean loss to 0.433347. The data support a cost benefit, with uncertain contributions from individual changes.

The [mechanism experiments](../../results/077/mechanisms.csv) identify large effects in specific regimes. On balanced four-way interactions removing products increased expected loss from 0.39126 to 0.68245. On a rotated two-way interaction removing projections increased it from 0.42863 to 0.55102. Shifted thresholds largely erased the advantage. At 80 columns, uniform sampling of 96 four-way groups has only a 0.0061% chance of including a particular group on the first search. In [controlled inclusion experiments](../084.md) the first screen ranked the correct group highest in 64 of 64 balanced cases at that width, but only 8 of 64 cases with shifted thresholds. These measurements separate discovery from ranking and precede the choice against a tree.

On a [purpose-built 16-column mixture](../080.md), a single 64-step hybrid path trained on a million observations in 11.23 CPU seconds with peak process memory of 638 MiB. This excludes validation and refitting. A [packed CPU predictor](../082.md) accelerated large-batch scoring by a median factor of 3.91 across nine hybrid fits. The maximum absolute probability change across all 18 hybrid and tree fits was below $7\times10^{-16}$.

## 5. Explanation audit

A [common attribution game](../079.md) used the same reference rows and feature orders for all methods on 20 development tasks. Original categorical fields were changed as units. The underlying choice of game matters, as discussed by [Sundararajan and Najmi](https://proceedings.mlr.press/v119/sundararajan20b.html). After two complete fits the mean overlap of the top three features was 87.29% for PulseBoost, 85.83% for CatBoost, 87.71% for LightGBM and 87.76% for XGBoost. Covering 90% of absolute attribution required 51.16% of fields for PulseBoost, compared with 45.80% for LightGBM. These are computational diagnostics. We did not measure human understanding.

The most discrepant case showed that an exactly additive secant explanation can assign large offsetting errors to recurrent features. We enumerated 10,002,432 coalition evaluations over two fits of this task. The [revised explainer](../081.md) computes grouped tree, product and linear contributions exactly and replays the true trajectory to evaluate remaining nonlinear terms. This uses Shapley linearity and a known additive component, related to [control variates for Shapley estimation](https://arxiv.org/abs/2310.07672). The original explanation differed from the exact game by 160.82% in relative L1 error averaged over fits. Using 64 pairs of antithetic orders per reference reduced this to 3.78%. A direct permutation estimate using the same orders yielded 3.85%. Most of the accuracy gain comes from evaluating the correct game. Decomposition reduced elapsed time from 0.549 to 0.346 seconds per 32 queries. This analysis was triggered by an observed failure and requires replication elsewhere.

## 6. Scope of the evidence

The most defensible conclusion is that a hybrid path can improve a matched tree ensemble on a specific collection of binary tasks. The results leave open superiority to highly tuned libraries, behavior with native categorical handling, robustness to distribution shifts and equal human interpretability. A submission should include direct empirical comparisons with the closest heterogeneous boosting methods, a larger independently selected benchmark with a fixed tuning budget, and independent reproduction. The present draft and its [mathematical supplement](method.md) concern one integrated study. They do not establish priority, publication rank or acceptance.
