# 248. Selective pooling of split rules and Newton jumps

[Estimator](../../src/boostpaths/pooled_paths/model.py) · [Level objective](../../src/boostpaths/pooled_paths/kernel.py) · [Scalar solver](../../src/boostpaths/pooled_paths/envelope.py) · [Development panel](pilot.py)

The strongest research question is whether a common threshold should be chosen **jointly with the parents that use it and the amount by which their predictions change**. Parents can instead stop or pay for an independently fitted rule. The closest precedents cover subset selection, shrinkage, the scalar optimization and the penalty path. Each substantially narrows the scope of a contribution.

## Sharing a rule across a subset

[Kohavi and Li, §§2–3](https://ijcai.org/proceedings/1995/0139.pdf#page=2) impose a common feature order across paths. [Prokhorenkova et al., CatBoost, §4, “Building a tree”](https://arxiv.org/pdf/1706.09516#page=6) describe the stronger symmetry of using the same split at a given depth. [Lou and Obukhov, Algorithm 2](https://yinlou.github.io/papers/lou-kdd17.pdf#page=3) revisit global split choices by backfitting. In PooledBoost sharing is local to one level and can resume after exceptions. Even the shared-only variant lets parents terminate. “Semi-oblivious” describes this limited symmetry. Local rules require routing information beyond a single vector of depth-wise tests.

A particularly close precursor is [Torralba, Murphy and Freeman, JointBoost, §§2.4–2.6, Eq. (8)](https://www.cs.ubc.ca/~murphyk/Papers/jointBoostPami07.pdf#page=5). It chooses a subset of classes to share a stump with common outputs, fits class-specific constants outside it and discusses exhaustive and greedy subset search. [Chapelle et al., Algorithm 1](https://www.cs.columbia.edu/~pks2103/pubs/multiboost.pdf#page=4) compare shared and task-specific additions during boosting. [Chen et al., TSGB, §4, Algorithm 1](https://arxiv.org/pdf/2108.07107#page=4) use adverse gains for individual tasks to trigger task-wise splitting. Here the groups arise from earlier fitted splits. Each parent can obtain a different local threshold or interaction on the very level where others share. Even an identical threshold can be used locally to escape coefficient coupling.

For fixed membership the quadratic penalty on departures from a common coefficient is standard in [Evgeniou and Pontil, problem (2.2) and Lemma 2.2](https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/evgeniou%2Bpontil-2004.pdf#page=3). [HEBART, §3](https://arxiv.org/pdf/2204.07207#page=4) models group-specific leaf effects hierarchically. [Agarwal et al., §3, Eqs. (3)–(4)](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=4) relate shrinkage along a fitted tree to ridge regression on orthogonal stumps. Study 248 couples signed jumps across disjoint parents during split selection. Common orientation matters. Reversing all participants merely reverses the fitted center, while reversing one changes its agreement with the others.

## An exact reduction to known truncated least squares

Freeze the current parents and the gradients and curvatures for this tree. For a common candidate with right indicator $R$, let $s_i=H_{iR}/H_i$, $z_i=G_{iR}-s_iG_i$, $v_i=H_i s_i(1-s_i)$ and $D_i=v_i+\lambda$. Here $G$ sums negative derivatives and $H$ sums curvatures. The increment before the learning rate is $(R-s_i)\delta_i$. Write $B_i$ for the outside score including the option to stop at zero. For an admissible cut, profiling the jump gives

$$
\max_{\delta_i}\{2z_i\delta_i-D_i\delta_i^2-\rho(\delta_i-\beta)^2\}
=C_i-\alpha_i(\beta-r_i)^2,\quad
C_i=z_i^2/D_i,\quad r_i=z_i/D_i,\quad \alpha_i=\rho D_i/(D_i+\rho).
$$

With $q_i=(C_i-B_i)_+$, the optimal level score for this cut equals

$$
\sum_i B_i+\sum_i q_i -
\min_{\beta}\sum_i\min\{\alpha_i(\beta-r_i)^2,q_i\}.
$$

Inadmissible parents contribute only $B_i$. At $\rho=0$ the minimized loss vanishes. As $\rho$ increases without bound participating jumps coincide, though centering remains parent-specific.

**The scalar algorithm has a direct precedent.** [Liu and Jiang, Proposition 3.2 and §3.3](https://arxiv.org/pdf/1608.00236#page=10), [Examples 3.5–3.6](https://arxiv.org/pdf/1608.00236#page=13) and [Algorithm S2](https://arxiv.org/pdf/1608.00236#page=30) already cover heterogeneous truncation, sorted endpoints, updating active quadratics and evaluating their unconstrained optima. For $\alpha_i,q_i>0$ the intervals have endpoints $r_i\pm\sqrt{q_i/\alpha_i}$. Even a vertex outside the current interval gives a lower bound on maximal gain, since dropping negative contributions and adding omitted positive ones can only help. The sweep encounters an optimal active set. The implementation uses a reduction tree to recompute centered quadratic summaries in $O(m\log m)$ total time and $O(m)$ scratch for one cut with $m$ parents. The full level also incurs histogram construction, local search and storage across the cut grid. Exactness concerns the finite candidate objective in real arithmetic. The implementation applies floating-point tolerances.

[Yang and Carlone, §V-A, Theorem 2](https://www.roboticsproceedings.org/rss15/p03.pdf#page=5) likewise optimize scalar truncated least squares by interval voting. The closest statistical analogues are [Maity, Sun and Banerjee, Eq. (2.3)](https://www.jmlr.org/papers/volume23/21-0739/21-0739.pdf#page=7) on robust aggregation of heterogeneous coefficients and [Okazaki and Kawano, Proposition 2 and Appendix A.3](https://link.springer.com/article/10.1007/s11222-024-10550-1) on multi-task clustering with a capped quadratic loss. The retained count is endogenous, unlike fixed-count [least trimmed squares, Eq. (4)](https://wis.kuleuven.be/stat/robust/papers/publications-1984/rousseeuwdanielsleroy-robustregressioninsurance-im.pdf#page=1). [SCOPE, §3.1](https://arxiv.org/pdf/2002.12606#page=7) uses dynamic programming to fuse categorical effects into potentially multiple groups. Here independent parent decisions reduce to one scalar center. There is no optimization over future descendants.

The tree-specific link is the **source of the cap**. With local rules enabled, let $L_i$ be the best individual gain net of any interaction fee and $P$ the exception price. Then $B_i=(L_i-P)_+$. The local axis search can match the common partition, so $L_i\ge C_i$ and

$$
0\le q_i\le\min(C_i,P).
$$

A parent whose local advantage reaches $P$ cannot strictly prefer sharing this cut. The total excess above the outside scores is bounded by $mP$. At zero price there is no strict gain from participation. The implementation waives the price for a lone active parent. This bound concerns the level objective only and gives no protection against corrupted training rows.

## A second precedent for the price path

For fixed parents, statistics, dictionaries, interaction fee and coupling, each assignment with $e$ charged exceptions yields an affine score after optimizing its coefficients. The upper envelope $\max_e(A_e-eP)$ has at most $m+1$ linear pieces. This is the maximization counterpart of [Haynes, Eckley and Fearnhead, CROPS, §§3.1–3.4, Theorem 3.1, Eq. (3.3) and Algorithm 2](https://arxiv.org/pdf/1412.3617#page=9). Solve at the endpoints and query the crossing of their distinct optimal lines. Strict improvement there requires subdivision. Equality certifies the two pieces. A consistent tie convention can select the smallest count. The path recovers the optimal value and exposed intervals, potentially missing assignments tied only at one point. Counts are nonincreasing. The exceptional sets need not be nested. Regrowing preceding levels changes the problem.

## Attribution of any empirical gains

Within this project [165](../fork165/related.md) assigned parents to a limited menu of rules, [214](../214.md) and [216](../216.md) shared coefficients across parent maps, and [241](../hinge241/related.md) allowed conditional threshold changes. The four corners and diagonal already appear in [Interaction Forests, §§3.2.4–3.2.5](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=10). Studies [243](../canopy243/related.md) and [245](../245.md) supply the local search machinery. Anchoring the pair at the best axis can miss an XOR with weak marginal effects. No exhaustive pair-search claim follows.

The [development pilot reusing study 247](pilot.py) preceded the final quadratic logit penalty $\gamma(f-f_0)^2/2$ per row, where $\gamma=0.05/\sqrt{n}$ and $f_0$ is the initial log odds. Stopping uses ordinary validation log loss. The final joint profile uses $\lambda=6$, $\rho=4\lambda$, $P=12\log(\max(2,p))$ and an additional interaction fee of $2\log(5\max(1,p-1))$ for $p$ columns. These are tuning choices without a multiple-testing guarantee. A credible evaluation should isolate the effects of each design choice.

1. Hold that penalty, ridge, depth, rate, bins and stopping fixed across `shared`, `pooled`, `axis` and `joint`. Repeat `joint` without logit stabilization.
2. Within `joint` compare zero coupling, finite coupling and hard equality. Compare zero price and the selected price. Select a threshold by uncoupled gain and only then pool as a control for joint selection.
3. Compare symmetric and locally grown trees under matched tuning and CPU budgets. Report participation, exceptions, stops, interaction frequency and losses by independent source. Test sign reversals and heterogeneous jump sizes directly. Reserve claims of predictive improvement for untouched data.

The defensible contribution to investigate is a level-wise reduction combining endogenous outside scores, oriented jumps and selective threshold sharing. Neither the scalar sweep nor the penalty-path recursion establishes priority.
