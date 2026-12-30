# 127. Choosing a shared refinement by transfer of a child contrast

[Protocol](plan.md) · [Experiment](run.py) · [Estimator](../../src/boostpaths/adaptive_split.py) · [Numerical kernel](../../src/boostpaths/adaptive_kernel.py) · [Independent tests](../../tests/test_adaptive127.py)

The strongest research question is whether **a difference between children estimated on one set of rows remains useful on a second set after centering separately within its parents**. In AdaptiveSplitBoost this comparison selects one predicate shared across a level and sets a common attenuation for its refinements. A pair of sign predicates can compete for the first two levels, leaving room for further refinements. Individual ingredients have close precedents. The comparisons below identify what would have to be demonstrated for the combination to merit a separate claim.

## What is regularized?

Freeze one boosting round and one current partition. Write $g_i=y_i-p_i$, $h_i=\max(10^{-6},p_i(1-p_i))$. Within parent $P$ and row block $D$ let $b_i$ be the indicator for the proposed right child. Use $G_L,H_L,G_R,H_R$ for sums of $g,h$ in the two children on that block. For $H=H_L+H_R>0$ define

$$
\pi_D=H_R/H,\quad z_{Di}=1\{i\in P\}(b_i-\pi_D),\quad
U_D=\sum_{i\in D}g_i z_{Di}=\frac{H_LG_R-H_RG_L}{H},
\qquad V_D=\sum_{i\in D}h_i z_{Di}^2=\frac{H_LH_R}{H}.
$$

The slope $c$ is the **difference** between the two logit increments. Their values are $-\pi_Dc$ and $(1-\pi_D)c$. The indicator is centered but has squared norm $V_D$, which need not equal one. This scaling matters because ridge penalizes the child difference. With two positive child masses,

$$
\widehat c_D=\frac{U_D}{V_D+\lambda}
=\frac{V_D}{V_D+\lambda}\left(\frac{G_R}{H_R}-\frac{G_L}{H_L}\right).
$$

At fixed parent mass, imbalance reduces $V_D$ and makes shrinkage stronger. If one child is empty the kernel uses zero moments. For the screen, both Hessian masses must exceed $10^{-10}$ in at least one parent. The score sums $U_A^2/(V_A+\lambda)$ over eligible parents. It equals twice the optimum of the unrestricted quadratic $Uc-(V+\lambda)c^2/2$. Subsequent checks clip the slope to $[-8,8]$.

Three precedents substantially narrow the space for novelty.

* [Sigrist, Eq. 14](https://arxiv.org/pdf/1808.03064) derives Newton boosting as weighted least squares on the working response $g/h$. For $\lambda=0$ the expression $U^2/V$ is exactly $G_L^2/H_L+G_R^2/H_R-(G_L+G_R)^2/H$. This is twice the unpenalized split improvement in [Chen and Guestrin, XGBoost, Eq. 7](https://arxiv.org/pdf/1603.02754), before any structural charge. Penalizing the contrast changes the criterion. XGBoost puts ridge separately into the parent and child denominators.
* [Agarwal et al., Hierarchical Shrinkage, ICML 2022, Eqs. 1–3 and Theorem 1](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf) express a tree in terms of local stumps and shrink child-minus-parent increments using the parent sample count. [MDI+, §3.1](https://arxiv.org/pdf/2307.01932) gives the stump regression representation explicitly. Up to sign, their count-based stump equals the centered bit divided by $\sqrt{\pi(1-\pi)}$ for uniform weights. With Hessian weighting the analogous stump has squared norm $H$. A constant ridge on that normalized representation yields $H/(H+\lambda)$, in contrast to $V/(V+\lambda)$ here. This is a direct ablation of the parameterization.
* [Loecher et al., 2026, Algorithm 1](https://doi.org/10.1088/2632-2153/aea39d) adapt hierarchical shrinkage using entropy or permutation evidence of overfitting. [LightGBM 4.6, `path_smooth`](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#path_smooth) blends a node output with its already smoothed parent using the child's sample count. Adaptive, recursive regularization of boosted trees has a direct software precedent. The centered sibling update here instead leaves the parent mean unchanged under the same Hessian measure before terminal clipping.

**What orthogonality buys.** On any one block, with fixed $h$ and the same centering measure at every level, a split vector is orthogonal to every function constant on its parent. Disjoint supports and nesting therefore give mutual orthogonality of all nonzero split vectors within a tree. For a fixed structure the quadratic optimization separates into independent ridge problems for the intercept and the sibling contrasts. Adding a child contrast cannot alter the fitted parent mean on that block. With no ridge, clipping or attenuation the sum telescopes to the unrestricted Newton fit on each populated terminal cell. Orthogonality does not require independence of the input columns.

The result is local to one measure and one boosting round. The implementation uses pooled centering for the fitted tree, and applies a final clip to $[-4,4]$ before multiplying by the learning rate. For example, increments $(-6,2)$ with masses $(1,3)$ have zero weighted mean. Clipping yields $(-4,2)$ with weighted mean $1/2$. This geometric property also differs from [Neyman orthogonality, Chernozhukov et al., Eq. 1.8](https://arxiv.org/pdf/1608.00060), a derivative condition on a population moment with respect to nuisance parameters.

## What is tested on the comparison block?

The implementation draws up to 16,384 rows per round, with about 70% in $A$ and the remainder in $B$. Each family nominates its best shared threshold on $A$. For each parent use the clipped slope $c_P$ fitted on $A$, then recompute $U_{BP},V_{BP}$ on $B$. Before the arity charge the comparison and attenuation use

$$
L=\sum_P c_P U_{BP},\qquad E=\sum_P c_P^2 V_{BP},\qquad
J=L-E/2,\qquad
r=1-\rho+\rho\operatorname{clip}_{[0,1]}\frac{L}{1+E},
$$

where $\rho$ is `shrink`. The comparison uses the unattenuated slope. The clipped ratio is the exact maximizer over $a\in[0,1]$ of $aL-(E+1)a^2/2$, a one-parameter ridge fit to the transferred refinement. Interpolating with one controls its influence. The selected increments are recomputed on $A\cup B$ and multiplied by $r$. Their coefficients can differ from the ones used to calculate $J$. If the guard is disabled or $|B|<8$, both scoring and attenuation use the moments of $A$.

**Why recentering changes the question.** A fixed prediction from $A$ would use $c_P(b_i-\pi_A)$ on $B$. The checked refinement uses $c_P(b_i-\pi_B)$. Set $\delta_P=c_P(\pi_B-\pi_A)$. Orthogonality on $B$ gives the exact difference in quadratic improvements

$$
J_{\rm fixed}-J_{\rm centered}
=\sum_P\left[\delta_P G_{BP}-\tfrac12\delta_P^2 H_{BP}\right].
$$

This removes a parent offset caused by a change in child proportions. The sign of this correction varies. A useful stress test shifts child frequencies while preserving slopes, then independently changes parent offsets. A split with only one child represented in $B$ contributes zero to the centered check there. It can still receive a pooled slope. If every candidate has negative penalized gain, the kernel can still take the best available one. A no-change candidate would be a distinct variant. The local Hessian quadratic alone gives no finite-step guarantee for logistic loss.

### Prior work on validation and selection

| Precedent | Overlap and distinction |
|---|---|
| [Yıldız and Alpaydın, Model Selection in Omnivariate Decision Trees, ECML 2005](https://www.cmpe.boun.edu.tr/~ethem/files/papers/yildiz_ecml05.pdf) | Cross-validation, AIC and BIC already select among univariate, linear and quadratic tests at a node. Here all parents at a level share one test, while each parent estimates its own slope. |
| [Painsky and Rosset, ALOOF](https://arxiv.org/pdf/1512.03444) and [Adler and Painsky, CVB, §3](https://arxiv.org/pdf/2109.05468) | Leave-one-out and fold-based selection already rank split variables using performance on excluded examples, including for boosted trees. The current competition compares family nominees using a single split. |
| [Zhang, Zhang and Li, UnbiasedGBM, IJCAI 2023, p. 5](https://ijcai.org/proceedings/2023/0515.pdf) | A particularly close antecedent. Each feature nominates a split on one block, a second block selects the feature, and a third assesses stopping. In 127 the same comparison rows determine the winner and attenuation. There is no separate stopping block. |

Use **disjoint rows within a round** as the operational description. [Wager and Athey, §2](https://arxiv.org/pdf/1510.04342) separate placement of splits from estimation within leaves for honest trees. Here the intercept uses training responses, the current predictions can depend on previous uses of $B$, earlier choices in the same tree use $B$, and the final pooled fit includes $B$. Even the first paired nomination uses gradients evaluated at the full-sample intercept. Adaptive use of validation feedback is a recognized source of overfitting [Dwork et al.](https://arxiv.org/abs/1506.02629). A clean assessment would freeze all paths and nominees independently of a fresh block, then measure the exact loss of the selected, pooled and clipped update on another untouched block.

## Symmetric trees, feature maps and the opening pair

[CatBoost, §4](https://arxiv.org/pdf/1706.09516) and [Lou and Obukhov, BDT](https://yinlou.github.io/papers/lou-kdd17.pdf) already boost trees with shared tests at each depth. BDT also revisits earlier choices. Multivariate predicates in a shared table have substantial precedent. [Boosted random ferns, Eqs. 1–2](https://www.iri.upc.edu/files/scidoc/1322-Bootstrapping-boosted-random-Ferns-for-discriminative-and-efficient-object-classification.pdf) combine binary comparisons of pairs of feature coordinates into one lookup address. [NODE, §3](https://arxiv.org/pdf/1909.06312) uses a differentiable oblivious tree with sparse feature selection. These substantially precede claims about multivariate tests or continuing beyond such tests in a symmetric tree.

The ordinary map pool comprises sparse sums and differences, squared radii, products and sign parities of orders two through four, alongside axis thresholds. [SPORF, Algorithms 1–2](https://jmlr.org/papers/volume21/18-664/18-664.pdf) already uses sparse signed projections. [YDF's gradient boosting learner](https://ydf.readthedocs.io/en/latest/py_api/GradientBoostedTreesLearner/) can explicitly include axis tests with sparse oblique tests. [Behzadimanesh et al., 2026](https://doi.org/10.1007/s10618-026-01241-8) learn sparse oblique rule conditions by weighted logistic regression. The ordinary maps of 127 are fixed after preprocessing. Adaptive selection is over levels, maps and cuts. An axis learner on the identical expanded matrix controls for the contribution of the dictionary.

[Kégl and Busa-Fekete, ICML 2009, §2.3](https://icml.cc/Conferences/2009/papers/231.pdf) already boost products and transform labels while fitting a factor. [Experiment 115](../joint115/related.md) introduced the project's guided sign search. In 127 the initial nomination compares pairs of **sign predicates only**. It is offered again at subsequent roots. Ordinary map replay preserves selected map identities from the previous round and searches cuts anew. Turning replay off leaves the opening pair available. The [120 guarantee](../certify120/theory.md) has a specific design, dictionary and ridge, while [125](../coverage125/plan.md) addresses the guided proposals. Neither yields a guarantee of pair acceptance in 127.

For a fixed ordered pair the two level scores before attenuation add because both are centered on the same comparison measure. The opening bid subtracts the penalty times the sum of both arities. A single test pays the penalty times its arity minus one. When the pair wins, the first recorded gain already includes the second. Summing both recorded gains would double count that second contribution. The pair is judged against a one-level alternative, so an equal-depth comparison is especially important. Reversing the pair leaves the unrestricted four-cell model unchanged but can change the penalized, attenuated fit.

## Depth weighting and the next controls

The current factors are fitted separately for each level. There is no power law in depth. Let $F_d$ be the prefix through level $d$ with the same pooled slopes, before attenuation and final clipping. For common level factors $r_1,\ldots,r_D$,

$$
F_0+\sum_{d=1}^D r_d(F_d-F_{d-1})
=(1-r_1)F_0+\sum_{d=1}^{D-1}(r_d-r_{d+1})F_d+r_DF_D.
$$

The displayed weights form a convex mixture exactly when $1\ge r_1\ge\cdots\ge r_D\ge0$. This telescoping argument also appears in [Loecher et al., Appendix A](https://doi.org/10.1088/2632-2153/aea39d). An uninformative root followed by a strong parity refinement can make $r_2>r_1$. Enforcing monotonicity would change the mechanism. A power schedule such as $r_d=d^{-\beta}$ for $\beta\ge0$ is a useful fixed control. [BART, Eq. 7](https://arxiv.org/pdf/0806.3286) uses a depth power for split probabilities. [WildWood](https://arxiv.org/pdf/2109.08010) combines subtrees using out-of-bag exponential weights. Internally, [`pool_depth`](../../src/boostpaths/compact_kernel.py) mixes separately fitted Newton prefixes and [116](../six116/projection.md) reorders the partition by column agreement before smoothing.

The existing 127 arms address geometry, opening pairs, reuse of comparison data, shrinkage, map replay and the arity charge on matched synthetic draws. Four additional comparisons would isolate the strongest alternatives.

1. **Regularization.** Keep splits fixed, comparing ordinary leaf ridge, parent-count shrinkage, Hessian-normalized stumps and the child-difference penalty. Repeat with split search enabled to measure the downstream selection effect.
2. **Transfer.** Compare $A$-fixed and $B$-centered checks, independently varying the source of the attenuation factor. The existing `reuse` arm changes both. Include a no-change option and an exact logistic-loss check at the applied learning rate.
3. **Geometry.** Compare the opening pair with the best sequential two-level prefix, both pair orders and the [126 coordinate search](../backfit126/plan.md) on the same bank. Include a terminal-after-multivariate control. A continuation count alone cannot show whether the continuation helped.
4. **External validity.** Compare the expanded matrix on a symmetric booster, YDF with both split families and LightGBM with tuned path smoothing. Match tuning budgets and report CPU, memory, prediction latency and attribution time. The eight-field cap permits exact fixed-reference games. Their numerical efficiency check alone says little about concentration, stability across fits or usefulness to a person.
