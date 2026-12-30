# When should a boosting step depart from a tree?

*Working research draft · BoostPaths studies 071–075 · Binary classification*

## Abstract

A tree learner can miss a high-order interaction when no single split is informative. A projection that solves this problem can also displace useful tree updates. We study the decision to replace an already fitted step. ContrastBoost scores the difference between competing logit updates on observations omitted from their current construction. It optimizes a penalized quadratic lower bound over a continuous mixing coefficient. We derive a simultaneous one-step certificate for fresh independent labels and a computable bound on regret within the proposed dictionary. The usual training path reuses observations and does not inherit this guarantee. A second estimator, PathContrastBoost, preserves a separate tree path. In controlled experiments it reduced mean expected log loss on four-way parity from 0.6825 for its tree-only counterpart to 0.3944. On 84 previously studied datasets it improved average log loss against three library controls. With a shared training CPU ceiling, repeated fits of its own tree-only control averaged lower loss. On 25 additional sources the primary procedure won 17, 17 and 19 paired dataset comparisons against CatBoost, LightGBM and XGBoost. All three intervals for the mean difference included zero. These results identify a useful regime for explicit interactions and a limitation of per-step selection under a computational constraint.

## 1. Research question and prior art

For a fixed prefix, what evidence justifies replacing a proposed tree with a structurally different correction? In [KTBoost](https://arxiv.org/abs/1902.03999) the choice is between a tree and a kernel function. [SnapBoost](https://proceedings.neurips.cc/paper/2020/hash/7fd3b80fb1884e2927df46a7139bb8bf-Abstract.html) samples a base class as part of heterogeneous Newton boosting. [UnbiasedGBM](https://ijcai.org/proceedings/2023/515) separates estimation and selection when evaluating splits. Other relevant ideas include [boosting sparse parity functions](https://ojs.aaai.org/index.php/AAAI/article/download/9020/8879), [principal Hessian directions](https://doi.org/10.1080/01621459.1992.10476258) and [neural boosting](https://arxiv.org/abs/2002.07971).

We evaluate a particular combination of a tree-relative decision, continuous replacement and validation-weighted paths. We measure conditional improvement at a fixed state, terminal predictive risk, and risk after allocating comparable training time. A step can predict a known interaction well and still be too costly to justify on a general benchmark. The [literature audit](../hybrid071/related.md) is targeted. A claim of first publication would require a wider search and direct comparisons with the closest algorithms.

## 2. Procedure

Write $A(z)=\log(1+\exp z)$ and $\ell(y,z)=A(z)-yz$. At each step keep the current logit $F$ fixed. Use a random sample of at most 16,384 training rows, allocating the first 70% to construction. Fit an oblivious histogram tree $T$ using Newton leaf values with ridge shrinkage. Propose at most eight scalar alternatives $h_j$ on the same construction rows.

* A regularized linear Newton direction and three tanh transforms use up to 48 standardized coordinates. Two transforms also take the current logit with a coefficient of either $-1/2$ or $1/2$.
* A tanh of the difference of two squared projections uses the extreme eigenvectors of a residual-weighted covariance matrix.
* Three sign products represent orders two, three and four. Each order receives up to 96 probes independently of the scores at lower orders. Balanced empirical thresholds limit the search and can miss displaced interactions.

Each scalar response is centered with respect to the logistic Hessian. A regularized Newton slope and intercept are then fitted on construction rows. On the remaining rows define $b=F+\eta T$ and $d_j=\eta(h_j-T)$. The selected update is $b+s d_j$, where $0\le s\le1$. Identical generators and a distinct random stream for the tree allow matched ablations. The [specification](../hybrid071/model.md) and [implementation](../../src/boostpaths/contrast.py) give all caps, normalizations and tie rules.

For an idealized example take $X\sim N(0,I)$, orthonormal $u,v$ and the label indicating opposite signs of $u^\top X$ and $v^\top X$, flipped independently with probability $\epsilon$. By independence and $\mathbb E|N(0,1)|=\sqrt{2/\pi}$,

$$
\mathbb E[(Y-1/2)XX^\top]=-\frac{1-2\epsilon}{\pi}(uv^\top+vu^\top).
$$

The extreme directions are proportional to $u+v$ and $u-v$. The difference of their squared normalized projections recovers the product up to sign and scale. The matrix vanishes for balanced parity of three or more independent axes. This explains why the sign-product generator has a separate role. Empirical scaling, clipping, finite samples and later residuals limit this argument.

## 3. A conditional certificate for continuous replacement

Consider a single independent evaluation block of fixed features with conditionally independent $Y_i\sim\mathrm{Bernoulli}(p_i)$. Freeze $b$ and all $K\ge1$ changes before drawing these labels. All gains in this section are sums. Define

$$
q(z)=\frac{\tanh(z/2)}{2z},\quad q(0)=1/4,\qquad
S_j=d_j^\top(Y-\sigma(b)),\quad V_j=\sum_i q(b_i)d_{ji}^2.
$$

With a nonnegative charge $c_j$, maximize

$$
B_j(s)=s(S_j-c_j)-s^2 V_j/2.
$$

For $V_j>0$ the optimal share is $\operatorname{clip}_{[0,1]}((S_j-c_j)/V_j)$. Use zero for a zero direction or no positive gain. Denote the maximizing pair by $(\hat j,\hat s)$. Write $\widehat G_j(s)$ for the observed loss at $b$ minus that at $b+s d_j$, and $G_j(s)$ for this contrast with $Y$ replaced by $p$.

**Proposition.** Set $c_j=\|d_j\|_2\sqrt{\log(2K/\alpha)/2}$ for $0<\alpha<1$. With conditional probability at least $1-\alpha$, simultaneously for every $j$ and every $s\in[0,1]$,

$$
 B_j(s)\ \le\ L_j(s):=\widehat G_j(s)-s c_j
 \ \le\ G_j(s)\ \le\ U_j(s):=\widehat G_j(s)+s c_j.
$$

Consequently $G_{\hat j}(\hat s)\ge0$. If $(j^*,s^*)$ maximizes $G$ over this same dictionary, its advantage over the selection is bounded by

$$
0\le G_{j^*}(s^*)-G_{\hat j}(\hat s)
\le \max_{j,s}U_j(s)-L_{\hat j}(\hat s).
$$

There is also a comparator-specific bound $2s^*c_{j^*}+E_{j^*}(s^*)$, where $E_j(s)=L_j(s)-B_j(s)\ge0$ is deterministic given the frozen design.

**Proof.** The function $\log(2\cosh(\sqrt u/2))$ is concave in $u\ge0$. Its derivative is $q(\sqrt u)/2$ and decreases because $\tanh t/t$ decreases for positive $t$. The tangent at $u=b_i^2$ yields the [Jaakkola–Jordan quadratic bound](https://proceedings.mlr.press/r1/jaakkola97a.html)

$$
A(b_i+x)\le A(b_i)+\sigma(b_i)x+q(b_i)x^2/2.
$$

Thus $\widehat G_j(s)\ge s S_j-s^2V_j/2$ for every label realization. The difference $\widehat G_j(s)-G_j(s)=s d_j^\top(Y-p)$ is linear in $s$. For each nonzero direction Hoeffding's inequality bounds the probability that its absolute slope exceeds $c_j$ by $\alpha/K$. A union bound over directions suffices for the continuum of shares. The zero direction is exact. Maximizing the upper envelope and subtracting the selected lower endpoint gives the computable bound. The comparator-specific result follows from $G_{\hat j}(\hat s)\ge B_{\hat j}(\hat s)\ge B_{j^*}(s^*)$ and $G_{j^*}(s^*)\le B_{j^*}(s^*)+E_{j^*}(s^*)+2s^*c_{j^*}$. ∎

Each $U_j$ is concave. [The certificate routine](certificate.py) bisects its derivative and adds a Lipschitz remainder for the last interval. Its output concerns this dictionary and these fixed features. It says nothing about an unproposed interaction or regret accumulated over a trajectory. In particular, a row omitted during construction at iteration 16 may have influenced the first 15 iterations. The actual training rule uses $c_j=\gamma\sqrt{V_j}$ as a regularizer. Its empirical quadratic inequality remains valid for reused labels. The probability guarantee above requires the stated charge and fresh labels.

## 4. From a step to a fitted estimator

PathContrastBoost fits a tree-only path of depth six and a hybrid path of depth four. Internal validation gives losses $L_{kt}$ for each path $k$ at step $t$ on $m$ rows. Normalize a prior proportional to $1/(20+t)$ over observed steps separately within each path. The joint mass is proportional to that prior times $\exp(-m L_{kt})$. Select the conditional median horizon of each path, refit both on the entire training set, and average logits with marginal path masses. A path can receive negligible mass. All library controls use the same rule with two library-specific configurations. Depth, shrinkage, hardware and stopping rules are in the [protocol](../sparse072/plan.md).

Each step supports a reference decomposition. Oblivious trees enumerate coalitions of changed features. Products assign their change equally among sign switches. Smooth terms propagate a secant multiplier through the existing decomposition, using $a^2-b^2=(a-b)(a+b)$ for the two squared projections. This conserves the logit difference by induction. Individual tree terms use [baseline Shapley values](https://proceedings.mlr.press/v119/sundararajan20b.html). The end-to-end allocation also includes [rescale-style propagation](https://proceedings.mlr.press/v70/shrikumar17a.html) and does not generally coincide with any single Shapley game.

## 5. Experiments and results

**Fresh labels.** [Study 075](../075.md) froze 120 states and sampled 1,024 independent response vectors per state. Mean conditional improvement per observation was 0.003916 without a charge and 0.003564 with the Hoeffding charge. The uncharged rule selected a harmful replacement in 8,727 of 122,880 trials. The certified rule did so once. These frequencies include decisions to keep the tree. They reflect five selected simulation laws and do not estimate the probability of harm for the fitted path.

**Mechanism.** On four-way parity with 10% label noise, mean expected log loss was 0.3944 for PathContrastBoost, 0.6825 for two tree paths and 0.6784 for CatBoost. For rotated two-way parity the corresponding losses were 0.4319, 0.5507 and 0.5554. In each case the hybrid beat all three library controls in eight of eight repetitions. With shifted three-way thresholds it did so only once and never explicitly selected the true triple. The [controlled laws](../sparse072/laws.md) deliberately emphasize high-order and oblique structure.

**Tabular classification.** Mean log loss gives equal weight to datasets after averaging splits. Each row represents a different comparison. The first two share 84 datasets. The last two share 25 additional sources.

| Design | PathContrastBoost | CatBoost | LightGBM | XGBoost | Trees only |
|---|---:|---:|---:|---:|---:|
| 072, one fit, three splits | 0.41945 | 0.42283 | 0.42449 | 0.42383 | 0.42051 |
| 073, training CPU ceiling, two new splits | 0.42209 | 0.42821 | 0.42475 | 0.42400 | 0.42092 |
| 074, one fit, three splits | 0.48572 | 0.48759 | 0.48536 | 0.48670 | 0.48757 |
| 074, training CPU ceiling | 0.48396 | 0.48763 | 0.48349 | 0.48519 | 0.48445 |

The primary comparison in 074 used a single full procedure. Paired 98.33% t-intervals across sources for the difference from each library were [−0.00630, 0.00255], [−0.01121, 0.01194] and [−0.00817, 0.00620]. The weaker charge of 0.5 beat the prespecified 2.04 in 19 of 25 tasks. CPU ceilings apply to completed accepted fits. The cost of the last rejected attempt was recorded separately. Faster methods could average more fits. In 073 the tree-only control averaged 7.36 accepted fits against 1.37 for the hybrid.

**Transfer and attribution.** On a geographic holdout with 320,216 training rows the single hybrid path incurred 1.799 log loss. The two-path procedure subsequently reproduced the 0.820 tree-only result with a zero hybrid weight. This was a post-hoc revisit. Across 20 development tasks, the fraction of features covering 90% of absolute attribution mass averaged 40.3% for PathContrastBoost and 33.0% for its tree control. Mean overlap among the three leading features across two fit seeds was 89.6% for PathContrastBoost and 96.0% for LightGBM. Reference choices differ across libraries, and no human evaluation was performed.

## 6. Limitations and publication status

The experiments establish a conditional result and identify regimes where explicit geometry helps. They do not establish general superiority or human interpretability parity. Prior use of the 84 datasets, manual selection of the additional 25, correlated survey tasks, constructed binary endpoints and shared numeric encodings constrain external validity. On the 84 datasets, reweighting 26 broad themes changed interval conclusions. Library defaults with native categorical handling and larger tuning budgets remain open comparisons. This working draft reports one project team's evidence. It has not been submitted, registered externally or peer reviewed.

[Reproduction guide](../time073/reproduce.md) · [Study 074 and source register](../074.md) · [Paired results explorer](../../results/074/BoostPaths-071-074.html) · [Detailed literature notes](../hybrid071/related.md)
