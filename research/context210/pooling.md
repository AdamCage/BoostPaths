# Common branch effects followed by a forest of local contrasts

[Study 214](../prefix214/plan.md) · [Search](../../src/boostpaths/prefix_paths/search.py) · [Conditional integration](../../src/boostpaths/prefix_paths/kernel.py) · [Trajectory](../../src/boostpaths/prefix_paths/path.py)

**Question.** Once every parent at a depth uses the same predicate and the same map from codes to branches, does borrowing information across parents improve a Newton step? A shared partition alone leaves the fitted cell scores unconstrained. Here, a shared coefficient vector forces the difference between two branch effects to agree across parents. Each parent retains its own centering offset. The model averages over a single switch from shared levels to local subtrees.

## Closest antecedents

* **Shared tests and additive trees.** [Lou and Obukhov (2017)](https://yinlou.github.io/papers/lou-kdd17.pdf) boost decision tables indexed by Boolean tests. [Prokhorenkova et al., §4](https://arxiv.org/pdf/1706.09516#page=6) describe the level-wide test in CatBoost's oblivious trees. Both are important controls for sharing the partition. [Luna et al., Tree-Structured Boosting](https://arxiv.org/pdf/1711.06793#page=3) connect boosted stumps and CART by changing the influence of observations outside a branch. Their continuum addresses a similar statistical question through training weights. Study 214 changes the coefficient design and the prior on an already chosen table.
* **ANOVA and hierarchical shrinkage.** [Lengerich et al. (2020)](https://proceedings.mlr.press/v108/lengerich20a/lengerich20a.pdf) purify piecewise-constant interactions by redistributing lower-order effects. [Hu et al., GAMI-Tree](https://arxiv.org/pdf/2207.06950) boost model-based trees with interaction filtering and purification. [Park, Kong and Kim, ANOVA-BART (2025 preprint)](https://arxiv.org/pdf/2509.03317) impose identifiability constraints on functional components. In 214 each increment has zero empirical Hessian-weighted mean given its ancestors. This is an **ordered** decomposition. It does not impose zero means over every strict subset of the original fields. The route itself may combine several fields, and the centering offset depends on the preceding address. [Agarwal et al. (2022), §§3–4](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=4) already connect hierarchical shrinkage of parent-to-child changes to ridge regression on supervised tree features.
* **Mixed effects and partial pooling.** [Wundervald, Parnell and Domijan, HEBART, §3](https://arxiv.org/pdf/2204.07207#page=4) combine overall terminal-node parameters and group-specific parameters. [Sigrist, GPBoost](https://arxiv.org/pdf/2004.02653) combines boosted mean functions with Gaussian random effects. In 214 the groups arise from earlier fitted splits. Partial pooling occurs through averaging over models. Within a single configuration, an active level in the prefix has shared branch differences and the suffix uses independent local coefficients. A simultaneous common effect plus parent-specific random deviations is a particularly useful alternative.
* **Exact model averaging.** [Ma and Soriano, Markov groves](https://arxiv.org/pdf/1602.03990#page=12) give exact multiscale spike-and-slab inference using orthogonal wavelet coordinates and tree recursions. [Kontoyiannis et al. (2022), §3](https://arxiv.org/pdf/2007.14900#page=10) integrate over context trees in discrete time series. [Maniwa et al. (2024 preprint)](https://arxiv.org/pdf/2402.06386) combine meta-trees representing many prunings with boosting. These are strong precedents for integrating latent tree structures efficiently. The specific proposal to evaluate here is the **switch-depth prior coupling complete levels to independently pruned suffixes**, with parent-centered multivariate branch effects. This focused comparison establishes no priority.

## Conditional calculation

Fix a table, negative gradients $g_i$, positive working Hessians $h_i$, power $a>0$ and precision $\lambda>0$. Use the likelihood ratio $\exp\{a(g^\top f-f^\top H f/2)\}$, with $H=\operatorname{diag}(h_i)$. A level has $r$ aligned branch labels after the code map. Let $g_k,h_k\in\mathbb R^r$ be the vectors of sums by branch in parent $k$, $m_k=\mathbf1^\top h_k$ and $p_k=h_k/m_k$ for $m_k>0$.

For a row reaching parent $k$ and branch $j$, the shared design row is $(e_j-p_k)^\top$. With $X$ the matrix of such rows, expansion within each parent gives

$$
C=X^\top H X=\sum_k\left(\operatorname{diag}(h_k)-h_k h_k^\top/m_k\right),
\qquad
b=X^\top g=\sum_k (g_k-p_k\mathbf1^\top g_k).
$$

This is weighted residualization of branch indicators against parent indicators. Blocks with one observed branch supply zero information. For $u\sim N(0,I_r/\lambda)$ the posterior precision is $M=\lambda I_r+aC$. Completing the square and integrating the **normalized** prior gives

$$
\bar u=M^{-1}a b,\qquad
\ell_{\rm shared}=\log BF_{\rm shared,0}
=\tfrac12\left(a b^\top\bar u-\log\det(I_r+aC/\lambda)\right).
$$

The fitted increment in parent $k$ is $P_k\bar u$ where $P_k=I-\mathbf1p_k^\top$. On occupied parents the kernel fills even unobserved branches by this rule when the level is active. Entirely empty parents get zero. A level without any informative parent is transparent. These are extrapolation conventions.

**Identifiability.** Each summand of $C$ is a graph Laplacian with edge weights $h_{kj}h_{kl}/m_k$ for distinct labels $j,l$. Thus its quadratic form sums weighted squared differences. The null space of the total matrix consists of vectors constant on each connected component of the co-occurrence graph. The score is orthogonal to that null space. The ridge makes the solve unique and null directions contribute zero log determinant penalty. A common relabeling conjugates $C$ by a permutation and preserves evidence and corresponding predictions. Independent permutations within parents can change the sharing hypothesis.

### The fixed local alternative and a one-parent diagnostic

Restrict each parent to its occupied branches and let $U_k$ be an orthonormal basis of $h_k^\perp$. The fixed local slab uses independent coefficients in $U_k$ with precision $\lambda I$. Replace $C,b$ above by $U_k^\top\operatorname{diag}(h_k)U_k,U_k^\top g_k$ and sum the resulting $\ell_k$ over parents. The ungated log Bayes factor for sharing against this fixed local model is $\ell_{\rm shared}-\sum_k\ell_k$. For the actual suffix the kernel can first average the three local precisions of [211](scale.md) inside each parent's integral. Model averages require likelihood ratios on the natural scale before taking logs.

Even **one parent** need not give equal evidences. On its $m$ occupied branches write $h$ for masses, $s=\mathbf1^\top h$, $P=I-\mathbf1h^\top/s$ and $Q=I-hh^\top/\|h\|^2$. Both models span $h^\perp$, but their prior covariances there are $PP^\top/\lambda$ and $Q/\lambda$. Direct multiplication gives

$$
PP^\top=Q+\frac{\|h\|^2}{s^2}(Q\mathbf1)(Q\mathbf1)^\top.
$$

For unequal masses, one variance is multiplied by $m\|h\|^2/s^2$ and the remaining contrast variances agree. For equal masses they all agree. More explicitly take $y_j=g_j/h_j$, $\Sigma=\operatorname{diag}(1/(ah_j))+Q/\lambda$, $w=\|h\|Q\mathbf1/(s\sqrt{\lambda})$ and $t=w^\top\Sigma^{-1}w$. The working likelihood is proportional to a Gaussian density for $y$. The matrix determinant lemma and rank-one inverse formula give

$$
\ell_{\rm shared}-\ell_{\rm local}
=\tfrac12\left((w^\top\Sigma^{-1}y)^2/(1+t)-\log(1+t)\right).
$$

This comparison uses **one fixed precision** and no descendants. With one occupied branch there is no estimable contrast. Even if root slabs agree, a skipped common root permits deeper contributions while a closed local root prunes its descendants.

## Marginalizing the switch

Each block has zero weighted sum inside its parent. Every earlier increment is constant there, so different levels are $H$-orthogonal, including the intercept. Local blocks on disjoint parents are orthogonal as well. Shared and local alternatives at the **same** level generally overlap. They are never multiplied as independent likelihood contributions. The shared intercept is $a\sum_i g_i/(\lambda+a\sum_i h_i)$, and its common integral cancels from all comparisons.

Index levels from zero to $D-1$ and let $\pi$ be the opening probability. Set $A_j=1-\pi+\pi\exp(\ell_{{\rm shared},j})$ for an active level and $A_j=1$ otherwise. For a suffix node $k$, let $F_k=1-\pi+\pi\exp(\ell_k)\prod_{c\in{\rm children}(k)}F_c$ for an active local gate. Transparent nodes pass the product through and leaves return one. Conditional on switch depth $L$ the integral is

$$
Z_L=\prod_{j<L}A_j\prod_{k:\ {\rm depth}(k)=L}F_k,\qquad
w_L=\frac{Z_L}{\sum_{l=0}^D Z_l},\qquad
\log Z=\log\frac{\sum_{l=0}^D Z_l}{D+1}.
$$

The last two expressions use the uniform prior on $L$. This prior already favors sharing early, with $\Pr(L>j)=(D-j)/(D+1)$. It need not give equal mass to distinct predictors. The bottom-up integrals suffice for every cut. In the forward pass a shared increment gets mass $\Pr(L>j\mid g,h)\pi\exp(\ell_{{\rm shared},j})/A_j$ on active levels. A local node receives $w_j$ plus the mass that survived local gating at its parent, then multiplies by its conditional opening probability. Transparent local nodes propagate all incoming mass. Every local child inherits that surviving mass. This explains the two passes and why inclusion diagnostics on transparent nodes require care.

## What would isolate the mechanism?

1. Cross the two search criteria with fixed local, fixed shared and integrated prefixes, as [planned](../prefix214/plan.md). The integrated search score averages two single-level gated evidences on proposal rows. The trajectory subsequently estimates coefficients on the full fitting rows. The selection score cannot represent the future suffix likelihood.
2. Replay **identical** partitions, gradients and Hessians. Give each parent an independent raw vector centered by the same $P_k$ and initially use the same single level gate. This separates coefficient tying from prior geometry, gate multiplicity and nesting. Also compare fixed and mixed local precisions, a freely selected switch, and a continuous random-deviation model.
3. Vary agreement of branch differences across parents, occupancy imbalance, disconnected branch support and a zero-effect null. Include a later shared effect following early heterogeneity, which the single switch cannot express as such. Track held-out loss, unseen-cell loss, gate probabilities, switch mass, CPU and attribution stability. A gain at depth one alone cannot establish cross-parent transfer.

The formulas concern fixed routing and the unscaled quadratic step. Reusing the outcomes for map search, adaptive gradients, rate clipping, validation stopping and subsequent ensemble construction limits any Bayesian interpretation of the resulting predictor. The log ratios give neither a calibrated test after search nor an exact marginal likelihood for the full logistic ensemble.
