# Screening and refitting multivariate routes in logistic boosting

**Research draft, studies 188–200.** [Prior work on averaging](related.md) · [Prior work on threshold search](../align198/related.md) · [Reproduction and study map](reproduce.md) · [Limits of the evidence](publication.md)

## Abstract

A greedy split can miss a predictive group when each coordinate has little marginal signal. We study two operations on a bounded dictionary of multiway splits. The first transfers a distribution over prunings from proposed sibling contrasts to a refitted Newton step. The second ranks small feature subsets using bit-packed gradient correlations and adapts their sign thresholds. We give an exact recursion for split-sample likelihood weighting, a single-step conditional calibration result and a finite-step descent inequality for gated refits. We then compare predictions and attributions with an analytic reference game. In 16 paired replications of a fourth-order parity with fifth-order modulation, screening reduces expected log loss from 0.68541 to 0.50142. A common shift of the thresholds weakens this effect. Coordinate refinement reduces risk from 0.64811 to 0.49089 on this exposed failure case. The profile chosen before testing 24 new applied tasks did not demonstrate better log loss than any of three boosted-tree libraries. The proposed mechanisms have different evidence and should be evaluated separately.

## 1. Conditional likelihood weighting

Let $f_i$ be the current logit, $p_i=\sigma(f_i)$, $g_i=y_i-p_i$ and $h_i=\max(10^{-6},p_i(1-p_i))$. A fixed routing table maps each row to an address in a tree of depth at most four. The same transformation can have different code-to-child maps in different parents. A proposal uses a discovery set $A$. For each internal node $v$, aggregate gradients and curvatures by child into $G_v,H_v$. Compute

$$
\delta_v=\arg\max_{H_v^\top z=0}
\left\{aG_v^\top z-\tfrac12\sum_c (a H_{vc}+\lambda)z_c^2\right\},
\qquad \lambda>0.
$$

Here $a=1$ for likelihood proposals. With fewer than two occupied children the address is transparent and the contrast is zero. Let $d_v(i)$ be this increment indexed by the child of row $i$, extended by zero to other nodes. A pruning $T$ retains a prefix-closed set of active nodes. Conditional on reaching an active node we continue with probability $\pi$, independently across children. The prior mass of $T$ is $\mu_T$. Omit the intercept during scoring and write $u_T=\sum_{v\in T}d_v$.

For score rows $B$, scaling $b$, and joint Bernoulli likelihood $L_B$, define
$$
R_T=L_B(f+b u_T)/L_B(f),\quad Z=\sum_T\mu_T R_T,\quad w_T=\mu_T R_T/Z.
$$
This is logistic adaptive regression by mixing on a structured family. Split-sample weighting and transferring weights to a full-sample fit have precedents in [Yang](https://www3.stat.sinica.edu.tw/statistica/oldpdf/a13n313.pdf#page=4) and [Yu, Yang and Yang](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A32n203.pdf#page=11). For the Gaussian alternative see the [earlier derivation](../subtree177/manuscript.md).

**Proposition 1.** All node inclusion probabilities and $Z$ can be computed without enumerating prunings.

*Proof.* Given a reached node, its ancestor shifts are fixed. Sum the change in Bernoulli log likelihood from this node's shift over scoring rows reaching it, calling this $\ell_v$. For every pruning the changes along each retained path telescope. Different child subtrees score disjoint rows. Thus the stop and continue alternatives at an active node have masses $1-\pi$ and $\pi\exp(\ell_v)\prod_c Z_c$. Their sum is $Z_v$. Leaves have mass one and transparent nodes take the product of child masses. The local continuation probability is the continue mass divided by $Z_v$. Multiply along the path from the root to obtain unconditional inclusion probabilities $\rho_v$. This uses $O(|B|D+V)$ time given addresses, with depth $D$ and $V$ nodes. The [implementation](../../src/boostpaths/ratio_kernel.py) uses a log-domain recursion. □

**Proposition 2.** Conditional on fixed features, the split, discovery labels and the proposed family, assume the score labels remain independent Bernoulli variables of probabilities $\sigma(f_i)$ with finite fixed logits. Then $\mathbb E[Z]=1$ and $\Pr(Z\ge20)\le 1/20$. With an active root and $\pi=1/2$ the latter bound improves to $1/39$.

*Proof.* Each likelihood ratio integrates to one under its denominator. Prior masses sum to one. Apply Markov's inequality. In the active-root case $Z\ge1/2$ by the stop term. Apply the same inequality to $Z-1/2$ with expectation $1/2$ and threshold $19.5$. □

Also $-\log\sum_T\mu_T L_B(f+b u_T)\le\min_T\{-\log L_B(f+b u_T)-\log\mu_T\}$ by retaining one term of the sum. This bound applies to the joint mixture likelihood before refitting. It gives no risk guarantee for the deployed logit average. With an active root, $\rho_{\rm root}=1-(1-\pi)/Z$ is a transformation of the same statistic. These arguments require independence from the scoring responses under the null. The fitted class prior already violates the fixed-logit premise in ordinary boosting. Repeatedly exchanging halves also changes the predictor. We use the result only in controlled single-step trials. See the [split likelihood principle](https://arxiv.org/abs/1912.11436).

## 2. A finite-step descent property after refitting

Recompute centred contrasts on fit rows $F$ at $a=1/2$, suppressing contrasts absent from discovery for the likelihood method. Include the unconstrained common intercept $d_0$ with unit weight. Let $u=d_0+\sum_v\rho_v d_v$ now denote the **refitted** vector, $H=\operatorname{diag}(h_i:i\in F)$ and $\mathcal L$ the summed logistic loss on these rows. The Gaussian variant uses its own weights and active nodes. In either case $0\le\rho_v\le1$.

**Proposition 3.** For $0<\eta\le1/4$, let $\alpha=\eta\min(1,4/\|u\|_\infty)$ with the natural zero-step convention. Bounding the norm over all leaves is also sufficient. Then
$$
\mathcal L(f+\alpha u)-\mathcal L(f)
\le -\alpha[1-(e-2)\alpha]\|u\|_H^2.
$$

*Proof.* Multiply the constrained normal equation by $\delta_v$. The constraint eliminates its multiplier, giving $g^\top d_v=\|d_v\|_H^2+(\lambda/a)\|\delta_v\|_2^2$. The scalar intercept satisfies the same identity. Disjoint blocks are orthogonal. An ancestor is constant over a descendant whose weighted sum vanishes. Hence all terms are pairwise $H$-orthogonal, so $\rho_v\ge\rho_v^2$ implies $g^\top u\ge\|u\|_H^2$. The absolute derivative of the log of the scalar logistic curvature is at most one. Since $|\alpha u_i|\le1$, curvature at fraction $t$ of the step is at most $e^t h_i$. The integral Taylor remainder is bounded by $\alpha^2\|u\|_H^2\int_0^1(1-t)e^t\,dt=(e-2)\alpha^2\|u\|_H^2$. Combine the bounds. □

This calculation allows data-dependent weights. It applies before the post-fit projection of field effects. It concerns training rows $F$ only, which equal $A$ for the restricted ablation. The older elementwise clipping in 188 and the unclipped step in 190 are outside this finite-step statement.

## 3. Interaction screening and alignment

On up to 512 discovery rows, centre $g_i$ by subtracting $h_i\sum g/\sum h$ and round the rescaled residual to $q_i\in[-7,7]\cap\mathbb Z$. Each candidate $S$ of size 2–4 generates a sign parity $s_i\in\{-1,1\}$. With $k$ negative entries the centred ridge score is
$$
\frac{\left(\sum_i q_i s_i-(1-2k/n)\sum_i q_i\right)^2}{4k(n-k)/n+\lambda}.
$$
The dot product equals $\sum_i|q_i|$ minus twice the weighted population count of the magnitude bit planes intersected with the XOR of sign and parity bits. Zero padding contributes nothing. After packing, $M=\sum_{j=2}^4\binom{d}{j}$ tests cost $O(M\lceil n/64\rceil)$ word operations at bounded order. There are at most 24 sampled encoded columns, hence 12,926 tests per anchor. This cap limits coverage in very wide data. Ranking is exact for quantized residuals, not for unquantized ones.

Only selected terms enter the larger histogram search. A pair receives a 4×4 grid, a triple or quadruple a binary cell per sign pattern. The routing algorithm is free to learn any supported map of codes to branches. It also considers axis splits, sums, differences, products and radii. All subsequent exploration in a tree respects a cap of five distinct columns. The profiled Newton score of a parity is
$$
D(s)=\frac{(g^\top s-Gh^\top s/H_+)^2}{H_+-(h^\top s)^2/H_++\lambda},
\quad G=\sum_i g_i,\quad H_+=\sum_i h_i.
$$
This follows by eliminating the unpenalized intercept of a two-column weighted least-squares problem. It is twice the penalized reduction under a half-quadratic convention. The [alignment procedure](../align198/plan.md) proposes at most twelve subsets with initial thresholds, then changes one boundary at a time using signed gradient and curvature histograms. It accepts strict improvements, so the profiled score cannot decrease during refinement. Two sweeps need not attain a global optimum. Changing a coordinate map can also change the other multivariate predicates in that tree. We evaluate the full selection policy, including its heuristic search penalty.

## 4. A predictive lower bound and a known explanation game

In study 197, $P=s_1s_2s_3s_4$ for independent uniform signs and the population logit is $f_*=(1.5+1.25s_5)P$. Consider any integrable score $u$ that is a finite sum of functions of at most three of the independent input coordinates. Conditional on each such subset, at least one of the first four signs remains symmetric. Integrating out this sign gives $\mathbb E[Y\mid X_S]=1/2$. Consequently $\mathbb E[(Y-1/2)u]=0$ and
$$
R(u)=\mathbb E[\log(1+\exp u)-u/2]\ge\log2.
$$
Equality requires $u=0$ almost surely. This result is for the population distribution and this function class. Deep conventional boosting libraries can represent higher-order interactions and are outside the bound. Unequal thresholds can break the symmetry.

For a fixed reference row $r$, let $D$ be the set of fields changing sign in one product term between $r$ and the target. Each unchanged field is null in that term. Every field in $D$ plays the same role after factoring out the reference sign. Symmetry and efficiency therefore divide the term's total logit difference uniformly over $D$, including zero for an even number of flips. Sum over terms and average over the four reference rows. This gives the exact target of the reference-based Shapley game even when products overlap. Learned tables admit separate exact enumeration on their local fields, with at most 32 coalitions per tree. A model's sum identity is distinct from agreement with the data-generating function.

## 5. Evidence and limits

[188](../188.md) found 3 threshold crossings in 1024 null trials with separate scoring, compared with 1024 in 1024 when reusing discovery labels. Common random numbers link scenarios. [189](../189.md) showed fewer retained splits and more compact explanations, with a paired loss interval spanning zero. [190](../190.md) identified all 128 four-field supports at the root on 24-column balanced parity trials with partial screening, compared with zero using random proposals. On 59 development tasks, both paired screening intervals in [191](../191.md) included zero.

[192–193](../193.md) selected one profile from two. It contains five Gaussian paths and one axis-only reuse path, with no independent likelihood scoring. Thus the external test does not validate held-out likelihood weights. On [24 new sources](../194.md) the selected profile lost to all three libraries in mean log loss. The difference from LightGBM was +0.00544 with interval [−0.00231, +0.01318]. Only six of nine explanatory upper bounds were below the tolerance. The million-row run and the categorical control are reported [separately](../195.md) [by design](../196.md).

[197](../197.md) and [198](../198.md) distinguish a matched high-order mechanism from a failure under displaced thresholds. [199](../199.md) assesses the fixed alignment policy on new samples with independent shifts. Each study uses 5,120 training observations with an internal validation set of 1,024 and 4,096 new test points per repeat. In the primary law of 199 the independently sampled thresholds are uniform on $[-0.65,0.65]$. We compare six paths of at most 128 rounds per method. Risk averages conditional cross-entropy over new features using the true probabilities. Attribution error averages the sum of absolute deviations from the analytic target over the first 32 test rows. All methods use the same eight permutation pairs per reference, including reversals. Reference rows are the first four training examples.

| Study 199, varying | Expected log loss | Attribution error | Training CPU seconds |
|---|---:|---:|---:|
| Refined | 0.56074 | 1.3097 | 3.58 |
| Coarse anchors | 0.63879 | 1.6743 | 3.72 |
| Fixed midpoint | 0.64562 | 1.7119 | 3.48 |
| CatBoost | 0.64783 | 2.1637 | 14.34 |
| LightGBM | 0.67149 | 2.1886 | 1.37 |
| XGBoost | 0.67977 | 2.0586 | 2.40 |

Paired two-sided Student intervals across the 16 repetitions used a Bonferroni correction for two outcomes and four controls, excluding the coarse ablation. All eight upper endpoints were negative. The risk difference from CatBoost was −0.08709 [−0.13246, −0.04171]. The oracle risk was 0.46382. Permutation error for the oracle itself was 0.7344. Exact enumeration for the refined predictor gave an error of 1.2932 relative to the analytic target. On a purely additive control the refined and midpoint risks were 0.53053 and 0.53052. These Monte Carlo results concern deliberately constructed mechanisms.

[200](../200.md) measures transfer to 83 already exposed sources, with two fits per source and a cap of 768 rounds per path. The refined mean log loss of 0.43370 compared to 0.43429, 0.43745 and 0.43786 for CatBoost, LightGBM and XGBoost. Paired intervals included zero for all three differences. The refined method beat CatBoost on only 34 sources and took 14.36 CPU seconds on average against 9.75 for CatBoost and 1.10 for LightGBM. Removing the 34-task small panel reversed all three average differences. All nine pooled explanatory upper bounds were below the diagnostic tolerance. This comparison reuses the 24 tasks in 194. Future replication requires new task families and matched computational search budgets. The studies do not establish human comprehensibility, priority for the complete algorithm, or general superiority across tabular data.
