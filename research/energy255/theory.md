# EnergyBoost. What does it cost to reuse a field?

This note studies a sequence of shared thresholds in Newton trees. The first use of a field must clear a threshold. A later use receives a discount that depends on the magnitudes of all earlier jumps on that field. We derive the optimal jumps for one level and sharp bounds on the cost of deciding one level at a time. We also give a certificate for a split to survive a perturbation of the current gradients.

## 1. The local objective

Fix the training rows, the active parents on one level, the negative gradients $g_j$, and the positive curvatures $h_j$. A candidate tests one binned column against one threshold in every eligible parent. Write $B_j$ for the right-branch indicator, $G_i,H_i$ for the sums of $g_j,h_j$ in parent $i$, and $G_{iR},H_{iR}$ for the sums in its right child. Include only parents for which the split is admissible. Define

$$
q_i=H_{iR}/H_i,\qquad z_i=G_{iR}-q_iG_i,\qquad
d_i=\lambda+H_iq_i(1-q_i),\qquad \lambda>0.
$$

A jump $b_i$ adds $b_i(B_j-q_i)$ within parent $i$ before multiplication by the learning rate. Its curvature-weighted mean is zero, so it is orthogonal to earlier increments constant on this parent. Its curvature-weighted squared norm is $(d_i-\lambda)b_i^2$. Adding a quadratic penalty $\lambda b_i^2$ gives the contribution $2z_ib_i-d_ib_i^2$ to twice the regularized quadratic improvement.

All columns encoding the same original field $f$ share a state $E_f$. It starts at zero and accumulates $\sum_i d_i b_i^2$ for the field's earlier chosen levels, across trees as well as within a tree. We call this quantity **energy**. It uses pre-learning-rate jumps and includes the ridge term. It depends on training history. It measures neither a change in test loss nor the feature's Shapley contribution.

For $E=E_f$ and $\tau\geq 0$, maximize

$$
J_E(b)=2\sum_i z_i b_i-\sum_i d_i b_i^2
-2\tau\left(\sqrt{E+\sum_i d_i b_i^2}-\sqrt E\right).
\tag{1}
$$

The option to stop has value zero. Only the chosen field receives an update. No earlier jump is refitted. For a fit on $p$ original fields, the [estimator](../../src/boostpaths/energy_paths/model.py) sets $\tau=\mathrm{strength}\sqrt{2\log(\max(2,p))}$. This scaling is a design choice. All the comparisons below condition on which fields were sampled for the level.

## 2. One scalar solve per field suffices

Write $u_i=z_i/\sqrt{d_i}$, $a=\lVert u\rVert_2=\sqrt Q$ and $r^2=\sum_i d_i b_i^2$. By Cauchy–Schwarz, for a given $r$ the best direction is parallel to $u$ in the coordinates $\sqrt{d_i}b_i$. Thus the best score is

$$
V_E(a)=\max_{r\geq0}\left\{2ar-r^2-2\tau(\sqrt{E+r^2}-\sqrt E)\right\}.
\tag{2}
$$

At $a=0$ the optimal jumps vanish. Otherwise $b_i=(r/a)z_i/d_i$. For a fresh field,

$$
r=(a-\tau)_+,\qquad V_0(a)=(a-\tau)_+^2 .
$$

For $E>0$ the unique optimum solves

$$
r+\tau r/\sqrt{E+r^2}=a.
\tag{3}
$$

The left side has derivative $1+\tau E/(E+r^2)^{3/2}\geq 1$, and the solution lies in $[(a-\tau)_+,a]$. Bisection therefore has an absolute bracket width at most $\min(a,\tau)2^{-m}$ after $m$ steps. The penalty increment can be evaluated as $2\tau r^2/(\sqrt{E+r^2}+\sqrt E)$ when the denominator is positive.

**Screening.** The function $V_E$ is nondecreasing in $a$ by (2). Therefore it suffices to find the largest unpenalized $Q$ within each original field, across all its columns and thresholds, before solving (2). This preserves the maximum score. Ties at zero can use the stopping option. Since $V_E(a)\leq Q$, a field whose largest $Q$ lies below the current best score can be skipped. An unseen field beats a current score $s\geq0$ precisely when $\sqrt Q>\tau+\sqrt{s}$. In particular the price of first use in units of unpenalized gain depends on the competing score.

The [implementation](../../src/boostpaths/energy_paths/kernel.py) scans one maximizer per encoded column and applies the unpenalized upper bound before profiling. It can therefore solve more than once for a field with several encoded columns. It stops at a level score of $10^{-10}$ or less.

**Two controls.** Resetting $E$ before every comparison gives $V_0(a)$. Charging a one-time fee $\tau^2$ while leaving jumps unscaled gives $(a^2-\tau^2)_+$ on first use and $a^2$ subsequently. For a fixed offer and the same prior use status, the energy score always falls between these two control scores. For first use, $(a-\tau)_+^2\leq(a^2-\tau^2)_+$. For later use, the penalty in (2) lies between zero and $2\tau r$. The one-time fee admits a new field against $s$ as soon as $Q>s+\tau^2$. The energy rule requires the additional margin $2\tau\sqrt s$. Neither local ordering implies a ranking of fitted ensembles.

**Discount and sensitivity.** For $R=\sqrt{E+r^2}>0$, substituting (3) or the fresh-field solution into (2) gives

$$
V_E(a)=r^2+2\tau\sqrt E\left(1-\frac{\sqrt E}{R}\right)\geq r^2 .
\tag{4}
$$

At $R=0$ the score is zero. Increasing $\sqrt E$ by $\delta\geq0$ increases the score by at most $2\tau\delta$. This follows by comparing the penalty at the same $r$ in (2), since $x\mapsto\sqrt{x^2+r^2}$ has slopes in $[0,1]$ for $x\geq0$. The bound is approached as $a$ tends to infinity at fixed states. At fixed $E$ the envelope derivative in $a$ is $2r$, so (4) makes $\sqrt{V_E(a)}$ 1-Lipschitz. The fresh-field formula covers its zero interval and the endpoint.

To see what this implies for rows, freeze all curvatures, eligibility decisions, thresholds and states. Perturb $g_j$ by $\Delta g_j$ and let $\epsilon^2=\sum_j(\Delta g_j)^2/h_j$. For candidate $c$, define $\rho_c^2=\max_i (d_i-\lambda)/d_i$ over eligible parents, with empty maximum zero. Weighted Cauchy–Schwarz gives

$$
\sum_i \frac{(\Delta z_i)^2}{d_i}
\leq \sum_i\frac{d_i-\lambda}{d_i}
       \sum_{j\in i}\frac{(\Delta g_j)^2}{h_j}
\leq \rho_c^2\epsilon^2 .
$$

The parents are disjoint. By the reverse triangle inequality, $a_c$ and hence $\sqrt{V_{E_c}(a_c)}$ change by at most $\rho_c\epsilon$. If the winning candidate $w$ has a square-root score margin greater than $(\rho_w+\rho_c)\epsilon$ against every competitor $c$, including stopping with $\rho_c=0$, it remains the unique winner. This is a sufficient condition for one level. Recomputing previous trees, curvatures or states changes the comparison.

## 3. Sharp bounds for sequential decisions

The state update makes the penalty telescope. Over the complete sequence the sum of all penalty increments is

$$
2\tau\sum_f\sqrt{E_f^{\mathrm{final}}}.
$$

This is a sum of Euclidean norms of field-specific blocks of standardized jumps. Even with the sequence of candidates fixed, greedily choosing those blocks one level at a time can sacrifice part of the attainable quadratic improvement.

**Theorem.** For one initially unused field, freeze a list of $k\geq1$ local quadratic problems with $a_j=\sqrt{Q_j}$ and $A^2=\sum_{j=1}^k a_j^2$. Allow a zero jump at any step. Let $r_j$ be the sequential solutions of (2), with $R_0=0$ and $R_j^2=R_{j-1}^2+r_j^2$. Write $S=\sum_j V_{R_{j-1}^2}(a_j)$. Then

$$
\boxed{\displaystyle
\left(\sqrt{\big(A^2-(k-1)\tau^2\big)_+}-\tau\right)_+^2
\ \leq\ S\ \leq\ (A-\tau)_+^2 .}
\tag{5}
$$

Both endpoints are attainable for every $A$, $k$ and $\tau$. The upper endpoint is also the best joint score for the fixed list. Across all such lists the supremum of the joint score minus the sequential score is $(k-1)\tau^2$.

**Proof.** By telescoping,

$$
S=2\sum_j a_jr_j-R_k^2-2\tau R_k
\leq 2(A-\tau)R_k-R_k^2\leq(A-\tau)_+^2 .
$$

Solving jointly attains this bound by taking all magnitudes proportional to $a_j$ with total norm $(A-\tau)_+$, or all zero if $A=0$. A list with only one nonzero offer attains the upper endpoint sequentially.

For the other direction, (4) gives $R_k^2\leq S$. Also $0\leq a_j-r_j\leq\tau$, including rejected offers. Completing the square gives

$$
A^2=S+2\tau R_k+\sum_j(a_j-r_j)^2
\leq S+2\tau\sqrt S+k\tau^2 .
\tag{6}
$$

Solving for the nonnegative $\sqrt S$ proves (5). When $A^2\leq k\tau^2$, set every $a_j=A/\sqrt k$. No offer clears the first-use threshold. Otherwise take $a_j=\tau$ for $j<k$ and $a_k=\sqrt{A^2-(k-1)\tau^2}$. The first $k-1$ offers leave the state at zero, and the final one attains the lower bound. If a sequence must have strictly positive jumps, the same lower endpoint above $k\tau^2$ is a limit. Set $r_j=\delta^{k-j}$ for $j<k$, use $a_j=r_j+\tau r_j/R_j$, and choose $a_k$ to preserve $A^2$. As $\delta$ decreases to zero the early $a_j$ approach $\tau$ and $R_{k-1}$ tends to zero.

Finally $x\mapsto(\sqrt x-\tau)_+^2$ is 1-Lipschitz on $x\geq0$, with derivative tending to one at infinity. The endpoint gap in (5) is at most $(k-1)\tau^2$ and approaches this value as $A$ grows. This proves sharpness.

### A refinement for established fields

If $R_1>0$, then $(a_j-r_j)^2=\tau^2(1-R_{j-1}^2/R_j^2)$ for every step. The same proof replaces $(k-1)\tau^2$ in the regret bound by

$$
\tau^2\sum_{j=2}^k\left(1-\frac{R_{j-1}^2}{R_j^2}\right)
\leq \tau^2\log\frac{R_k^2}{R_1^2},
$$

using $1-v\leq-\log v$. Repeated small updates to a field that acquired substantial energy early can therefore have a much smaller bound.

## 4. Scope

The list in (5) can be the recorded sequence for one field, conditional on its observed histograms and derivatives. The hypothetical joint optimizer holds those quantities fixed. Changing an earlier tree in training generally changes subsequent gradients, eligibility and winning fields. Consequently (5) bounds a difference of frozen quadratic scores. It gives no guarantee on training log loss, test risk, the number of fields used, or the stability of explanations after refitting. All equalities are in exact arithmetic with no numerical cutoff on positive gains.
