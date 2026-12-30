# Training for exact grouped explanations in a heterogeneous booster

[Implementation](../../src/boostpaths/compact.py) · [Kernels](../../src/boostpaths/compact_kernel.py) · [Prior work](related.md) · [Threshold recovery](../recovery091/theory.md)

## Architecture and data roles

For binary labels train two validation-weighted trajectories of oblivious trees. The first uses maximum depth six and leaf penalty three. The second uses depth four and penalty six, and may add one non-tree function per round. Both shrink proposed trees by 0.07. Every model sees the same numerical encodings. Let $F_i$ be the current logit, $r_i=y_i-\sigma(F_i)$ and $h_i=\max(10^{-6},\sigma(F_i)(1-\sigma(F_i)))$. At each step randomly sample up to 16,384 rows without replacement and assign 70% (rounded down) to $A$, the rest to $B$. Fit splits on $A$ using a random 80% of nonconstant columns (rounded up). No observation Gram matrix is formed.

On a round without a challenger search, use the fixed splits to compute terminal values. For leaf $l$, with $R$ and $H$ denoting sums of residuals and curvatures in that leaf, the update before shrinkage is

$$
w_l=\operatorname{clip}_{[-4,4]}
\frac{R_{Al}+\omega R_{Bl}}
     {H_{Al}+\omega H_{Bl}+\lambda(1+\omega |B|/|A|)} .
$$

This is the constrained optimum of the corresponding regularized diagonal quadratic. Scaling the penalty by effective row count keeps its nominal strength per row fixed. We use $\omega=1$. On search rounds take $\omega=0$ and use $B$ to select a displacement. Earlier rounds may have seen every label. The split creates a separation of roles for current proposals only.

## Candidate generation

Standardize and clip inputs using the training transform of [071](../hybrid071/model.md). The projection family samples up to 48 available columns. On $A$, let $U$ be their encoded values, $C$ their Hessian-weighted centered matrix, $G=C^\top \operatorname{diag}(h) C+(\lambda+0.025\sum h)I$ and $b=C^\top r$. Start with an empty set $S$. At each of up to four selections choose the remaining coordinate with largest increment

$$
\frac{(b_j-G_{jS}G_{SS}^{-1}b_S)^2}
     {G_{jj}-G_{jS}G_{SS}^{-1}G_{Sj}} .
$$

Completing the square in the joint ridge objective gives this increment in $b_S^\top G_{SS}^{-1}b_S$. Positive definiteness guarantees a positive denominator. The kernel applies successive Schur complements. Refit $\beta=G_{SS}^{-1}b_S$ and propose $U_S\beta$ and its tanh after RMS scaling. The optional dense linear candidate is disabled by default.

For a separate candidate, use the off-diagonal entries of the matrix of cross-products of mean-centered columns weighted by $r-\bar r$. Start from its largest absolute off-diagonal entry when nonzero, fill up to four coordinates by the sum of squared connections to that pair, and diagonalize the restricted matrix with diagonal set to zero. Use the largest and smallest eigenvectors as axes $a,b$, each divided by the empirical standard deviation of its projection with a floor of 0.1. The function is $\tanh((a^\top z)^2-(b^\top z)^2)$. The sign ambiguity of each eigenvector cancels under squaring. Repeated eigenvalues may still change the fitted directions.

For each order 2, 3 and 4, use all groups if there are at most 96, otherwise draw 96 uniformly with replacement across groups. Initially take the binned split nearest equal counts on each variable. Screen on up to 768 rows of $A$ with the centered gain

$$
Q(P)=\frac{(P^\top r-(P^\top h)\sum r/\sum h)^2}
           {\sum h-(P^\top h)^2/\sum h+\lambda},\qquad P_i\in\{-1,+1\}.
$$

Keep the best product per order. On all of $A$ perform up to two cyclic sweeps to refine this group's thresholds. For coordinate $j$ multiply out its sign from the current product. Sum residuals and curvatures weighted by the remaining product into one histogram. Moving the cut across a bin subtracts twice its signed sums. Require both sides to contain at least 10% of $A$ and improve $Q$ by more than $10^{-10}$. Update the product before visiting the next coordinate. For $k$ columns and at most $b$ bins a sweep costs $O(k(|A|+b))$ and $O(|A|+b)$ temporary space. Keep the original proposal and add the refined one only in case of improvement. The [one-sweep proposition](../recovery091/theory.md) assumes a known group and population initialization.

Each direction then gets the [071 fit](../../src/boostpaths/contrast.py). For raw values $u$, write $v=u-\sum hu/\sum h$. Reject degenerate directions. Estimate the slope as $v^\top r/(\sum h v^2+\lambda\sum v^2/|A|)$, truncated to keep the magnitude of the centered slope contribution at most four, and add an intercept $\operatorname{clip}_{[-4,4]}(\sum r/(\sum h+\lambda))$. This fit uses a scale-aware penalty. The score for refining thresholds and the final fitted slope have distinct normalizations.

## Step and trajectory selection

On $B$ use the [two-coefficient bound and solver](../fast076/method.md). With $u=0.07T$, $v_j=0.35H_j$ and $b=F+u$ choose the displacement $d=-su+tv_j$ with $0\le s,t\le1$ maximizing

$$
(y-\sigma(b))^\top d-\tfrac12\sum_i q_i d_i^2-\gamma_\ell\sqrt{\sum_i q_i d_i^2},
\qquad q_i=\frac{\tanh(b_i/2)}{2b_i},\quad q_i(0)=1/4 .
$$

Use $\gamma_\ell=0.5+2.2\ell/(\ell+15)$ starting at round zero. The origin is feasible. A positive score lower bounds improvement over the proposed tree on $B$ for this step. It implies no test or trajectory guarantee. A nonzero challenger restarts search at the next step. Otherwise double the search interval up to 16. The tree-only path never searches.

Select lengths and weights from held-out loss curves via [path_weights](../../src/boostpaths/pathcontrast.py). Within a path the prior on an evaluated length $t$ is proportional to $1/(20+t)$ and sums to one. Multiply by $\exp(-n_{\rm val}\ell_t)$ using the mean validation loss. The selected length is the conditional median. The path weight is its total evidence normalized across paths. Refit each path from scratch on all training data for the selected number of rounds and average logits. The [six-path implementation](../../src/boostpaths/compact_six.py) additionally uses depths 8, 3, 5 and 7, with the middle two hybrid, as evaluated in [090](../090.md).

## Exact reference game

For a fixed reference row $z$ and input $x$, a coalition replaces its own groups of encoded columns in $z$ by the matching entries of $x$. The payoff is the logit. Groups may contain multiple indicators. This is a fixed-reference, marginal substitution game. Dependence-aware conditional expectations and probability-scale effects are different estimands.

**Claim.** For a fitted logit $F=c+\sum_s f_s(x_{J_s})$ with fixed supports, the Shapley values of every summand can be computed on just the groups intersecting $J_s$ and accumulated using the path weights. The result is exact for every grouping of columns.

**Proof.** In the marginal contribution of a group to a summand, all groups outside that summand are null. Restrict a uniformly random permutation of global groups to those touching the summand. All restricted orders have equal probability by symmetry. Thus the local permutation average equals the full permutation average of that term. Expectation commutes with the finite weighted sum. The constant and all offsets enter the reference prediction and cancel in each difference. The clipping and standardization of each coordinate commute with substitution. This is an application of an established decomposition, with [related work](related.md) documenting prior results.

The [discrete kernel](../../src/boostpaths/shapley.py) collapses changed bits of each player and enumerates its local game. A linear term contributes its weighted encoded displacement directly. The smooth kernel enumerates at most 16 masks, simultaneously switching all columns of a group. With $n$ explained rows and $p$ columns, input encoding and result allocation cost $O(np)$ per fixed number of paths. For a term with $k_s$ input positions or tests and $d_s$ distinct local groups, mask enumeration uses $O(n k_s2^{d_s})$ work plus $O(n k_s^2)$ for grouping tests in the current discrete implementation. The full tree tables cost $O(2^{k_s})$ space per tree. No enumeration over all $p$ columns is required. The maximum tree depth increases to eight for six paths. Multiple fixed reference rows can be averaged by linearity. Such averaging also requires averaging the reference logits.

## Development variant retained for reproduction

Optional prefix pooling fits nested tree tables on $A$, gives depth $j$ a score equal to a quadratic lower bound on $B$ at probe scale 0.5 minus $0.25j$ and takes the softmax of these scores. An ancestor table is constant on each of its descendant leaves, so all depths collapse into one table at the deepest address space. The pilot rejected this setting. The default uses no pooling. [Tests](../../tests/test_compact085.py) cover this identity, ridge increments, independent recomputation of product scores, leaf fitting and the reference game.
