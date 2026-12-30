# GeometryBoost. Node-local search with an explicit explanation budget

[Python API](../../src/boostpaths/geometry.py) · [Kernels](../../src/boostpaths/geometry_kernel.py) · [Examples](../../results/110/GeometryBoost.html) · [Related work](related.md) · [Separation](../depth112/theory.md)

## Local alternatives

Let $F_i$ be the logit at the beginning of a round. Use $p_i=\sigma(F_i)$, negative gradient $g_i=y_i-p_i$, and curvature $h_i=\max(10^{-6},p_i(1-p_i))$. Normalize each column as $z_j=(x_j-\mathrm{median}(x_j))/s_j$ using the training standard deviation, with unit denominator on constants. The starting intercept is $\log[(n_1+0.5)/(n_0+0.5)]$.

For each tree sample up to 16,384 rows without replacement and randomly partition them into proposal rows A (70%, rounded down) and comparison rows B. A node sees only rows routed to it by its ancestors. A common rule need not be shared by sibling nodes. All tests are strict inequalities, with equality routed left.

| Family | Right branch | Conditions offered |
|---|---|---|
| Axis | $z_j>t$ | Up to 63 empirical quantile cuts per column, retaining all gaps on low-cardinality columns |
| Projection | $w_jz_j+w_kz_k>t$ | Normalized sum, difference and a locally estimated direction |
| Radial | $z_j^2+z_k^2>t$ | A ball about the two marginal medians on standardized axes |
| Product | $z_jz_k>t$ | A hyperbolic boundary, with a sign interaction at zero |
| Parity | $\prod_{j\in S}\operatorname{sign}_+(z_j)>0$ | Walsh characters of two, three or four bits, with $\operatorname{sign}_+(v)=1$ for $v>0$ and $-1$ otherwise |

The last test partitions by parity. Either branch can be the positive class. At nonzero coordinates a product cut at zero already realizes a two-sign parity, so removing the explicit parity family primarily tests its higher orders. The radial family has no learned translation or rotation. The tests do not represent unrestricted quadratics.

The learned projection direction is the normalized restriction to the pair of the vector

$$
b_j=\sum_{i\in A_{\rm node}}z_{ij}(g_i-\bar r h_i),\qquad
\bar r=\frac{\sum_i g_i}{\sum_i h_i+10^{-12}} .
$$

This centers a local weighted correlation with the Newton target. Skip the direction if its norm is below $10^{-12}$. The fixed ablation drops this direction and charges for the remaining number of candidates. It retains all other families. It does not isolate a change in direction while holding that charge fixed.

## Two-stage selection

Draw at most 96 pairs, 512 triples and 512 quadruples among nonconstant columns per tree, enumerating all supports when possible. The lists are shared by the nodes of the tree. Ambient dimension can be large without allocating a dense fourth-order array. Keep a multivariate support only if the resulting path uses at most eight distinct columns, reserving one new column per remaining level. Thus every axis test remains available. The limit can be lowered by the user to a number at least as large as the depth.

On A, find the best axis test across columns by histogram search. For other families screen on the first $m=\min(256,|A_{\rm node}|)$ proposal rows after routing. For projections and products, use thresholds $-15,-14,\ldots,16$ times $3/16$. For radial tests use $1,\ldots,32$ times $1/4$. For each split with eligible children $L,R$, maximize

$$
\frac{G_L^2}{H_L+\lambda'}+\frac{G_R^2}{H_R+\lambda'},\qquad
G_J=\sum_{i\in J}g_i,\quad H_J=\sum_{i\in J}h_i .
$$

The axis search uses $\lambda'=\lambda$ and at least eight A rows per child. A screened search uses $\lambda'=\lambda m/|A_{\rm node}|$ and a proportional minimum child count rounded up, at least two. Only the leading candidate of each family advances. Reject the family if its leader violates the full A child minimum. Other candidates of the rejected family do not get a second chance.

Compute $v_J=\mathrm{clip}_{[-4,4]}G_J/(H_J+\lambda)$ on the full A rows of each child, where clipping acts on the entire ratio. Evaluate the following score on the node's comparison rows C, by default B when at least eight are present, otherwise A. With the guard disabled always take C = A.

$$
\sum_{i\in C} (g_i v_{J(i)}-\tfrac12 h_i v_{J(i)}^2)
-\frac{\lambda|C|}{2|A_{\rm node}|}(v_L^2+v_R^2)
-\mathbf 1_{\rm multi}\gamma\left(|S|-1+\log(1+M_f)\right).
$$

$M_f$ counts the tried supports or directions within family $f$, before optimizing scalar cuts and excluding inadmissible supports. It does not count every threshold. Default $\gamma=0.25$. The highest score wins, ties favor the earlier family, axis first. There is no additional no-split contender. Stop at maximum depth, insufficient rows or no admissible split. The terminal ablation also stops both children immediately after a multivariate predicate. The root ablation disallows further multivariate predicates after level zero.

Estimate each final leaf on all sampled A and B rows routed to it, with the same clipped update and penalty, multiplied by the learning rate. Update all training logits, including those outside the sample. This procedure uses a second-order surrogate at the current logits. It gives no guarantee of validation or population loss reduction. The comparison and proposal samples in a node can share information through earlier rounds, ancestor choices, and final leaf estimation. The split is a local regularization device.

## Exact explanations

For fixed reference $r$, query $x$ and a partition of columns into original fields, the game value for coalition $S$ is the raw score at the row taking the fields in $S$ from $x$ and all others from $r$. Consider leaf $l$ with coefficient $a_l$ and path tests $P_l$. Its game is

$$
v_l(S)=a_l\prod_{t\in P_l}\mathbf1\{\text{predicate }t\text{ routes the hybrid row toward }l\}.
$$

Let $D_l$ be the union of **distinct fields** in these tests. A field outside $D_l$ is a dummy, and the restriction of a uniform permutation to $D_l$ is uniform. Thus leaf $l$ contributes to $j\in D_l$ exactly

$$
\sum_{S\subseteq D_l\setminus\{j\}}
\frac{v_l(S\cup\{j\})-v_l(S)}{|D_l|\binom{|D_l|-1}{|S|}} .
$$

Sum this expression over leaves and trees by linearity. Repeated uses of the same field flip together, even across different predicates. All leaves are included, since a hybrid row can visit a different leaf from either the query or the reference. The implementation uses one scratch vector, a path buffer and a table of at most 256 scores per query and leaf. Work per query scales as $O(\sum_l 2^{s_l}(4d_l+s_l))$ for $s_l=|D_l|\le8$ and path length $d_l$. The total number of fields reached anywhere in the ensemble is unrestricted.

The result reconstructs $F(x)-F(r)$ exactly in real arithmetic. It does not explain the probability additively. Substitutions can form unrealistic hybrids, and a different reference can change both magnitudes and signs. Exactness alone says nothing about refit stability. For a common reference the [six-path model](../../src/boostpaths/geometry_six.py) simply averages these values with the other five exact path games using their learned logit weights.
