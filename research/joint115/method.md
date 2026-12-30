# Joint search over small multivariate predicates

[Implementation](../../src/boostpaths/joint.py) · [Derivation of the risk floor](../depth112/theory.md) · [Conditional nomination probability](../certify120/theory.md) · [Reference calculations](../../tests/test_joint115.py) · [Prior work](related.md)

## Representation

A round adds $\eta T(P(x),Q(x))$ to a binary logit. $T$ holds four scalar values, $P,Q$ are binary predicates and $Q$ is shared by both branches of $P$. Stumps and, if no eligible candidate remains, a constant are possible. Every predicate uses at most four input columns. A tree may use eight. This specialization of [GeometryBoost](../geometry110/method.md) trades independent child conditions for a search that can select both levels at once. The general node-local model remains available when the two branches require different tests.

The dictionary is constructed on the fitting partition only. Use $z_j=(x_j-\mathrm{median}(x_j))/\mathrm{sd}(x_j)$ with unit scale for constant columns. Candidate cuts include at most 15 single-feature thresholds per column. For up to 96 pairs of active columns also test $(z_j\pm z_k)/\sqrt2>0$, $z_j^2+z_k^2>c$ for $c\in\{0.75,2.25\}$, and $z_jz_k>c$ for $c\in\{-0.75,0.75\}$. Include positive sign products on up to 96, 512 and 512 subsets of size two, three and four, respectively, using sign $-1$ at zero. These predicates define branches. All predictions below either branch can depend on the other predicate.

## Coverage before scoring

On each round sample $m=\min(n,16384)$ rows without replacement. Use the first $\lfloor0.7m\rfloor$ rows as $A$ and the remaining rows as $B$. Draw 96 tests when possible, initially allocating half to each broad type and filling unused capacity. Include the previous winning tests again. At the first step, if at most 512 quadruples exist, include all sign products in the dictionary. For example, 12 binary columns give 12 axis tests and 84 sampled multivariate tests before taking the union with all sign products.

Otherwise the guided variant also proposes up to two four-column tests at the first step. Scan the first $s\le3072$ rows of $A$ and up to 100 uniformly sampled active columns. For a parity bit $b$ with $c=\sum_i b_i$ in $[0.1s,0.9s]$ use

$$
\frac{(\sum_i b_i y_i-c\bar y)^2}{c(s-c)}.
$$

This ranks the squared contrasts between branch means with the usual size factor. After selecting the first set, remove its columns and flip $y_i$ where its parity bit is one. Repeat on the remaining columns. With responses recoded as signs, this flip multiplies the response by the first parity sign. Thus a joint component aligned with the first nomination becomes a marginal component in the second search. A weak first signal can be enough. In the fully symmetric case a large dictionary of possible first tests still defeats this procedure.

## Nomination, comparison and refit

Let $p_i=\sigma(F_i)$, $g_i=y_i-p_i$, $h_i=\max(10^{-6},p_i(1-p_i))$. The intercept has probability $(\sum_i y_i+1/2)/(n+1)$. Screen on $r=\min(384,|A|)$ rows. Let $D$ be the binary matrix of tests by screening rows. The matrices

$$
D D^\top,\quad D\,\mathrm{diag}(g) D^\top,\quad D\,\mathrm{diag}(h)D^\top
$$

supply counts and both moments for cell 11. Diagonals supply marginal sums and subtraction gives the remaining cells. These products are computed in single precision. For cell sums $G_c,H_c$ set $a_c=H_c+\lambda r/|A|$. The score $\sum_c G_c^2/a_c$ is twice the optimum of the separable ridge-regularized quadratic surrogate. Require at least $\max(1,\lceil m_{\min}r/|A|\rceil)$ examples per cell. Nominate the best axis stump, multivariate stump, axis pair, mixed pair and multivariate pair where feasible. Also compare the previous winning structure if available.

The greedy control requires the highest-scoring stump in each new pair. The contrast control uses $s=(1,-1,-1,1)$ in binary cell order and scores pairs by

$$
\frac{\left(\sum_c s_cG_c/a_c\right)^2}{\sum_c 1/a_c}.
$$

Indeed the additive four-vector constraint is $s^\top v=0$. Projecting the free Newton vector onto that hyperplane in metric $\mathrm{diag}(a)$ gives exactly this squared distance. The score removes the part representable by main effects on the two bits in this metric.

Recompute full $A$ statistics for each nominee, enforcing at least $m_{\min}=4$ rows per cell. With $v_c=\mathrm{clip}(G_{A,c}/(H_{A,c}+\lambda),-4,4)$ maximize

$$
\sum_c \left(v_c G_{B,c}-\tfrac12 v_c^2(H_{B,c}+\lambda |B|/|A|)\right)-\gamma C,
$$

where $C=d_P-1$ for a stump and $C=d_P+d_Q$ for a pair of arities $d_P,d_Q$, with $\gamma=0.12$. For fewer than eight comparison rows or the reuse control substitute $A$ for $B$. The rule selects the best eligible score even if it is negative. Refit the leaf values on $A\cup B$ with one ridge and the same clipping, then multiply by the learning rate. The two subsets are disjoint within a round. Earlier rounds and the intercept use overlapping data, so the comparison provides no independent test-set guarantee.

## Computational and interpretation budgets

For $d$ screened tests the pair stage uses $O(rd^2)$ arithmetic and $O(rd+d^2)$ memory. The initial sign scan costs $O(\binom{p'}4\lceil s/64\rceil)$ word operations for $p'\le100$ and a second pass with four fewer columns. Thus the search can be expensive well before the cap. No matrix indexed by pairs of training examples is required. Standardization and predicting on all training rows incur separate costs.

For a fixed reference row $z^*$ and a set of original fields $S$, define $f(S)=F(x_S,z^*_{-S})$. Each leaf is its value times the indicator of its path. Enumerating this game on just the changed groups of columns used by that leaf suffices by the dummy-player property. Linearity gives the exact logit contributions by summation, using at most $2^8$ coalitions per leaf. Grouped play replaces all columns of one field simultaneously. Summing individual column attributions generally gives a different result. Changing the reference changes the question. The game has no causal interpretation.

[PairedTableBoost](../../src/boostpaths/paired.py) inserts this learner into the third of six paths with learning rate 0.12 and ridge 2. Path and length weights are described in [072](../072.md). Its other trees can use [conditional leaf averaging](../six116/projection.md). The single-path support argument applies to the new path, and the other paths use their own explanation routines. All paths share the same reference for each explanation. See [replication](reproduce.md) for a runnable example.
