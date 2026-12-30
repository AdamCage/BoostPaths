# AdaptiveTableBoost. Implementation and estimand

[Split search](../../src/boostpaths/adaptive_split.py) · [Kernels](../../src/boostpaths/adaptive_kernel.py) · [Path selection](../../src/boostpaths/adaptive_paths.py) · [Public classifier](../../src/boostpaths/adaptive_table.py) · [Concentrated variant](../concentrate139/method.md) · [Prior work](related.md)

## 1. One symmetric table

Let $F_i$ be the current training logit, $p_i=\sigma(F_i)$, $g_i=y_i-p_i$, $h_i=\max(10^{-6},p_i(1-p_i))$. The initial logit is $\log[(n_1+0.5)/(n_0+0.5)]$. All tests on a level share an address bit. A different increment is estimated in each populated parent cell. The depth is four by default. Allow at most eight distinct encoded input columns per table.

Use only training rows to center columns by medians and scale by standard deviations. If a median equals the maximum, use the midpoint of the two extrema for that column. Replace zero scale on a constant by one. The following dictionary is fixed within a fit, including the cut grids.

| Candidate | Scalar on standardized columns | Grid |
|---|---|---|
| Axis | $z_j$ | Up to 48 bins |
| Sparse oblique | $(z_j\pm z_k)/\sqrt 2$ | Up to 16 bins |
| Radius squared | $z_j^2+z_k^2$ | Up to 16 bins |
| Product | $z_jz_k$ | Up to 16 bins |
| Parity | Product of two to four signs at zero | Two values when nonconstant |

A strict greater-than test directs a row right. The ordinary bank draws up to 72 supports of each arity from two through four, with the four additional continuous maps for pairs. Each step samples up to 16,384 rows without replacement and puts the first 70% rounded down in $A$, the rest in $B$. Offer 90% of active axes rounded up, and up to 24 nonconstant multivariate maps. Ordinary multivariate winners from the last round have priority within that capacity. Reuse a map identity, then search its thresholds anew.

For every candidate and current parent use the moments on block $D$,

$$
U_D=\frac{H_LG_R-H_RG_L}{H_L+H_R},\qquad V_D=\frac{H_LH_R}{H_L+H_R},
$$

where $G,H$ are gradient and curvature sums in each child. Zero child mass means zero contribution. This is the Newton regression of $g/h$ on the centered right-child indicator with curvature weights. Rank all affordable thresholds on $A$ by $\sum U_A^2/(V_A+2)$ and retain the best per family, axis and multivariate. At least one parent must have both child masses above $10^{-10}$. For each nominee compute $c_A=\operatorname{clip}(U_A/(V_A+2),-8,8)$ separately by parent.

On $B$ compute $L=\sum c_AU_B$ and $E=\sum c_A^2 V_B$. The score is $L-E/2-0.35(k-1)$ for a $k$-column condition. When fewer than eight rows are available in $B$, use $A$ for the comparison. The top valid score wins even if negative. Attenuation of the selected level is

$$
r=0.35+0.65\operatorname{clip}(L/(1+E),0,1).
$$

Recompute slopes on the pooled rows and multiply by $r$. For right-child curvature fraction $\pi$, add $-r\pi c$ on the left and $r(1-\pi)c$ on the right. Initial table value is the pooled gradient divided by pooled curvature plus ridge in the denominator. Accumulate refinements, clip the final leaf sum to $[-4,4]$, and multiply by 0.1. The hypotheses and qualifications for interpreting the score as a profiled criterion are in the [proof](../transfer133/theory.md).

The standalone `AdaptiveSplitBoost` defaults to `mode="adaptive"`. Its first round may nominate a pair of sign predicates using the [115 search](../joint115/method.md). They compete again at subsequent roots as a single offer of two levels. The offer sums their two scores before structural charges and subtracts $0.35(k_1+k_2)$. Individual level attenuation is retained. The public ensemble instead defaults to `mode="single"`, the [choice in 128](../128.md). Each level still admits multivariate tests. `mode="axis"` restricts only this path.

## 2. Path and length selection

Fit five inherited paths and one adaptive path, at index 2 starting from zero. The [base configuration](../../src/boostpaths/compact_six.py) and [refit path](../../src/boostpaths/paired.py) specify the other learners. Path six uses depth eight, ridge 0.3 and learning rate 0.10 from 2048 inner training rows and a different sampling rule above 16,384. Each path stops after 50 nonimproving steps or 768 total steps. Keep the validation logits of each visited prefix. One candidate is a pair of path and length. Within a path the prior is proportional to $1/(20+t)$ at positive length $t$, and each path receives one sixth of prior mass.

Generate 16 pairs of opposite balanced signs on validation rows. For each draw every row gets weight zero or two, with one weight one for odd size. Multiply the prior by the exponential of negative weighted total log loss, then normalize across all candidates. Average the 32 normalized vectors. The marginal of a path is its final weight. Select the lower conditional median as its refit length, using one step for zero mass. A tuning option retaining multiple prefixes is specified in the [weighting note](../blend128/related.md). All paths refit on the full supplied training set.

The five inherited paths receive the [projection of 116](../six116/projection.md), using agreement across six standardized sets of training attributions. Its strength is $0.10\min(1,2000/n)$. Even a path with negligible prediction weight can influence this projection. The adaptive tables keep their within-level attenuation. Combine path logits by a convex sum, then apply the logistic link.

## 3. Exact explanations and cost

For a fixed reference row $r$, groups of columns are players. A coalition substitutes the query columns of its players and leaves all others at $r$. Values are logits for `classes_[1]`. For each adaptive tree enumerate the game only on the union of groups it actually reads, at most eight. Every other player is a dummy. Conditional on the set of preceding active players, a uniform full permutation induces the same relative order as a uniform active permutation. This gives exact Shapley values by the reduced enumeration. Linearity combines these with the [existing path decompositions](../../src/boostpaths/shapley.py), including the grouped game. All paths use the same reference. The expression is not a probability decomposition. Interventions can be off the empirical support.

With $m$ sampled rows, $M$ proposed maps, at most $K$ bins and depth $D$, the core screen requires $O(M(mD+K2^D))$ operations per round plus bounded-arity checks. Precomputation stores one byte per row and quantized map plus data, cut and working arrays. A tree with $s$ active groups uses $O(2^s(D+s))$ operations per query up to bounded map arity, with $s\le8$. These bounds omit the optional pair search, five other paths and validation traces. The default weight procedure stores $8n_{\rm val}\sum T_k$ bytes of double-precision logits alone. The measured peak was [1322 MiB](../135.md) on one large task. There is no dense square matrix indexed by pairs of rows.

## 4. A separate accuracy–compactness trade-off

[ConcentratedTableBoost](../../src/boostpaths/concentrated.py) averages three fits and then projects their tables using grouped training contributions. The public threshold of 0.65 was evaluated after the first external results were available. Setting it to zero keeps the ordinary three-fit mean. [The derivation](../concentrate139/method.md) includes an absolute field sensitivity bound and a counterexample to monotone local attribution shrinkage.
