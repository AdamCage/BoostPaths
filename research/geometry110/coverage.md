# A proposal limit for two consecutive four-column predicates

[Risk separation](../depth112/theory.md) · [Sampler](../../src/boostpaths/geometry.py) · [Exact calculation](coverage.py) · [Table](../../results/112/coverage.csv) · [Exhaustive tests](../../tests/test_geometry110_coverage.py)

This is a post hoc mathematical consequence of the estimator used in [112](../112.md). No observations or refits were added. It quantifies one way in which the twelve-column experiment is favorable.

## Assumptions

Use the distribution of Proposition 1 with $k=4$, one original sign per column and no transformations mixing columns before training. The $p\ge8$ eligible columns include all eight relevant signs. A fitted logit is a sum of at most $T$ **depth-two** trees. Each predicate uses at most four columns. Each tree gets one list of $m=\min(512,N)$ distinct four-column supports with $N=\binom p4$. The same list serves its root and children. All four-column predicates have to use members of this list. Other predicates may use at most three columns. Each list is uniform without replacement from the $N$ possible supports.

These assumptions describe the list generator in the all and wide arms of 112 under ideal sampling. Exhaustive enumeration is used for small lists. For large lists the implemented sampler can collect a random superset of distinct supports first. Its law is invariant under permutation of support labels, since accepted tuples are uniform after conditioning on distinct entries and sorting. Uniform subsampling of that superset preserves the symmetry. Row subsampling, family competition and path restrictions can remove opportunities.

## Proposition 3. Necessary coverage

Let $E_t$ denote the event that list $t$ contains two disjoint quadruples whose union is the eight relevant columns. There are $D=\binom84/2=35$ unordered complementary pairs. Each of the 70 quadruples contained in the eight columns belongs to precisely one such pair. The pairs are therefore disjoint as sets of **candidate indices**. The quadruples need not use disjoint columns across pairs.

For $(a)_j=a(a-1)\cdots(a-j+1)$, the probability of $E_t$ is

$$
q=\sum_{j=1}^{\min(D,\lfloor m/2\rfloor)}(-1)^{j+1}\binom Dj
\frac{(m)_{2j}}{(N)_{2j}} .
$$

Indeed, the intersection for $j$ specified pairs requires exactly $2j$ specified supports among the draws. Counting the lists containing these supports and applying inclusion-exclusion gives the formula. Its implementation uses rational arithmetic for $q$.

Write $L=H(1/2+u)$ and $R_*$ for the Bayes risk in Proposition 2. For independent lists define $Q_T=1-(1-q)^T$. For any training procedure using the stated additive class,

$$
\Pr\{R(\widehat F)<L\}\le Q_T,\qquad
\mathbb E R(\widehat F)\ge L-Q_T(L-R_*).
$$

**Proof.** If all events $E_t$ fail, a leaf path cannot mention all eight relevant columns. Achieving that coverage in two predicates requires exactly two disjoint four-column supports contained in the relevant set. The leaf expansion satisfies Proposition 1 even if different trees mention every column in aggregate. Thus the loss is at least $L$ when coverage fails, and at least $R_*$ on the complementary event. Averaging proves the result. An adaptive stopping rule can keep fewer than $T$ trees. The event that any of the first $T$ lists has coverage continues to upper bound success. $\square$

Independence between lists can be dropped by replacing $Q_T$ throughout by the union bound $\min(1,T D\,m(m-1)/(N(N-1)))$. For fixed $m$ the bound is $O(Tm^2p^{-8})$. It bounds the chance of escaping a **population** risk floor. It does not bound the probability of a low empirical validation loss.

## Consequences for the search

| Eligible columns | Quadruples | Coverage in 16 lists | Coverage in 768 lists | Expected risk lower bound, 768 lists and $u=0.20$ |
|---:|---:|---:|---:|---:|
| 12 | 495 | 100% | 100% | 0.509115 |
| 32 | 35,960 | 10.71% | 99.57% | 0.509557 |
| 50 | 230,300 | 0.276% | 12.42% | 0.598229 |
| 63 | 595,665 | 0.0413% | 1.963% | 0.608867 |
| 100 | 3,921,225 | 0.000953% | 0.04573% | 0.610818 |
| 200 | 64,684,950 | 0.00000350% | 0.000168% | 0.610864 |

Coverage only makes the split possible. Under full coverage the baseline learner still failed on all 16 draws with no root signal in 112. Increasing the number of rows used for screening can help select a proposed quadruple, yet it leaves the probability of its inclusion unchanged. Two separate mechanisms can fail before the second predicate is chosen.

This result does not cover depth three, where a path can use four, two and two columns, or other decompositions. It does not cover GeometryBoostSix, preprocessing across columns, repeated searches over independent fitted ensembles, or a method that constructs candidates adaptively using prior gradients. In particular, the row for 63 columns is a mathematical example, not a performance bound on any of the real tasks in 113.
