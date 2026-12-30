# 150. A finite certificate for the Shapley operator on at most eight players

## Result

Let $D=\{1,\ldots,d\}$ and let $A_d$ send a real game $e:2^D\to\mathbb R$ to its Shapley vector. Use the maximum absolute game value as the input norm. We allow a free value at the empty coalition because deployment can change the reference prediction. Define

$$
N_d=\max_{\|e\|_\infty\le 1}\|A_de\|_2.
$$

**Theorem.** The following squared norms are exact. The proof combines a reduction to finitely many signs with an exhaustive integer computation. The last column counts maximizers among the listed families with the chosen endpoint orientation.

| Players | $N_d^2$ | Families examined | Maximizers |
|---:|---:|---:|---:|
| 1 | $4$ | 1 | 1 |
| 2 | $4$ | 1 | 1 |
| 3 | $4$ | 2 | 2 |
| 4 | $4$ | 4 | 4 |
| 5 | $62/15$ | 12 | 2 |
| 6 | $104/25$ | 56 | 2 |
| 7 | $2236/525$ | 576 | 2 |
| 8 | $212/49$ | 16,640 | 2 |

For eight players one witness has $e(\varnothing)=-1$, $e(D)=1$. On proper nonempty coalitions take the sign of the sum of the corresponding entries of $(-5,-5,-5,3,3,3,3,3)$. None of these sums vanishes. The Shapley vector contains three entries $-9/14$ and five entries $11/14$. They sum to $2$ and their squares sum to $212/49$. This gives the lower bound without the full search.

## Why the enumeration suffices

For $d=1$ the only attribution is the endpoint difference. Take $d\ge2$ below. Write $\mathbf 1$ for the all-ones vector and $\mathbf 1_S$ for a coalition indicator. Group the positive and negative terms of the standard marginal-contribution formula by coalition. The columns $a_S$ of $A_d$ are

$$
a_\varnothing=-\mathbf 1/d,\qquad a_D=\mathbf 1/d,\qquad
a_S=\frac{d}{\binom dk k(d-k)}
       \left(\mathbf 1_S-\frac{k}{d}\mathbf 1\right),\quad 0<k=|S|<d.
$$

In particular, $a_{D\setminus S}=-a_S$ and every interior column is orthogonal to $\mathbf 1$. For any unit vector $v$, maximizing $v^\top A_de$ over the cube gives $\sum_S |v^\top a_S|$ by choosing the sign of each scalar product. Taking the maximum over $v$ gives $N_d$, by Euclidean duality and compactness. This justifies looking only at sign games.

Write $v=\alpha\mathbf 1/\sqrt d + \beta u$, with $u\perp\mathbf 1$, $\|u\|_2=1$, $\beta\ge0$ and $\alpha^2+\beta^2=1$. The endpoints contribute $2|\alpha|/\sqrt d$. We can choose $\alpha\ge0$ and the endpoint signs $-1,+1$. Interior signs are determined by $\sum_{i\in S}u_i$. Maximizing over the two components yields an exact variational identity, with $\mathbb E_k$ uniform over size-$k$ coalitions,

$$
N_d^2=\frac4d+
\max_{u\perp\mathbf 1,\ \|u\|_2=1}
\left(\sum_{k=1}^{d-1}\frac{d}{k(d-k)}
  \mathbb E_k\left|\sum_{i\in S}u_i\right|\right)^2.
$$

The maximum of the inner expression is positive. Permutations act by isometries, so take $u$ in increasing order. Directions with a tied coordinate or a vanishing proper subset sum lie in finitely many proper hyperplanes of the zero-sum subspace. Perturb a maximizing direction within that subspace, sort and normalize it. Generic directions approach the optimum by continuity. There are finitely many sign patterns, so one of them occurs on a subsequence and attains the optimum. Equivalently, signs selected at zero scalar products do not change the limiting dot product. This handles optima on walls.

Let $\mathcal P$ contain the positive proper nonempty coalitions in a generic sorted direction. The following implications are necessary.

1. Exactly one of $S,D\setminus S$ belongs to $\mathcal P$. The largest singleton is positive and the smallest is negative.
2. Replacing a member by a larger absent index preserves positivity. Adjacent shifts suffice because a right shift past occupied positions can move the rightmost occupied position first.
3. If $S,T$ are positive and disjoint, $S\cup T$ is positive. If both are positive and $S\cup T=D$, then $S\cap T$ is positive. In each case the indicated sum is the sum of the two positive subset sums, using $\sum_i u_i=0$.

**The converse is unnecessary.** The search keeps every family satisfying these rules. It contains at least one optimizer by the previous argument. Each retained family defines a game in the unit cube regardless of whether a real direction realizes its signs. Maximizing over this finite collection therefore gives both bounds on the unrestricted norm.

## Checkable finite step

The [implementation](run.py) has two searches. Both record a family by an integer bitset. Coalition $S$ has address $a=\sum_{i\in S}2^{i-1}$, with complement $2^d-1-a$. Bit $a$ of a record is one precisely when $S\in\mathcal P$. Endpoint bits are absent, with both signs prescribed separately above.

* **Direct search** — `by_closure` maintains positive and negative sets. Each new positive forces the opposite sign on its complement, all adjacent shifts and implications with earlier positives. Opposite requirements eliminate a branch. Once all implications are exhausted the lowest undecided address branches both ways. Every branch decides at least one complementary pair. Induction on the undecided pairs gives exhaustive coverage.
* **Clause search** — `by_clauses` starts from all forbidden inversions for arbitrary right shifts. It also lists all partitions into three nonempty blocks. A monochromatic partition is impossible. Three positive blocks violate disjoint union closure, and three negative blocks have positive complements violating full union intersection closure. Conversely each violation of either closure rule gives exactly such a monochromatic partition, since complementary pairs already have opposite signs. The checker branches from the highest unresolved address. For each forbidden pattern it tracks how many positive literals are still needed to violate it. Once only one remains, its complement must be positive. Patterns containing a known negative are discarded. The checker requires equality of the complete sorted lists and rejects duplicates.

For each retained game `column_table` computes $d!a_S$ by factorials. Since $\sum_S a_S=0$, twice the sum of positive columns, including the full coalition, gives $d!A_de$. Separately, `marginals` computes every coordinate from all directed edges $S\to S\cup\{i\}$, using multiplicity $d!/[d\binom{d-1}{|S|}]$. The two integer vectors must agree exactly and sum to $2d!$. Maximize the sum of squared integers and divide by $(d!)^2$ as a rational. No floating-point sign tests, optimizers or tolerances enter this calculation.

The [tests](../../tests/test_norm150.py) also construct the operator directly from player permutations, evaluate every sign game through $d=4$, and evaluate all complementary interior sign choices with fixed endpoints at $d=5$. The latter uses neither the shift rule nor the partition rule.

## Established combinatorics and scope of the calculation

The underlying sign arrangements have a long history. [Billera et al., *Maximal unbalanced families*, §1 and §3](https://arxiv.org/pdf/1209.2309) identify positive proper subsets of zero-sum vectors with chambers of the restricted all-subset arrangement in the generic maximal case. [Gutekunst, Mészáros and Petersen, §3.1, Definition 4](https://arxiv.org/pdf/1903.06595) describe the complementary sign representation of the resonance arrangement. [Epstein, *Trees*, Lemma 2.2 and Definition 2.5](https://arxiv.org/pdf/1602.00936) states the complement, disjoint union and full union intersection conditions for precells and distinguishes realizable cells.

The orbit counts give an external cross-check. [Kamiya, Takemura and Terao, §3.2, pp. 12–14](https://arxiv.org/pdf/1103.5179) study this arrangement under coordinate permutations. Their counts for four through eight coordinates are $4,12,56,576,16640$, matching the searches here. The proof above requires no published chamber count or assumption of realizability for every candidate. We use this established geometry to maximize a specific weighted Shapley norm and make no priority claim for the enumeration or its counts. [Further context on attribution bounds](../stream144/related.md) distinguishes this operator from spectral and coordinate bounds.

## Application and limitations

Suppose the omitted logit contributions, after constant replacement, are $e_t$ and satisfy $|e_t|\le r_t$ on every hybrid between the same observation and reference. Include mixture weights in these radii. If term $t$ depends on $s_t$ active groups, groups outside its support have zero marginal contribution. Deleting those groups preserves the uniform relative order of the remaining players. By linearity and the triangle inequality,

$$
\|\Delta\phi\|_2\le\sum_{t:s_t>0} N_{s_t} r_t
\le \frac{\sqrt{212}}7\sum_t r_t\quad\text{when every }s_t\le8.
$$

The last coefficient is about $2.08003$, independent of the total number of fields. One may apply the bound to individual tables even when a whole path uses many fields. Count the union of input fields actually used by the predicates. Depth alone does not bound this union for multivariate tests. A dependence through an earlier prediction must also be counted. A uniform bound only on the aggregate error does not imply the same bound on the sum of term radii. The sharpness statement applies to unrestricted games. Transformation to probabilities, conditional imputation, changes of reference or retraining require separate arguments.

## Reproduction

The [plan](plan.md) records that exploratory values preceded the freeze. From the repository root use Python 3.10 or later for the certificate. No model fitting is involved.

```sh
python -m research.norm150.run
python -m research.norm150.run --replay --workers 1
python -m pytest -q tests/test_norm150.py
```

The first command verifies the [frozen inputs](../../results/150/protocol.json), [archived games](../../results/150/games.csv.gz) and [rational results and witnesses](../../results/150/norms.json) using the clause search and both scoring formulas. The second additionally regenerates the closure search. In a clean copy without `results/150`, use `--freeze` followed by `--build` to create the files. Hashes of the CSV refer to its decompressed bytes.
