# Can a threshold product pass a conditional interaction test?

**Technical note for study 235.** This is a post hoc analysis of the confirmation rule. The bound did not determine candidate generation, prediction or the primary comparisons. The statement concerns attainable evidence for a fixed design. It does not imply power against a particular alternative, or control after adaptive reuse of the confirmation labels.

## Problem

A search proposes $k$ binary thresholds and an orientation using a sample separate from the confirmation labels. There are $m=2^k$ addresses. On the confirmation sample let $n_j$ be the number of observations and $z_j$ the number of successes at address $j$, with $N=\sum_j n_j$. Let $s_j$ be $+1$ on the favored side of the parity split and $-1$ on its complement. Either orientation gives $m/2$ cells of each sign.

The rule requires both an inclusive one-sided Fisher association test $p_F$ for the response versus the parity bit and an inclusive one-sided conditional test $p_C$ of zero highest-order logit contrast. As in [Zelen (1972), `4.3](https://digicoll.lib.berkeley.edu/record/113210/files/math_s6_v1_article-38.pdf#page=16), the second test fixes the sufficient statistics of all lower orders. See the [derivation and assumptions](theory.md) for conditional validity. Only the finite counting formulas are required below.

Put $a_j=z_j$ for $s_j=1$ and $a_j=n_j-z_j$ otherwise. An integer step $t$ adds $t$ to each of the transformed counts. Its multiplicity is

$$
W(t)=\prod_j\binom{n_j}{a_j+t},\qquad -\min_j a_j\le t\le \min_j(n_j-a_j).
$$

We take binomial coefficients outside their support to be zero. Thus $p_C=\sum_{t\ge0}W(t)/\sum_t W(t)$.

## Proposition 1 · A sharp lower bound for the joint criterion

For any fixed cell counts, including zeros, define

$$
D(n)=\sum_{r=0}^{\min_j n_j}\prod_j\binom{n_j}{r}.
$$

With unrestricted binary labels and a fixed orientation,

$$
\boxed{\displaystyle \min_{0\le z_j\le n_j}\max\{p_F(z),p_C(z)\}=\frac1{D(n)}.}
$$

The minimization ranges over integer successes. The minimum does not fix the class total in advance. With a prescribed class total this remains a necessary bound.

**Proof.** Write $A=\sum_{t\ge0}W(t)\ge W(0)>0$. For every feasible $r>0$,

$$
\frac{W(-r)}{W(0)}
=\prod_j\prod_{u=0}^{r-1}\frac{a_j-u}{n_j-a_j+u+1}
\le \prod_j\prod_{u=0}^{r-1}\frac{n_j-u}{u+1}
=\prod_j\binom{n_j}{r}.
$$

Consequently $1/p_C=1+\sum_{r>0} W(-r)/A\le D(n)$. To attain equality, assign a success to every row on the favored side and a failure to every other row. Then $a_j=n_j$, $A=W(0)=1$ and every term attains its bound. For $R=\sum_{s_j=1} n_j$ the Fisher upper tail at this endpoint is $1/\binom NR$. The $D(n)$ assignments counted by the conditional sample space all have exactly $R$ successes since $\sum_j s_j=0$. They form a subset of the $\binom NR$ possible assignments. Hence $p_F\le p_C=1/D(n)$ there. When $R=0$ or $R=N$, both values equal one. This proves sharpness.

The tests need not be ordered away from this endpoint. For example, take $n=(20,4,20,4)$, $z=(5,0,1,4)$ and favor even parity. This is the most favorable endpoint among five tables with the observed lower-order margins. Here $p_C=310080/76863360<1/200$ while $p_F=33341352/6540715896>1/200$. Even at this endpoint the association test prevents admission.

## Related work and scope

The conditional law is established in [Zelen (1972), equations 4.39–4.47](https://digicoll.lib.berkeley.edu/record/113210/files/math_s6_v1_article-38.pdf#page=16). Attainable significance has a long history in discrete inference, including [Tarone (1990)](https://doi.org/10.2307/2531456) and [LAMP](https://doi.org/10.1073/pnas.1302233110). [Papaxanthos et al. (2016), Proposition 1](https://proceedings.neurips.cc/paper_files/paper/2016/file/0a0a0c8aaa00ade50f74a3f0ca981ed7-Paper.pdf#page=5) study testability and pruning for a stratified association statistic. The present calculation is specific to the joint rule above. It fixes the design counts, varies the class total and all lower-order response margins, and gives a sharp threshold for a label-free feasibility check. We make no priority claim for the test or for the use of attainable significance.

## Corollary 1 · Required confirmation size

Among all nonnegative integer vectors $n$ of a fixed total $N$, a balanced vector maximizes $D(n)$. For two counts $a>b+1$, changing $(a,b)$ to $(a-1,b+1)$ does not decrease any product. For an index $r$ with positive old product the ratio is

$$
\frac{a-r}{a}\frac{b+1}{b+1-r}\ge1.
$$

A zero term cannot decrease. Repeating the operation proves the claim. Adding a row also cannot decrease $D$. This gives the following exact feasibility thresholds for $\alpha=1/200$.

| Thresholds | Cells | Minimum $N$ | Maximum $D$ at $N-1$ | Maximum $D$ at $N$ |
|---:|---:|---:|---:|---:|
| 2 | 4 | 13 | 164 | 275 |
| 3 | 8 | 16 | 129 | 258 |
| 4 | 16 | 24 | 129 | 257 |

For example, at $k=4,N=24$ eight cells of size one and eight of size two give $1+2^8=257$. The count concerns **confirmation rows**. Training in this study uses a separate minimum of 256 rows in the phase itself. A large sample still fails if a cell is empty. The table gives existence for some allocation of labels and cell sizes, not a sufficient sample size for learning.

## Corollary 2 · Pruning refinements

If an extra bit subdivides each original cell on exactly the same rows, write $n_j=b_j+c_j$. Vandermonde’s identity implies

$$
D(b,c)=\sum_{r\ge0}\prod_j\binom{b_j}{r}\binom{c_j}{r}
\le\sum_{r\ge0}\prod_j\binom{n_j}{2r}\le D(n).
$$

The second inequality is strict if all parent cells are occupied because the term with index one is then positive. Otherwise both sides equal one. Therefore if $D(n)<200$, every such refinement fails the two-test rule at level 0.005 regardless of orientation. This supports a label-free pruning check **only while retaining all existing cuts and the confirmation rows**. Reoptimizing those cuts or redrawing rows invalidates the nesting argument. The algorithm of 235 selects a single proposal and does not apply this pruning.

## Diagnostic on the observed margins

After observing the margins, the remaining table can move only along its conditional support. Both tails are smallest at the endpoint $U=\min_j(n_j-a_j)$, since the total number of successes stays fixed and the successes on the favored side increase by $m/2$ per step. The best conditional tail is $W(U)/\sum_t W(t)$. The best Fisher tail is evaluated at that same endpoint with the observed class total. This second check uses labels. It cannot be used to screen many proposals without accounting for selection.

[Code](support.py) partitions the logged decisions, in order, into the following disjoint groups. For cases reaching the second test, the classifications refer to the current orientation.

| Code | Explanation |
|---|---|
| missing | There was no candidate. |
| association | The proposal failed the first test. |
| empty | An empty cell makes the highest-order contrast unidentifiable. |
| small | All cells are occupied but $D(n)<200$. |
| fixed | The realized lower-order margins leave a single table. |
| coarse | The margins allow changes but neither the observed nor the most favorable feasible result can pass both tests. |
| weak | Passing is feasible with these margins but the observed table does not pass. |
| admitted | Both tests pass. No joint split beats the axis search in this phase. |
| used | Both tests pass and the joint split wins at least once. |

The endpoint check is conditional on the first test having passed for this diagnostic. The [CSV](../../results/235/support.csv) records one row per phase, including missing proposals. [Tests](../../tests/test_conditional_support235.py) compare the bound against exhaustive enumeration on small designs. All decisions about empirical performance come from the separate [frozen protocol](plan.md).
