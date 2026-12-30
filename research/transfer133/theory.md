# Transferring a child contrast under changing parent composition

[Design](plan.md) · [Code](run.py) · [Kernel](../../src/boostpaths/adaptive_kernel.py) · [Checks](../../tests/test_transfer133.py) · [All 108 cases](../../results/133/cells.csv)

## 1. Profiling a nuisance level

In a comparison block $B$ let $p_i$ be a fixed working probability, $g_i=Y_i-p_i$, and $h_i>0$ the working curvature. On any current partition $\mathcal P$ use the inner product $\langle u,v\rangle_h=\sum_{i\in B}h_i u_i v_i$. Write $\Pi$ for the orthogonal projection onto functions constant on each populated parent. Each component of $\Pi u$ is a within-parent weighted mean. For a test with bit $b_i$ and a pilot slope $c_P$ fitted outside $B$, set $f_i=c_P b_i$ and $v=(I-\Pi)f$. The working improvement is

$$
Q(f)=\sum_i g_i f_i-\tfrac12\langle f,f\rangle_h.
$$

**Proposition 1.** With the same penalty on both sides, the score for a slope transferred to a new parent composition satisfies

$$
Q(v)=\max_{a\in {\rm im}\Pi} Q(f+a)-\max_{a\in {\rm im}\Pi} Q(a).
$$

**Proof.** Write $f=v+\Pi f$. Varying $a$ lets $\Pi f+a$ take any parent-constant value. Its cross term with $v$ vanishes. The two maximized parent terms cancel. This also proves invariance to adding a parent-specific constant to the working response $g_i/h_i$ at fixed curvature. A parent with only one observed side contributes zero.

The fixed-pilot predictor equals $v+\delta$ where $\delta_P=c_P(\pi_{BP}-\pi_{AP})$ and $\pi$ is the right-child curvature fraction. The difference in scores is exactly $Q(\delta)$. Either sign is possible. The profiled quantity measures separation after the current levels are allowed to adjust. A fixed deployment constraint on the parent offsets would change the target.

For an ordered pair, center the first contrast within the original parents and the second within their children, both on $B$. They are orthogonal. Their improvements add, so the sum of the two pre-attenuation scores equals the improvement of their sum. The second contrast is constant after each refined split, while its weighted mean within each first-level cell is zero. The same argument applies by induction to any fixed-depth table. Under pooled fitting the corresponding basis is orthogonal in the pooled measure. With ridge $\lambda>0$, moments $U=\sum g_i z_i$, $V=\sum h_i z_i^2$ for a centered bit $z$, and $c=\operatorname{clip}_{[-8,8]} U/(V+\lambda)$ (clipping the ratio), every attenuation $r\in[0,1]$ satisfies

$$
rcU-\tfrac12(r c)^2(V+\lambda)\ \ge\ r(1-r/2)c^2(V+\lambda).
$$

Indeed $cU\ge c^2(V+\lambda)$. This certifies the quadratic gain on those fitting rows before terminal clipping. It does not certify the applied logistic step or test error.

## 2. Bound on selecting the wrong nominee

Condition on pilot observations, all comparison features, fixed working probabilities and all randomness defining a finite set of candidate predictions $v_j$ and deterministic charges $C_j$. Assume independent $Y_i\sim {\rm Bernoulli}(\mu_i)$ on $B$ under this conditioning. Define $J_j=Q(v_j)-C_j$, let $*$ be a maximizer of the conditional expected score, and let $\Delta_j=E[J_*-J_j]>0$ for an inferior candidate. Then

$$
\Pr(\text{select an inferior candidate})\le
\min\left(1,\sum_{j:\Delta_j>0}\exp\left[-\frac{2\Delta_j^2}{\sum_{i\in B}(v_{ji}-v_{*i})^2}\right]\right).
$$

A zero denominator contributes zero. The norm is unweighted, even when centering uses curvature. **Proof.** The random part of $J_j-J_*$ after subtracting its expectation is $\sum_i d_i(Y_i-\mu_i)$ with $d_i=v_{ji}-v_{*i}$. For each term the log moment generating function is zero with zero derivative at zero. Its second derivative equals $d_i^2$ times a tilted Bernoulli variance bounded by $1/4$. Integration gives the upper bound $t^2d_i^2/8$. Apply the exponential Markov inequality to the sum and take $t=4\Delta_j/\sum_i d_i^2$. A union bound gives the claim, including ties. No independence between candidate scores is needed.

For a signed gap $D=b+\sum w_iY_i$ with negative mean, any $t\ge0$ yields the sharper computable option

$$
\Pr(D\ge0)\le \exp\left(tb+\sum_i\log(1-\mu_i+\mu_i e^{tw_i})\right).
$$

The script takes 60 bisections on the derivative in $[0,128]$. Any returned nonnegative value gives a valid bound in exact arithmetic. Signs are reversed for a positive mean. When the mean has the opposite sign from the *profiled* goal, bounding the probability of correcting the mean decision gives a lower bound on error.

**Scope of adaptivity.** One can union-bound the same event across a finite list of possible past decisions fixed before seeing $Y_B$. For example, with just the full-sample intercept in the first round, condition on all non-$B$ labels and consider each of the $|B|+1$ possible positive counts as an index for a hypothetical fixed intercept. Rebuild the nominees separately for each index. Sum bounds over indices, keeping the original independent label law for each hypothetical calculation. A selected index giving an inferior choice relative to its own hypothetical expectation implies one of these events. This argument avoids conditioning on the observed total, which would generally break independence. A list of all reachable earlier partitions can likewise handle a shared comparison block within a round, at a potentially large cost. Later rounds have responses embedded in their logits. Applying the single-comparison bound to those fitted logits as though fixed would be invalid. The calculations below concern only frozen proposals.

## 3. A sign reversal with exact discrete probabilities

Take $X,Z\in\{-1,1\}$ with $Z$ the product of two signs. On the pilot block let each of the four cells have size 100 and positive fraction $0.5+0.08X+0.20Z$. Use working probability 1/2, curvature 1/4, ridge 2. Both bits have $V_A=25$. The two moments $U_A$ are 16 and 40, so the pilot slopes are $16/27$ and $40/27$. On the comparison block $X$ stays balanced, $Z$ has positive fraction $q$ at either $X$, and the cell probabilities become $\mu=0.5+0.08X+0.20Z+s$. Compare axis and multivariate scores, subtracting 0.35 from the latter. The target is the better expected profiled score with this same charge.

Write $u=8X$, $v=40\,1\{Z=1\}-40q$ for recentering. For fixed pilot centering substitute $q=1/2$ only in $v$. With cell sizes $n_j$ and counts $K_j$, the observed score difference multiplied by $40\cdot27^2$ is the integer

$$
\sum_j \left[40\cdot27(v_j-u_j)(K_j-n_j/2)-5n_j(v_j^2-u_j^2)\right]-14\cdot27^2 .
$$

The code computes the laws of the two pairs of binomial counts by convolution on integer lattices. It sums the left and right tails separately at the exact integer threshold. No sampling or normal approximation enters these probabilities. Floating-point probability calculations are checked against exhaustive enumeration on smaller instances and the score is compared with the compiled kernel.

For $q=7/8$ and $n=1024$ the expected profiled margin favors the product by 22.2581 for every offset. The asymptotic mechanism is also direct. At these proportions the expected centered gap per observation before the fixed charge is about 0.02208. With $s=-0.20$ the fixed gap per observation before the charge is about −0.04428. Both have bounded, independent summands. As $n$ increases along this design the two error probabilities tend to zero and one respectively. This is a consistency separation for the profiled selection objective.

| Offset | Centered error | Fixed error | Fixed expected gap |
|---:|---:|---:|---:|
| −0.20 | 0.00130683 | 0.99990410 | −45.693 |
| 0 | 0.00543046 | 1.57 × 10⁻⁸ | 68.085 |
| +0.20 | 0.00390676 | 1.14 × 10⁻⁶⁵ | 181.863 |

In the first row the exponential calculation bounds centered error from above by 0.01109 and fixed error from below by 0.99905, up to rounding. The last two rows illustrate a limitation. An offset that reinforces the correct decision can make the fixed rule more reliable at a finite sample size. Under balanced composition the two rules agree for every possible response. The deliberately shifted design is a mechanism test. It gives no estimate of the prevalence of such shifts under random splitting in a real data set.
