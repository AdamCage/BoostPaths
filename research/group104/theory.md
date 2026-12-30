# 104. What changes when a tree redraws a whole field?

[Implementation](../../src/boostpaths/group_tail.py) · [Independent tests](../../tests/test_group104.py) · [Earlier work on the estimator](../tail096/related.md)

An indicator block encodes one observation of one field. Redrawing its columns separately can make a fitted tree sensitive to the values of unreachable leaves. We identify the precise invariance recovered by a joint redraw, then give a bound for grouped attributions. The claims concern postprocessing a fixed fitted function. They do not imply that tree training selects the same function under different encodings.

## A constant tree becomes nonconstant

Encode three levels as $00,10,01$ with equal empirical frequencies. Let the leaf table in bit-address order be $(1,1,1,0)$. Every valid level has score one. The fourth cell is unreachable. Keep each bit independently with probability $1/2$ and otherwise draw it from its empirical marginal. Conditional on the original bits, the resulting bits are independent with success probabilities $x_i/2+1/6$. The new score is

$$
1-(x_1/2+1/6)(x_2/2+1/6).
$$

On the three valid inputs this gives $35/36,8/9,8/9$. The empirical mean is $11/12$. Restoring the original mean adds $1/12$, giving **$19/18,35/36,35/36$**. Replacing the unused entry by one would instead give a constant. A joint redraw of the field keeps the score at one for every valid level, regardless of that entry. This example fixes the retention probabilities to isolate the operator. A constant path by itself need not trigger adaptive shrinkage.

## Field operator and table implementation

Let $\mathcal X=\prod_{j=1}^d\mathcal X_j$ be the product of valid field domains. The empirical law $\nu$ of the reference rows can have arbitrary dependence. Write $\mu_j$ for its marginal on field $j$, and $\mu=\bigotimes_j\mu_j$. For a bounded tree sum $t$, define

$$
P_j t(x) = \int t(x_{-j},z_j)\,d\mu_j(z_j),
\qquad T_q = \prod_j [q_j I+(1-q_j)P_j],
\qquad C_q t=T_qt+\nu(t-T_qt).
$$

Here $q_j\in[0,1]$ is the probability of retaining the entire field. Each field draws a separate row. All its columns use the same draw. The intercept correction in $C_q$ preserves the empirical mean **logit** on the selected rows. It need not preserve mean probability. For a fitted path $a+t+h$ the code returns $a+C_qt+h$, leaving the non-tree corrections $h$ intact.

For a depth-$D$ oblivious tree, collect all bit positions testing field $j$ in one mask. The reference rows induce an empirical histogram of joint bit patterns under that mask. At fixed bits outside the mask, the histogram-weighted mean of the corresponding cells implements $P_j$. Interpolating each old cell with this mean implements one factor of $T_q$. Every factor leaves a constant unchanged. Their composition implements the expectation exactly on **all** $2^D$ bit addresses, including inconsistent addresses. From a valid input, the only reachable states for any one field are its original pattern and valid reference patterns. This computation requires no enumeration of the Cartesian product of reference rows.

## Proposition 1. Invariance on the product of fields

Let $e$ and $e'$ be two encodings acting separately on each field. Each field may use any number of columns, in any positions. Use the same raw reference rows in both systems. Suppose two fixed tree sums satisfy

$$
t_e(e(x))=t_{e'}(e'(x))\qquad \text{for every }x\in\mathcal X .
$$

Then for the same field probabilities $q$ their jointly smoothed and centered outputs agree on all of $\mathcal X$. This remains true for full paths if the unmodified remainder, including the intercept, also agrees there.

**Proof.** Couple both computations using identical field keep decisions and identical reference row indices for each redraw. Both inputs encode the very same hybrid raw point in $\mathcal X$. Hence the unsmoothed evaluations at the coupled points agree for every outcome. Taking expectations gives equality of the transformed tree sums. The empirical means of their changes also agree, which proves the centered statement. Linearity gives the ensemble result when path weights are unchanged. $\square$

**Adaptive probabilities.** If the full path functions agree on that product and the query rows and reference anchors correspond, every grouped coalition evaluates the same hybrid raw point. Thus every marginal contribution and its Shapley average agree. Averaging over anchors, centering over rows, scaling each path by its attribution RMS and computing agreement and retention preserve equality in exact arithmetic. The implementation uses up to four observed anchors when a field spans multiple columns. For singleton fields throughout, it keeps the original TailBoost center for compatibility. Switching between these regimes can change anchors. An encoded mean may have no valid raw representative. Adaptive invariance requires matching games in addition to the assumptions for fixed $q$.

Agreement on observed **joint** rows alone is insufficient. For two binary fields observed only at $00$ and $11$ with equal probabilities, the zero function and $t(x)=x_1(1-x_2)$ agree on both observations. Keeping field 1 and always redrawing field 2 gives $T_qt=x_1/2$. Centering gives $-1/4$ and $1/4$ at those two observations. Grouping solves within-field feasibility. Cross-field constraints can still be violated.

## Proposition 2. Contraction and a grouped attribution bound

The operators $P_j$ are commuting projections. Hence $T_qT_r=T_{q\odot r}$, with componentwise multiplication. Centered operators obey the same identity for fixed reference rows, since they preserve $\nu$-means and reproduce constants. Write $\operatorname{osc}_j(t)$ for the largest absolute difference between two valid inputs differing only at field $j$. For any valid anchor $b$ and query $x$, the grouped baseline Shapley value obeys

$$
|\phi_j(C_qt\,;x,b)|\ \le\ \operatorname{osc}_j(C_qt)
\ \le\ q_j\operatorname{osc}_j(t).
$$

**Proof.** Couple the redraws for such two inputs. The outputs coincide when field $j$ is redrawn. Otherwise their difference is bounded by the original field oscillation. The intercept cancels. Every coalition increment for player $j$ is a difference of this form. Shapley weights are nonnegative and sum to one. $\square$

There is a stronger statement for an **independent product background**. Define $t_S=\prod_{j\in S}(I-P_j)\prod_{j\notin S}P_jt$ and $q_S=\prod_{j\in S}q_j$. Expanding the identity yields the orthogonal decomposition $t=\sum_S t_S$ in $L^2(\mu)$, with $T_q t_S=q_S t_S$. Orthogonality follows by integrating over any field in the symmetric difference. Each such field centers one component while the other is constant in it. For $B\sim\mu$, a component $t_S$ contributes zero to the expected coalition value unless all fields in $S$ have entered, at which point it contributes $t_S(x)$. Each member has probability $1/|S|$ of entering last. Therefore

$$
\mathbb E_B\phi_j(C_qt\,;x,B)=\sum_{S\ni j}\frac{q_S}{|S|}t_S(x),
\qquad
\big\|\mathbb E_B\phi_j(C_qt\,;\cdot,B)\big\|_{L^2(\mu)}^2
\le q_j^2\big\|\mathbb E_B\phi_j(t\,;\cdot,B)\big\|_{L^2(\mu)}^2 .
$$

This last result averages over the product law before squaring. It does not cover the finite list of shared observed anchors in the adaptive rule. The oscillation bound does cover those anchors. Neither result guarantees smaller pointwise contributions after cancellations, improved ranking stability, lower predictive loss or better human understanding. A separate unsmoothed correction can even cancel a tree contribution before shrinkage and cease to cancel afterward.

## Positioning and empirical test

Product-space noise operators and their orthogonal decomposition are established tools, as in [Blais, O’Donnell and Wimmer, Section 2](https://www.cs.cmu.edu/~odonnell/papers/product-dists.pdf). Grouped players have direct precedent in [Jullum, Redelmeier and Aas](https://arxiv.org/abs/2106.12228). The specific research question is whether choosing field retention from grouped path explanations and integrating redraws into existing tree tables improves the fitted estimator. A useful ablation holds the trees and the field probabilities fixed, assigns each indicator its field probability, and varies only whether draws are shared within fields. A separate contrast can vary the rule for estimating probabilities. A comparison that changes both at once cannot identify which mechanism caused a difference.
