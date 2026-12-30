# One sweep for a threshold product on known coordinates

This note studies a single point in the [training algorithm](../../src/boostpaths/compact_kernel.py), before the comparison to a tree. The support is supplied and the current logit is constant. The question is whether coordinate ascent can correct *all* the cut locations in a single sweep. Cyclic optimization of products of stumps has prior art, including [Kégl and Busa-Fekete, 2009, §2.3](https://icml.cc/Conferences/2009/papers/231.pdf). The analysis below concerns a centered, regularized score with a particular initialization. Priority of this proposition has not been established.

## Setting

Write $S_j(c)=2\mathbf 1\{X_j>c\}-1$, $T_j=S_j(c_j^*)$ and $T=\prod_{j=1}^k T_j$. The features are independent. Suppose $\mathbb E[Y\mid X]=\mu+\theta T$ with binary $Y$, $\theta\ne0$ and valid probabilities. At each coordinate the candidate list contains its true cut and a balanced cut $M_j$ with $\mathbb E M_j=0$. Every cut produces two nonempty population regions. Identify cuts with identical sign functions almost surely.

For constant starting probability $p_0$, the residual is $Y-p_0$ and the curvature is $h=p_0(1-p_0)>0$. For a product of candidate signs $P$ define

$$
L(P)=\frac{|\operatorname{Cov}(P,Y)|}{\sqrt{1-(\mathbb E P)^2+\rho}},\qquad \rho\ge0.
$$

With empirical moments and $\rho=\lambda/(nh)$, the unscaled gain of the threshold routine is $(n/h)\widehat L(P)^2$. Thus the argmax is independent of the starting residual offset. The initial probability enters via the regularizer.

## Proposition 1

Start from the product of balanced signs. In the population, one exact sweep maximizing $L$ one coordinate at a time recovers all true signs, in **any fixed order**, for every $\rho\ge0$.

**Proof.** Relabel coordinates in the update order. Just before step $j<k$, assume all earlier coordinates are correct. Write $W$ for the current product of the other coordinates. At least one of its factors is still balanced, so $\mathbb E W=0$. Independence implies $\mathbb E[W S_j(c)]=0$ for every trial cut. The objective reduces to

$$
L(W S_j(c))=\frac{|\theta|}{\sqrt{1+\rho}}\,
\prod_{\ell>j}\mathbb E[M_\ell T_\ell]\,
|\mathbb E[S_j(c)T_j]|.
$$

Two threshold functions on one coordinate have nested positive sets. For signs with means $u,v$ their expected product equals $1-|u-v|$. The unvisited factors are consequently $1-|\mathbb E T_\ell|>0$. The last factor in the display has magnitude one only for the true sign, since both signs are nonconstant and have the same orientation. Induction proves every update until the last.

On the last coordinate $W$ equals the true product of the others. Let $m=\mathbb E W$, $u=\mathbb E T_k$ and $v=\mathbb E S_k(c)$. Independence gives

$$
L(W S_k(c))^2/\theta^2
=\frac{(1-|v-u|-m^2vu)^2}{1-m^2 v^2+\rho}.
$$

On each interval $[-1,u]$ and $[u,1]$ this is convex. Indeed, the numerator is a square of an affine function, and the denominator $d$ is positive and concave for $k\ge2$ since $|m|<1$. For affine $a$ the ratio $a^2/d=\sup_z(2za-z^2d)$ is a supremum of convex functions. The values at $v=\pm1$ equal $u^2(1-m^2)^2/(1-m^2+\rho)$. At $v=u$ the value is $(1-m^2u^2)^2/(1-m^2u^2+\rho)$, strictly larger because $|u|<1$ and $x^2/(x+\rho)$ is strictly increasing for positive $x$. Convexity on the two intervals proves strict optimality at $u$. For $k=1$ the same comparison applies when $\rho>0$. For $k=1,\rho=0$, strict optimality follows from Cauchy–Schwarz and the impossibility of perfect correlation between distinct nonconstant nested signs. $\square$

**Implication.** For $j<k$ the population gap is the coefficient of the last absolute factor in the first display of the proof, times the separation of that factor from its best incorrect value. On a fixed grid with equally shifted true cuts, the first gap can shrink exponentially with order. A population statement alone does not justify early stopping after one empirical sweep.

## Proposition 2. A finite-grid bound

Assume fixed grids and an initial probability chosen independently of $n$ iid training pairs, with $M$ cuts summed over coordinates. When $\lambda=0$ define the empirical score to be zero for constant empirical signs. Let $\Delta>0$ be the smallest gap in $L$ on the deterministic correct sweep, and let every univariate sign mean have magnitude at most $a<1$. Choose $0<\epsilon<1-a$. Put

$$
d=1-(a+\epsilon)^2+\rho,\qquad
E=\epsilon(3/\sqrt d+d^{-3/2}).
$$

Suppose $\Delta>2E+\sqrt{\eta h/n}$ where $\eta\ge0$ is the numerical margin in the **unscaled** gain. For an empirical filter requiring both sides to have mass at least $\tau$, assume $a+\epsilon\le1-2\tau$. For an implementation that skips empty bins, take adjacent grid signs, including the extreme constant signs, to differ in expectation by more than $2\epsilon$.

Then the probability of exact recovery after one sweep is at least

$$
\max\{0,\ 1-2(3M+1)\exp(-n\epsilon^2/2)\}.
$$

**Proof.** Consider only the $M$ products encountered as candidates on the correct population sweep. For each, the empirical means of $P$ and $PY$ concentrate about their expectations. Include the $M$ univariate sign means and the mean of $Y$. Each variable has range at most two, so Hoeffding's inequality and a union bound give absolute errors at most $\epsilon$ simultaneously with the stated probability. This event also guarantees eligibility of all cuts. Independence of the coordinates implies $|\mathbb E P|\le a$. The covariance changes by at most $3\epsilon$, and the regularized variance changes by at most $2\epsilon$, with both variances bounded below by $d$. Using $|\operatorname{Cov}(P,Y)|\le1$ and the derivative of the inverse square root gives $|\widehat L-L|\le E$.

Until the first incorrect update all candidates belong to this fixed collection. The empirical difference in scores between the correct and every other cut exceeds $\sqrt{\eta h/n}$. The difference in squared scores is at least the square of this difference, sufficient to clear the gain margin. Hence no first error occurs. $\square$

The result covers the fixed grid of [experiment 091](../091.md) with $h=1/4,\eta=10^{-10},\tau=0.1,a=0.75$ and $\epsilon<0.05$. The probability bound is **zero** at all nine tested sizes and orders. Its use is to separate support, grid spacing, order and sample size in a sufficient condition. It gives no practical certification for those runs.

On a fixed grid with positive bin probabilities, fixed order, $a<1-2\tau$ and fixed positive curvature, take a sufficiently small fixed $\epsilon$. The positive gaps at $\rho=0$ imply consistency for fixed $\lambda$ by continuity. Strict slack at the mass filter matters. With population mass exactly $\tau$ on the smaller side of a true cut, the chance that the empirical proportion falls below $\tau$ can converge to one half. This result excludes quantiles learned on the training rows, a group selected using these labels, later nonconstant logits, and a full boosted predictor.

## Dependence can create a strict local maximum

Let $X_1,X_2$ each take values $0,1,2,3$ with joint mass $1/32+\mathbf1\{i=j\}/8$ per cell. All cells have positive mass and both marginals are uniform. Set $\mu=0.5,\theta=0.4$, both true cuts after level zero, and $\rho=0.01$. The matrix of $L^2$ for the three possible cuts, rounded to six decimals, is

$$
\begin{pmatrix}
0.095926 &0.019954 &0.000982\\
0.019954 &0.020559 &0.001484\\
0.000982 &0.001484 &0.003090
\end{pmatrix}.
$$

Both balanced cuts are after level one. The center strictly dominates every other entry in its row and column. The global maximum is at the correct pair. Extra coordinate sweeps cannot resolve this case. [Executable calculation](run.py) and [checks](../../tests/test_recovery091.py) are included.
