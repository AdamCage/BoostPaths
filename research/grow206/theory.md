# Growing a parity support from median products

This population result extends [Lemma 1 and Theorem 2](../seal201/gain.md). It is an exploratory argument for a search rule. [Exact rational checks](../../tests/test_growth_theory206.py) exercise the rule on small finite grids.

## Setting and algorithm

Let $U_1,\ldots,U_p$ be independent uniforms on $(0,1)$, for instance independent continuous inputs expressed in probability coordinates. Let $S$ be an unknown support with $1\le d=|S|\le4$. Define

$$
t_j(u)=2\mathbf1\{U_j\ge u\}-1,\qquad
T_A=\prod_{j\in A}t_j(q_j),\qquad
\mu_j=1-2q_j,\quad m_A=\prod_{j\in A}\mu_j
$$

for $A\subseteq S$, with $0<q_j<1$ and $m_\varnothing=1$. Assume integrable $g$, constant curvature $h=H>0$, and $E[g\mid U_1,\ldots,U_p]=a+bT_S$ with $b\ne0$. All comparisons use the same fixed $\lambda>0$ and the profiled population score

$$
D(s)=\frac{\operatorname{Cov}(g,s)^2}{H\operatorname{Var}(s)+\lambda}.
$$

1. Evaluate the median products $Z_A=\prod_{j\in A}t_j(1/2)$ over **all** nonempty subsets of size at most four. Keep any maximizer.
2. On that support, sweep once in any fixed coordinate order, maximizing $D$ over one threshold at a time.
3. Holding every existing cut fixed, try each unused coordinate and optimize the threshold of its new multiplicative sign. Append the best candidate only if it strictly improves the score. Repeat until no improvement is possible or the support has size four.

Use the full interval $[0,1]$ or fixed grids containing the medians and the corresponding true cuts. The threshold step evaluates the actual product score, including its denominator. There is no intervening cost for increasing order.

**Proposition.** The rule recovers exactly $S$ and every $q_j$, irrespective of ties among winning seeds or additions. It needs one sweep over the seed and exactly $d-|A|$ accepted additions from a winning seed $A$.

## Proof

**Screening.** Each median product has mean zero and variance one. A product containing a nuisance coordinate has zero covariance with $g$ because that independent centered sign is absent from the conditional mean. For $A\subseteq S$, independence gives

$$
\sqrt{D(Z_A)}
=\frac{|b|}{\sqrt{H+\lambda}}
\prod_{j\in A} r_j \prod_{j\in S\setminus A}|\mu_j|,
\qquad
r_j=E[t_j(q_j)t_j(1/2)]=1-|\mu_j|.
$$

The full support scores strictly above zero since all $r_j>0$. Every maximizing seed is therefore a subset of $S$ and includes every $j$ with $\mu_j=0$. Every omitted factor has nonzero mean.

**Refining the seed.** Independence and iterated expectation imply

$$
E[g\mid U_A]=a+b\,m_{S\setminus A}T_A.
$$

The coefficient of $T_A$ is nonzero. Theorem 2 of the linked note applies to this induced regression and recovers each cut in one sweep. This includes singleton seeds. From this point on the current sign is $T_A$, with $V_A=1-m_A^2>0$. The induction invariant is $A\subseteq S$ with all its thresholds correct and $m_{S\setminus A}\ne0$.

**Adding a signal.** For a missing $j\in S\setminus A$, put $B=A\cup\{j\}$. Conditioning on $U_B$ gives the same regression form with coefficient $b\,m_{S\setminus B}\ne0$. Lemma 1 applies with coefficients divided by $H$. Among signs $T_A t_j(u)$, the unique maximizer is $T_B$. Any $u\ne q_j$ disagrees with $T_B$ on a set of probability $|u-q_j|\in(0,1)$, so neither orientation is attained.

For the size of the improvement, set $\psi(v)=v^2/(Hv+\lambda)$. Then

$$
D(T_A)=b^2 m_{S\setminus A}^2\psi(V_A),\qquad
\frac{D(T_B)}{D(T_A)}
=\frac{\psi(1-m_A^2\mu_j^2)}{\mu_j^2\psi(1-m_A^2)}
\ \ge\ \frac{1}{\mu_j^2}>1.
$$

Indeed $0<|\mu_j|<1$ and $\psi$ is strictly increasing on positive arguments, with derivative $v(Hv+2\lambda)/(Hv+\lambda)^2$. The increase remains strict when $m_A=0$, even though both variances then equal one. This formula favors the missing coordinate with smallest $|\mu_j|$.

**Adding a nuisance.** For $\ell\notin S$, let $s=T_A t_\ell(u)$ and $\nu=1-2u$. Conditioning on the full input vector before taking expectations gives $\operatorname{Cov}(g,s)=\nu\operatorname{Cov}(g,T_A)$ and $\operatorname{Var}(s)=1-\nu^2m_A^2\ge V_A$. Thus $D(s)/D(T_A)\le\nu^2\le1$. Endpoints, if offered, tie the old score and are rejected.

Whenever a signal is missing, every best addition is a signal with its exact threshold. This preserves the invariant. At $S$ no addition can improve the score, which proves the claim.

The same induction covers the extra sweeps in [the simulation plan](plan.md). At each recovered support the induced regression and Lemma 1 make the current cut the unique optimum for every coordinate. Repeated population sweeps therefore leave it unchanged. The proposition applies to the all-order median start with growth, called `growall` in the plan.

## Why include lower orders?

In the screen a true coordinate contributes $1-|\mu_j|$ if included and $|\mu_j|$ if omitted. A maximizing subset includes all $q_j\in(1/4,3/4)$, may include either quarter boundary, and omits the more extreme coordinates whenever this leaves a nonempty seed. If all cuts are strictly outside the closed middle half, a best seed is a singleton maximizing $r_j/|\mu_j|$. A tie among such singletons still permits growth.

For cuts $(1,7,1,7)/8$, a singleton preserves $27/256$ of the common scale $|b|/\sqrt{H+\lambda}$ in $\sqrt D$. The four-way median product preserves $1/256$. Their gain ratio is **729**. For cuts $(2,6,2,6)/8$ every nonempty true subset ties at $1/16$ of this scale. For four medians only the full support has a positive population score. The [fixed-order simulation](../seal201/sweep.md) illustrates the screening problem, without testing the growth rule.

Restricting the seed to one coordinate (`grow1`) also succeeds if at most one true sign has zero mean. At least one true singleton then scores positively and any positive singleton includes every zero-mean sign. With two or more zero-mean signs every singleton ties at zero, including any nuisance candidates. For cuts $(4,4,1,7)/8$ the winning all-order seed consists of the two centered signs. Its median gain is **81** times that of the full product.

The population advantage is relative. If all cuts approach an endpoint, even the singleton signal can vanish. With eight inputs the all-order screen searches 162 candidates versus 70 at order four alone. Sampling noise can produce false seeds and spurious improvements after reaching the true support. This proof assumes the pure conditional mean given **all** inputs, independent coordinates, constant curvature, exact maximization and a common ridge. It gives no finite-sample stopping guarantee and does not cover changing boosting residuals, interactions with other signals, learned bins, order penalties, short lists or final split selection.
