# One sweep for a shifted parity on a known support

Supplement to the [research draft](../../output/pdf/AlignedRouteBoost.pdf). Derived after study 203. [Prior work](related.md) · [Exact arithmetic checks](../../tests/test_gain201.py) · [Search implementation](../../src/boostpaths/route_alignment.py).

## 1. Binary score and error gap

Let $Z$ be the inputs available to a split, $g$ an integrable negative loss gradient, $h\ge0$ its curvature weight, $0<H=E h<\infty$ and $\lambda>0$. All signs are measurable functions of $Z$ taking values in $\{-1,+1\}$. Define $dQ=h\,dP/H$ and

$$
D(s)=\frac{(E[gs]-E[g]E[hs]/H)^2}{H-(E[hs])^2/H+\lambda}.
$$

Eliminate $a$ from $\max_{a,c} E[g(a+cs)-h(a+cs)^2/2]-\lambda c^2/2$. Relative to the intercept-only optimum, twice the increase is $D(s)$. The code uses sums, which scale the normalized gain by sample size and the normalized ridge by its reciprocal for a fixed sum-scale penalty.

**Lemma 1.** Suppose $E[g\mid Z]=E[h\mid Z]\,(a+b t)$ for constants $a,b$ with $b\ne0$, where $t$ is a sign with $V=\operatorname{Var}_Q(t)>0$. For any sign $s$, let

$$
e(s)=\min_{\sigma\in\{-1,+1\}} \{Q(\sigma s=-1\mid t=1)+Q(\sigma s=1\mid t=-1)\}.
$$

Then $D(s)/D(t)\le 1-e(s)$. In particular, attaining the optimum requires $s=t$ or $s=-t$ almost surely under $Q$.

*Proof.* Write $W=\operatorname{Var}_Q(s)$, $C=|\operatorname{Cov}_Q(t,s)|$ and $\rho=\lambda/H$. Substitution gives

$$
D(s)/D(t)=(C/V)^2 (V+\rho)/(W+\rho).
$$

Since $E_Q|t-E_Qt|=V$ for a binary sign, $C\le V$. Symmetry gives $C\le W$. Hence $C(V+\rho)\le V(W+\rho)$ and the ratio is at most $C/V$. Conditioning on the two classes gives $C/V=|E_Q[s\mid t=1]-E_Q[s\mid t=-1]|/2=1-e(s)$. Both classes have positive mass. This proves the claim. The statement concerns the gain of one sign, before the table can remap patterns.

## 2. A single sweep starting from medians

**Theorem 2.** Let $U_1,\ldots,U_d$ be independent uniforms on $(0,1)$, for example the probability integral transforms of independent continuous inputs. Let $t_j=2\mathbf1\{U_j\ge q_j\}-1$, $0<q_j<1$, and $t=\prod_jt_j$. Suppose $h=H>0$ is constant and $E[g\mid U]=a+b t$ with $b\ne0$. Given the correct support, start each cut at $1/2$. Visit each coordinate once, in any fixed order. At each visit maximize $D$ over that cut while holding all the others fixed. Every visit recovers its true cut uniquely, including if equality with the old score keeps the current cut. A restricted grid also works when it includes all corresponding true cuts and medians.

*Proof.* Denote the current signs by $s_j$. Until the final visit there is at least one other untouched median cut. Consequently $E[s]=0$ for every trial cut $u$ on the current coordinate $j$. Independence yields

$$
D(s)=\frac{b^2}{H+\lambda}
  \left(\prod_{k\ne j} E[t_k s_k]\right)^2(1-2|u-q_j|)^2.
$$

A corrected coordinate contributes 1 to the product. An untouched coordinate contributes $2\min(q_k,1-q_k)>0$. The squared last factor is uniquely maximized at $u=q_j$ on $[0,1]$ since $q_j$ is interior. By induction only the last coordinate remains. There the true sign is attainable. Lemma 1 applies with coefficients divided by $H$. A different last threshold disagrees on a region of mass strictly between 0 and 1, so it achieves neither orientation of $t$. The same last-coordinate argument covers $d=1$.

At the first logistic step a constant initial logit makes $h$ constant. In [199](../199.md), conditioning on the four sign coordinates and integrating over the independent fifth coordinate gives two distinct probabilities, because $1.5+1.25s_5>0$. This explains a possible benefit of refinement *conditional on* correct screening. With all initial cuts at their medians the initial squared signal contains $\prod_j[2\min(q_j,1-q_j)]^2$. A guarantee on the winning support would require controlling this attenuation and the many competing noise scores.

## 3. Finite, deterministic grid

**Corollary 3.** Assume independent identically distributed rows, $Y\in[0,1]$, $g=Y-p$ with constant $p$, constant $H>0$, a deterministic ridge $\lambda>0$ in mean units, a fixed visit order and fixed finite grids containing the medians and true cuts. Apply Theorem 2. On the population sweep let $M$ count the signs evaluated, including all alternatives, and let $\gamma$ be the smallest gap between the optimum and the best other cut in $\sqrt D$ over visits with more than one choice. For $0<\delta<1$ put

$$
u=\sqrt{\log(2(2M+1)/\delta)/(2n)}, \qquad
B=5u/\sqrt\lambda + H u/\lambda^{3/2}.
$$

If $\gamma>2B$, the empirical sweep on the same support recovers every cut with probability at least $1-\delta$.

*Proof.* The signs along the population sweep and all their alternatives are deterministic. By Hoeffding's inequality and a union bound, errors of the averages of $Y,s,Ys$ are simultaneously at most $u,2u,2u$ respectively for that entire list. Constant $p$ cancels. The error in the centered numerator before squaring is at most $5u$. The denominator $H(1-(Es)^2)+\lambda$ changes by at most $4Hu$ and both values are at least $\lambda$. The population covariance has absolute value at most $1/2$ by Cauchy-Schwarz. The derivative of $x^{-1/2}$ thus bounds the remaining error in $\sqrt D$ by $H u/\lambda^{3/2}$. The strict gap preserves the first maximizer. Inductively the empirical search always reaches the next population list of alternatives, even when reusing the sample.

The bound can be vacuous, particularly for a fixed sum-scale ridge divided by $n$. It does not cover learned quantile grids, support selection on these rows, coarse anchors other than medians, quantized ranking, dependence, changing logits or the final choice of split. Different real-valued thresholds in a gap of a distribution can represent identical signs. Uniqueness is stated in probability coordinates.

**Support selection in a pure model.** If the two-level conditional mean holds given *all* $p$ independent coordinates with an unknown support of known size $d$, every wrong size-$d$ product of median signs includes an independent centered nuisance sign. Both $E[s]$ and $E[gs]$ vanish for it. The correct product has $\sqrt D=|b|\prod_{j=1}^d[2\min(q_j,1-q_j)]/\sqrt{H+\lambda}>0$. Thus exhaustive population screening of that order followed by one sweep recovers support and cuts. For $p>d$, increasing $M$ by $\binom pd$ and including the displayed screening gap in the minimum defining $\gamma$ extends Corollary 3 to the exhaustive fixed-grid procedure. The extra fifth signal in 199 prevents invoking this stronger model there.

## 4. General piecewise structure and a counterexample

Fix all other factors $R$ and write $s=R(2\mathbf1\{X\ge x\}-1)$ for continuous $X$. If $E[gR\mid X]$ and $E[hR\mid X]$ are piecewise constant on a common finite partition, there is a population maximizer at a partition boundary or an endpoint of the allowed range. Indeed $A=E[gs]-E[g]E[hs]/H$ and $T=E[hs]$ are affine in $F_X(x)$ within each piece. Then

$$
D=\sup_c \{2cA-c^2(H+\lambda)+c^2 T^2/H\}
$$

is convex there as a supremum of convex functions. Intervals without breakpoints therefore admit an endpoint maximizer. Related boundary principles for ordinary cuts appear in [Elomaa and Rousu (2000)](https://www.cs.helsinki.fi/TR/C-2000/1/).

A single breakpoint alone is insufficient. Let $X$ be uniform on $[0,1]$, $R$ an independent fair sign, and $P(Y=1\mid X,R)=1/2+R(0.2+0.1\,\mathrm{sign}(X-1/2))$. At a zero starting logit the gain at an endpoint is **four times** the gain at the interior breakpoint. A component depending on $R$ alone violates the two-level response assumption. The proof offers no reason to force every candidate through a multivariate split.

The exact-arithmetic tests exercise 576 joint cell tables at each of three ridge values, piecewise convexity, endpoint preference in the counterexample and single-sweep recovery on unequal rational thresholds. These checks complement the proofs.
