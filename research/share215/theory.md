# 215. When sharing a branch effect changes the decision to split

A single inclusion decision for a level can either pool the effect of a branch label across parents or estimate one effect per parent. The two choices have different evidence penalties even when their inclusion probabilities and candidate maps agree. Theorem 1 gives the large-parent limit. Theorem 2 gives a finite-sample separation for the complete fixed table in the **shared** experiment. Proposition 3 shows why this need not extend to parents with opposite effects.

## Balanced level and quadratic evidence

Fix the routing map before drawing labels. There are $J$ parents, $r\ge2$ branch labels with the same meaning at each parent, and $m\ge1$ independent observations in every parent-branch cell. All labels are mutually independent. Write

$$
P=I_r-\mathbf1\mathbf1^\top/r,\qquad d=r-1,\qquad h=m/4.
$$

Under the shared law, the positive counts satisfy $Y_{ji}\sim\operatorname{Binomial}(m,p_i)$ with $p_i=1/2+\theta_i/4$, $\mathbf1^\top\theta=0$ and $|\theta_i|<2$. The population Newton step from zero is $\theta_i$. The population optimal logit is $\log(p_i/(1-p_i))$, generally different from this one-step target. Define

$$
b_j=P(Y_j-m\mathbf1/2),\qquad B=\sum_{j=1}^J b_j,\qquad
X=\|\theta\|^2,\qquad V=h\left(d-\frac{dX}{4r}\right).
$$

For a centered effect $v$, the powered quadratic log-likelihood increment at parent $j$ is
$a(b_j^\top v-h\|v\|^2/2)$, where $0<a\le1$. Use an isotropic normal prior of precision $\lambda>0$ on the $d$-dimensional centered subspace. All parameters except $J$ are fixed unless stated otherwise. A single gate with prior probability $0<\pi<1$ compares the entire level with zero effect. When on, the **common** model uses one $v$ and the **separate** model uses $J$ independent prior draws $v_j$. These Bayes factors are for the powered quadratic approximation. The data-generating law and the reported log loss are Bernoulli.

Let $Z_C,Z_I$ be log Bayes factors of the two models against the same zero effect. Define $\sigma(x)=(1+e^{-x})^{-1}$ and $q_M=\sigma(\log(\pi/(1-\pi))+Z_M)$. Completing the square in any orthonormal basis of the centered subspace gives

$$
\begin{aligned}
Z_C &= -\frac d2\log(1+aJh/\lambda)
        +\frac{a^2\|B\|^2}{2(\lambda+aJh)},\\
Z_I &= -\frac{Jd}{2}\log(1+ah/\lambda)
        +\frac{a^2\sum_j\|b_j\|^2}{2(\lambda+ah)},\\
\widehat v_C &= q_C\frac{aB}{\lambda+aJh},\qquad
\widehat v_{Ij}=q_I\frac{ab_j}{\lambda+ah}.
\end{aligned}
$$

Indeed the posterior precisions on the active subspaces are $\lambda+aJh$ and $\lambda+ah$, respectively. The prior normalization divided by the completed-square normalization contributes one determinant in the first case and $J$ in the second. An unconstrained isotropic prior followed by projection gives the same integral since the constant direction integrates to one. In particular $Z_C-Z_I$ compares the two active models directly. The separate model still has **one** gate shared by all parents.

## Theorem 1. Separation for weak shared signals

Almost surely as $J\to\infty$,

$$
\frac{Z_C}{J}\longrightarrow \frac{ahX}{2},\qquad
\frac{Z_I}{J}\longrightarrow
\gamma(X)=-\frac d2\log(1+ah/\lambda)
+\frac{a^2}{2(\lambda+ah)}(h^2X+V).
$$

The second limit is negative throughout $0\le X<X_*$, where

$$
X_*=\frac{d(\lambda+ah)\log(1+ah/\lambda)/a^2-hd}
              {h^2-hd/(4r)}>0.
$$

For $0<X<X_*$ the common gate tends to one and the separate gate tends to zero. On a fresh observation with a uniform parent and branch, the mean squared errors relative to the population Newton step converge to $0$ and $X/r$, respectively. The common step has strictly smaller limiting Bernoulli log loss. The claims hold both for conditional risks given the training sample, almost surely, and for their expectations.

**Proof.** The count variances are $h(1-\theta_i^2/4)$. Idempotence of $P$ and its diagonal entries $d/r$ give
$E b_j=h\theta$ and $E\|b_j-h\theta\|^2=V$. Thus $E\|b_j\|^2=h^2X+V$. Apply the strong law to $B/J$ and to the mean squared score. The single determinant costs $O(\log J)$ while the separate determinants cost $O(J)$.

Put $t=ah/\lambda$. At zero signal $2\gamma(0)/d=-\log(1+t)+at/(1+t)<0$, since $\log(1+t)>t/(1+t)$ for $t>0$. The slope of $\gamma$ is positive since $h-d/(4r)>0$. Solving for its zero gives $X_*$. With opposite nonzero evidence rates the limits of the gates follow. The common active mean converges to $\theta$ and the separate active means are uniformly bounded, so the latter disappear uniformly after gating.

For any cell with target $\theta_i$ the conditional log loss at logit $z$ is
$\ell_i(z)=\log(1+e^z)-p_i z$. Its second derivative is at most $1/4$. Consequently

$$
\ell_i(z)\le\log 2+\frac{(z-\theta_i)^2-\theta_i^2}{8}.
\tag{1}
$$

At the common limit the average loss is at most $\log 2-X/(8r)$, strictly below the separate limit $\log 2$. All step coordinates are uniformly bounded for fixed $m,r,a,\lambda$, so bounded convergence also gives the claims in expectation. $\square$

The exact finite expectations are $E Z_I=J\gamma(X)$ and
$E Z_C=-d\log(1+aJh/\lambda)/2+a^2(JV+J^2h^2X)/(2(\lambda+aJh))$. They do not determine the expected gates through a substitution of the means into $\sigma$.

### Check at the final level of study 215

Here $J=64$, $r=4$, $\theta=(-0.4,-0.4,0.4,0.4)$, $\lambda=4$, $a=\pi=1/2$. The following values come from the formulas above, with log evidence in nats.

| $m$ | $E\|b_j\|^2$ | $ahX/2$ | $\gamma(X)$ | $E Z_C$ | $E Z_I$ |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.60 | 0.08 | −0.043878 | 2.25784 | −2.80820 |
| 8 | 8.32 | 0.32 | −0.126715 | 15.70312 | −8.10978 |
| 32 | 64.00 | 1.28 | −0.039721 | 75.10703 | −2.54213 |

For $m=32$ the threshold amplitude $\sqrt{X_*/4}$ is about $0.41251$. The chosen amplitude $0.4$ is close enough that a negative asymptotic rate alone gives little information about the separate gate at 64 parents.

## Theorem 2. A finite separation on the full fixed table

Take the balanced depth-four, four-branch table of the [study plan](plan.md), with independent observations at each of its 256 addresses. Use the **shared** law $\theta_i=s\varepsilon_i$ on the last branch, $s=0.4$, $\varepsilon=(-1,-1,1,1)$. Use the parameters above on every level, with an ungated intercept of Gaussian precision $\lambda$. Compare the fully common prefix with the separate model in [the simulation](run.py). Each uses one inclusion decision per level. There is no local suffix, learning-rate multiplier, clipping or additional field correction.

Let $R_M$ denote expected squared error of the complete step relative to $s\varepsilon_i$, and $L_M$ its expected Bernoulli log loss. Both expectations include the training counts and a fresh uniform address. At each of the three cell sizes the common model has strictly smaller risk by both measures. The entries below are **bounds rounded outwards**, independent of the simulation repetitions.

| $m$ | $R_C$ upper | $R_I$ lower | $L_C$ upper | $L_I$ lower |
|---:|---:|---:|---:|---:|
| 2 | 0.11919 | 0.14131 | 0.68805 | 0.69081 |
| 8 | 0.02258 | 0.10210 | 0.67597 | 0.68590 |
| 32 | 0.00596 | 0.03988 | 0.67390 | 0.67812 |

**Proof.** Write $H=Jh$, $\nu=1-s^2/4$, $k(u)=au/(\lambda+au)$,
$D=(d/2)\log(1+aH/\lambda)$ and $c=a^2/[2(\lambda+aH)]$.

**Common gate at the last level.** Project the pooled score onto the unit vector $\theta/\sqrt X$. The result $S$ has mean $\mu=H\sqrt X$ and
$E\exp(t(S-\mu))\le\exp(Ht^2/2)$ for every real $t$. To see this, the second derivative of the centered log moment generating function of one weighted Bernoulli variable is its variance under exponential tilting, at most one quarter of the squared weight. The sum of squared weights is $Jm$.

Since $\pi=1/2$ and $\|B\|^2\ge S^2$,

$$
1-q_C\le\frac12\exp(-Z_C/2)
          \le\frac12\exp(D/2-cS^2/2).
$$

Apply $S^2\ge 2uS-u^2$ with $u=\mu/(1+cH)$ and the preceding moment bound. This gives

$$
E(1-q_C)\le G=\frac12\exp\left(\frac D2-\frac{c\mu^2}{2(1+cH)}\right).
\tag{2}
$$

For the common active mean $v=k(H)B/H$, convexity gives
$\|q_Cv-\theta\|^2\le q_C\|v-\theta\|^2+(1-q_C)X$. The active mean has squared bias $(1-k(H))^2 X$ and total variance $k(H)^2\nu d/H$. Thus the last-level contribution to $R_C$ is at most
$s^2[(1-k(H))^2+G]+k(H)^2\nu d/(rH)$.

**Earlier levels and intercept.** Under uniform addresses, centered branch functions at different depths are orthogonal for each realized fit. The deeper function averages to zero inside every parent. This argument needs no independence of estimates fitted to the same observations. At each of the first three levels the pooled score has zero mean, since the four last-branch signs cancel. Every pooled label aggregates $Jm$ independent observations with variance $\nu/4$ each, giving centered score covariance $\nu HP$. Its gate lies in $[0,1]$, so each earlier level adds at most $k(H)^2\nu d/(rH)$ to the squared error. The intercept uses all $rJm$ observations and contributes $k(rH)^2\nu/(rH)$. Altogether,

$$
R_C\le U=s^2[(1-k(H))^2+G]
          +\frac{\nu}{rH}\big[4d\,k(H)^2+k(rH)^2\big],
\qquad L_C\le\log 2+(U-s^2)/8.
\tag{3}
$$

The second inequality follows from (1).

**Separate model.** Multiply the total fitted logit by $\varepsilon_i$ and average over uniform addresses. All earlier levels and the intercept cancel exactly. For the last level the resulting scalar is $q_I k(h) W$, where
$W=\varepsilon^\top B/(rH)$, $E W=s$ and $\operatorname{Var}(W)=\nu/(rH)$. Even though $q_I$ depends on $W$, Cauchy–Schwarz yields

$$
E[q_I k(h)W]\le M=k(h)\sqrt{s^2+\nu/(rH)}.
$$

For all three sizes $M<s$. The squared error of the signed logit relative to $s$ equals that of the original logit relative to $s\varepsilon_i$. The conditional log loss is the same function of the signed logit for both signs, namely $\phi(z)=\log(1+e^z)-(1/2+s/4)z$. This convex function is decreasing up to $\log(1.5)>s$. Jensen's inequality over addresses and samples therefore gives

$$
R_I\ge(s-M)^2,\qquad L_I\ge\phi(M).
\tag{4}
$$

Substitution into (2)–(4) yields the table. For example $m=8$ gives $H=128$, $G\approx0.001712$, $U\approx0.0225761$ and $M\approx0.0804674$. $\square$

## Proposition 3. Reversal under alternating signs

Return to one balanced level. Take an even number of parents, half with $\theta$ and half with $-\theta$, for example alternating signs. Then $Z_C/J\to0$, $Z_C=-(d/2)\log J+O_p(1)$ and the common step converges to zero. The separate evidence rate remains $\gamma(X)$. If $\gamma(X)>0$, the separate model has strictly smaller limiting squared error and Bernoulli log loss.

**Proof.** Complementing the labels in the negative parents negates their scores. The transformed scores are independent and identically distributed as in Theorem 1. Thus their squared norms have unchanged law and the original $B$ has zero mean and $E\|B\|^2=JV$. This proves the stochastic bound for $Z_C$. The strong law on pairs gives $B/J\to0$ almost surely. When $\gamma(X)>0$, $q_I\to1$ and the limiting squared error of the separate step is

$$
R_I^\infty=\frac{(1-k)^2 X+k^2 V/h^2}{r},\qquad k=\frac{ah}{\lambda+ah}.
$$

Put $T=X+V/h^2$. Positivity of $\gamma(X)$ implies

$$
T>\frac{d[-\log(1-k)]}{ahk}>\frac{2d}{h(2-k)}
   \ge\frac{2V}{h^2(2-k)}.
$$

Here $a\le1$ and $-\log(1-k)>2k/(2-k)$ for $0<k<1$, as follows by differentiating the difference. Consequently $rR_I^\infty-X=k[2V/h^2-(2-k)T]<0$. Applying (1) to the signed targets proves strict improvement over the common limit $\log 2$. Boundedness permits passage to expectations. $\square$

The **flipped** law in 215 uses amplitude $0.4$, so $\gamma(X)<0$ at the tested sizes. In the one-level limit **both** steps then vanish. The finite-table comparison can still differ. A strict asymptotic counterexample is obtained by increasing the amplitude to $0.8$ while keeping the balanced sign reversal. For $m=8$ and $32$, the separate rates are about $0.047285$ and $1.835279$. Its limiting squared errors are $0.4222$ and $0.1796875$, both below the common limit $0.64$. This larger-amplitude example is a theoretical construction.

## Corollary. A shrinking shared signal

On one level suppose $X_J=\|\theta_J\|^2$ satisfies $JX_J/\log J\to\tau\in(0,\infty)$. Then

$$
\frac{Z_C}{\log J}\xrightarrow{p}\frac{ah\tau-d}{2},
\qquad \frac{Z_I}{J}\xrightarrow{p}\gamma(0)<0.
$$

Indeed $B=Jh\theta_J+O_p(\sqrt J)$ by the variance formula. In the common quadratic term the cross term is $O_p(\sqrt{\log J})$ and the noise square is $O_p(1)$. The separate limit follows by boundedness and independence within each row of this sequence of experiments. For $\tau>d/(ah)$ the common expected squared error divided by $X_J/r$ tends to zero. For $\tau<d/(ah)$ this ratio tends to one. To verify both statements, the active common mean has relative mean squared error $O(1/\log J)$. Multiplication by $q_C\in[0,1]$ cannot increase its distance from $q_C\theta_J$ relative to that bound. The remaining relative norm is $1-q_C$, which converges in mean square to zero or one, respectively. The boundary case is left open by this rate calculation.

## Scope

The [common integration code](../../src/boostpaths/prefix_paths/kernel.py) at maximum prefix length and the [separate control](run.py) agree with these formulas on the balanced fixed table. The finite statement concerns expected risk over new training counts. The [archived averages](../../results/215/means.csv) use 128 draws. No result here covers selection of a map using the same labels, unequal cell masses, a random switch to local pruning, or subsequent boosting rounds. In particular these results supply no ordering of fitted ensembles on real tasks.
