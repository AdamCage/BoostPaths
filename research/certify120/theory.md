# Can a joint search select the correct table when every individual gate is uninformative?

[Experiment 115](../115.md) · [Plan for 120](plan.md) · [Dictionary correction](amendment.md) · [Computation](run.py) · [Independent checks](../../tests/test_certify120.py)

## Scope

Consider the first screen of one family of two-test classifiers, conditional on all training inputs, all row draws and a dictionary generated independently of the training responses. Assume independent Bernoulli responses with
$p_i=1/2+v s_i$, $s_i\in\{-1,1\}$, $0<v<1/2$. Suppose at least one eligible partition into four cells is constant in $s$ within each cell. Call a specified collection of such partitions correct and all remaining candidates rivals. Eligibility is determined by the design alone. The goal is to nominate **some** correct partition. This statement concerns the unrounded mathematical score. It does not involve the subsequent validation contest, leaf refit or later boosting rounds.

The application uses a known simulated law. The quantities below depend on the unknown label distribution in general. The bound is a way to study when a synthetic experiment can resolve the interaction. It is not a confidence score computable on an unlabeled real task.

## Score and deterministic margins

Write $n$ for the training size and $m$ for the number of ordered screening rows. The intercept probability is $b=(\sum_{i=1}^n Y_i+1/2)/(n+1)$, with curvature $h=\max(10^{-6},b(1-b))$. Let $\lambda>0$ denote the **screen-scaled** ridge. For each candidate table $C$ with binary membership matrix $Z_C$ on the $m$ rows and cell sizes $n_j$, the square root of the ranking score, scaled by the common factor $\sqrt h$, is

$$
S_C=\left(\sum_{j=1}^4\frac{\left[\sum_{i\in C_j}(Y_i-b)\right]^2}{n_j+\lambda/h}\right)^{1/2}.
$$

The same $b$ is used by every candidate, and it depends on all responses. We handle its randomness explicitly. For a chosen $\alpha_b$ let

$$
d=v|\bar s_{\rm train}|+\sqrt{\log(2/\alpha_b)/(2n)},\qquad h_0=\max(10^{-6},1/4-d^2).
$$

Hoeffding's inequality gives $|b-1/2|\le d$ and hence $h\ge h_0$ except on an event of probability at most $\alpha_b$. The half-count smoothing moves the empirical mean toward $1/2$.

Let $K$ count the screening labels matching the favored class on their respective rows. Conditional on the design, $K\sim\mathrm{Binomial}(m,1/2+v)$. For an integer $k$ put $\alpha_s=\Pr(K<k)$. On $K\ge k$ and the intercept event, Cauchy–Schwarz applied to the vector of the four true cell signs yields, for a correct partition,

$$
S_C\ \ge\ L=\frac{[k-m/2-d\,|\sum_{\rm screen}s_i|]_+}{\sqrt{m+4\lambda/h_0}} .
$$

Indeed the signed sum of the four residual totals equals $K-m/2+(1/2-b)\sum s_i$. This step uses the full interaction even when each one-dimensional split has zero population signal.

Let $P_D$ be orthogonal projection onto the columns of $Z_D$ for a rival $D$. Removing ridge from the denominators and applying the triangle inequality gives

$$
S_D\le\|P_D(Y-\tfrac12\mathbf 1)\|_2+d\sqrt m .
$$

Define $a=L-d\sqrt m$, $r=4$ and $Q=\max_D v^2\|P_Ds\|_2^2$. The computation obtains $Q$ by maximizing $v^2\sum_{j=1}^4(\sum_{i\in D_j}s_i)^2/n_j$ over eligible rivals. This measures finite-design alignment with an incorrect table.

## Theorem

Let $M$ be the number of eligible rivals. For $a>0$, set $\sigma^2=1/4$ and

$$
B(a,Q)=\min\left(1,\inf_{0<t<1/(2\sigma^2)}
\exp\left[-ta^2-\frac r2\log(1-2\sigma^2t)+
\frac{tQ}{1-2\sigma^2t}\right]\right).
$$

Use $B=1$ for $a\le0$. Conditional on the fixed design and dictionary, the probability of a correct joint nomination is at least

$$
\left[1-\alpha_b-\alpha_s-\min(1,M B(a,Q))\right]_+ .
$$

If no correct candidate is eligible, report zero. Ties with a rival count against the guarantee.

**Proof.** Write $P_D=UU^\top$ with four orthonormal columns and let $\xi=Y-p$ on the screening rows. Conditional independence and the unit range of each Bernoulli variable imply $\mathbb E\exp(w^\top\xi)\le\exp(\|w\|^2/8)$ for every fixed $w$. For $G$ a standard four-dimensional Gaussian independent of the labels, the identity $\mathbb E_G\exp(\sqrt{2t}\,G^\top z)=\exp(t\|z\|^2)$ gives

$$
\begin{aligned}
\mathbb E\exp(t\|U^\top(\xi+vs)\|^2)
&\le \mathbb E_G\exp(t\sigma^2\|G\|^2+\sqrt{2t}\,G^\top U^\top vs)\\
&=(1-2t\sigma^2)^{-r/2}
\exp\!\left(\frac{t v^2\|P_Ds\|^2}{1-2t\sigma^2}\right).
\end{aligned}
$$

The last line follows by completing the square in the Gaussian integral. Exponential Markov bounds and a union over all rivals give the stated term. On the simultaneous good event the correct score is at least $L$ and every rival score is smaller. No independence between tables, the intercept event or the binomial event is needed. $\square$

The Gaussian auxiliary-variable argument is a standard device for quadratic forms of sub-Gaussian vectors, as in [Hsu, Kakade and Zhang (2012)](https://arxiv.org/abs/1110.2842). The specialization here is the comparison to a correct cell-sign witness, the random intercept and the finite dictionary of one round. The optimized expression uses $w=1-2\sigma^2t$. If $a^2\le r\sigma^2+Q$ the bound is one. Otherwise $a^2w^2-r\sigma^2w-Q=0$ has the required positive root in $(0,1)$.

## Numerical interpretation

For each of 16 fixed designs from 115 we use $n=4096$, $v=0.4$, $\alpha_b=0.01$ and the lower 1% binomial quantile. The screen ridge equals $3m/\lfloor0.7n\rfloor$. With 12 eligible signs all quadruples are in the initial family and guidance is disabled. A correct pair consists of two complementary four-sign predicates on the eight relevant columns, with any of 35 partitions accepted. We limit the probability statement to nominations within the family containing two multivariate tests. It does not apply to a label-selected dictionary without an additional argument.

At $m=384$ each design separately has a lower bound above 0.98307. The minimum over individual bounds is not the probability of simultaneous recovery on all 16 designs. At $m=64,128$ every bound is zero despite successful observed nominations. The bound need not increase monotonically due to the discrete binomial quantile and fixed failure allocations. Integer cross-counts are computed in a range exactly representable in single precision. The last arithmetic operations and the underlying classifier use finite precision. The theorem concerns the real-valued criterion and does not provide an interval-arithmetic certificate for a particular CPU kernel.
