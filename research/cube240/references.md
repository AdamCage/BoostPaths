# How many reference rows does an exact Shapley explanation need?

*A technical note accompanying Study 240. The results below were derived after the model comparison was specified. They do not change its hypotheses or metrics.*

## Abstract

Computing a Shapley value exactly for a given reference leaves a separate question open. How much does that value vary with the reference? For a fixed square-integrable prediction function under a product distribution, we obtain the integrated squared error of a finite average of reference-based explanations. It is a weighted sum of functional ANOVA variances. With $q$ independent references the sharp upper bound is $3\operatorname{Var}(f)/(2q)$. Pure two-factor interactions attain it. For binary players with a complement-symmetric background we reduce the error pointwise by pairing each sampled reference with its complement. Under independent fair bits the sharp constant falls from $3/2$ to $1$. We also give a four-bit example in which smoothing on a decision table reduces edge energy while increasing the expected squared norm of the explanation for every reference sample size. Neither quantity measures human understanding.

## 1. Estimand

Let $X,Z^1,\dots,Z^q$ be independent copies of a random vector with law $\mu=\prod_{i=1}^p\mu_i$. Player $i$ may itself be a block of variables. Fix a real function $f\in L^2(\mu)$ independently of the draws. In a logit model use the score before the sigmoid. For a subset $T$ of the players the coalition value is $f(x_T,z_{-T})$. Let $\phi(x,z)$ be the vector of its exact Shapley values. Define

$$
\phi_q(X)=q^{-1}\sum_{a=1}^q \phi(X,Z^a),
\qquad \phi_\infty(X)=\mathbb E[\phi(X,Z)\mid X].
$$

We use the same $X$ for all $q$ references. Each game is evaluated exactly over permutations. The reference randomness remains even if coalition enumeration is exact.

Use the orthogonal functional ANOVA decomposition $f=\sum_{S\subseteq[p]}f_S$ with $f_\varnothing=\mathbb E f$ and zero integral in each active coordinate of every nonconstant component, for almost every choice of its other coordinates. It follows recursively from $f_S=\mathbb E[f\mid X_S]-\sum_{T\subsetneq S}f_T$ under the product law. Write $V_S=\mathbb E[f_S^2]$ for $S\ne\varnothing$. Their sum is $\operatorname{Var}(f)$.

## 2. A finite-reference identity

For interaction order $m\ge1$ put

$$
a_m=\frac{2}{m}\sum_{k=0}^{m-1}\binom{m-1}{k}^{-1},
\qquad b_m=a_m-\frac1m.
$$

**Proposition 1.** With $m=|S|$ inside each sum,

$$
\mathbb E\|\phi_q(X)\|_2^2
=\sum_{S\ne\varnothing}\left(\frac1m+\frac{b_m}{q}\right)V_S,
\qquad
\mathbb E\|\phi_q(X)-\phi_\infty(X)\|_2^2
=\frac1q\sum_{S\ne\varnothing} b_m V_S.
\tag{1}
$$

For a single player $i$, retain only terms with $i\in S$ and divide each by $m$. In particular the coefficients depend on interaction order within the component, regardless of how many other players are present.

**Proof.** Use one reference $Z$. For $\varnothing\ne S$ and $U\subseteq S$, let $Y_{S,U}=f_S(X_U,Z_{S\setminus U})$. Each has second moment $V_S$. All distinct pairs $(S,U)$ give orthogonal functions. Indeed some coordinate from one of the two independent copies is present in just one member of the pair. Integrating out that coordinate kills the product by the zero-integral property. This argument also covers overlapping sets of players.

For $i\in S$, the restriction of a uniform permutation to $S$ remains uniform. The set $T\subseteq S\setminus\{i\}$ preceding $i$ has probability $1/[m\binom{m-1}{|T|}]$. The contribution of $f_S$ to player $i$ therefore equals

$$
\sum_{T\subseteq S\setminus\{i\}}
\frac{Y_{S,T\cup\{i\}}-Y_{S,T}}{m\binom{m-1}{|T|}}.
$$

Each hybrid occurs once. Orthogonality gives a second moment of $a_m V_S/m$. Taking the conditional expectation given $X$ leaves only the all-target term $f_S(X_S)/m$. Its second moment is $V_S/m^2$. Distinct components remain orthogonal after this conditioning. Summing over players gives coefficients $a_m$ and $1/m$ respectively. Given $X$, the $q$ independent games have the same mean. Their average divides each conditional variance by $q$. Integrating and using the orthogonality of the conditional mean and its residual gives (1). $\square$

## 3. Sharp integrated error

**Corollary 1.** For every positive integer $q$,

$$
\mathbb E\|\phi_q(X)-\phi_\infty(X)\|_2^2
\le \frac{3}{2q}\operatorname{Var}(f).
\tag{2}
$$

For a nonconstant function equality holds precisely when all nonzero variance components have order two. A sum of pure pair interactions can attain the bound even if several pairs share a player.

**Proof.** The first three $b_m$ are $1,3/2,4/3$. For $m\ge4$, all $m-2$ interior binomial coefficients in row $m-1$ are at least $m-1$. Thus $b_m\le(5-2/(m-1))/m<3/2$. Apply (1). For independent fair signs $X_1,X_2$, the product $X_1X_2$ supplies a unit-variance equality case. $\square$

For example $q=150$ suffices for root mean squared Euclidean error at most $0.1$ times the standard deviation of the score under these assumptions. This is a population average. It gives no pointwise or high-probability guarantee. The target is the vector of contributions, without the baseline value.

## 4. A counterexample on a decision table

With four independent fair bits the ANOVA variances are the squared Walsh coefficients. Study 240 applies [one projected smoothing step](theory.md) to a vector $r$ of already accepted corrections. Set all curvature masses and the neighbor coefficient equal to four. Let $r(0000)=0$ and let $r$ equal one on all other addresses. The result $v$ remains zero at the origin, equals $4/5$ on the four unit vectors and equals one elsewhere. Any common positive scaling gives the same statements with quadratic quantities multiplied by its square. This example concerns a specified correction vector and makes no claim that a particular training procedure produced it.

The sum of squared differences along the edges falls from $4$ to $4(4/5)^2+12(1/5)^2=76/25$. For a nonempty frequency set $S$ of size $m$ the old Walsh coefficient is $-1/16$. The change equals $-(4-2m)/80$ by summing the sign on the four unit vectors, so the new coefficient is $-(9-2m)/80$. Substituting these into (1) with multiplicities $\binom4m$ gives the following expectations of the squared vector norm.

| References | Before | After | Change |
|---|---:|---:|---:|
| One | $7/64$ | $113/960$ | $1/120$ |
| Four | $215/4096$ | $19237/307200$ | $389/38400$ |
| Population | $103/3072$ | $1133/25600$ | $103/9600$ |

In particular the change for finite $q$ is $(103q-23)/(9600q)>0$. Decreasing graph energy is compatible with increasing mean squared attribution. This example distinguishes the two operations in (1). The **error relative to the population explanation** actually decreases by $23/(9600q)$ here. The population explanation itself grows in squared norm.

## 5. Where the product assumption matters

Take a fair bit $B$ and two identical fields $X=(B,B)$. Let $f(x)=x_1-x_2$. The prediction has zero variance on these data. With one independent copy $Z=(C,C)$ the two attributions are $B-C$ and $C-B$. With $q$ independent references the integrated squared error is $1/(2q)>0$. A formula using only the on-support variance cannot bound the reference error in this setting. Grouping the identical fields into one player yields zero contributions.

Repeated thresholds of a single column produce dependent bits. Real fields can be dependent as well. In Studies 238 to 240 the model is trained on the same pool from which four distinct reference rows are drawn. A fixed fitted model with independent fresh reference rows is a different sampling design. The empirical audits check logit reconstruction for specific references. They also compare splits of a permutation sample. Neither procedure tests (2).

## 6. A pointwise improvement for binary players

Take a fixed binary target $x$. Suppose the law of $Z$ is invariant under **simultaneously** flipping all bits, so $Z$ and $\bar Z=\mathbf 1-Z$ have the same distribution. Independence between fields is unnecessary for this result. Let $q=2k$ and average $k$ independent pairs $(Z^a,\bar Z^a)$, each contributing two exact games. Denote the result by $\psi_q(x)$ and the mean of one game by $u(x)=\mathbb E_Z\phi(x,Z)$.

**Proposition 2.** Both $\psi_q$ and the ordinary independent-reference average $\phi_q$ have expectation $u(x)$. For every binary target,

$
\mathbb E\|\phi_q(x)-u(x)\|_2^2-
\mathbb E\|\psi_q(x)-u(x)\|_2^2=\frac{\|u(x)\|_2^2}{q}.
\tag{3}
$

The same formula holds separately for each coordinate with its squared mean in the numerator.

**Proof.** Each reference in the pair has the correct marginal distribution. For each player $i$, exactly one of $Z_i,\bar Z_i$ equals $x_i$. In that game adding $i$ to a coalition changes no input. Thus $\phi_i(x,Z)\phi_i(x,\bar Z)=0$ identically. The second moment of their average is half the single-reference second moment. Subtract the squared mean, then divide the variance by $k$. The independent estimator instead divides the single-reference variance by $2k$. Their difference is $u_i(x)^2/(2k)$. Sum over players. $\square$

For independent fair bits and an independent uniform target, substituting (1) gives

$
\mathbb E\|\psi_q(X)-\phi_\infty(X)\|_2^2
=\frac1q\sum_{S\ne\varnothing}\left(a_m-\frac2m\right)V_S
\le\frac{\operatorname{Var}(f)}q.
\tag{4}
$

The first three coefficients are $0,1,1$. For $m\ge4$ the same interior binomial bound as in Corollary 1 gives $(4-2/(m-1))/m<1$. Thus equality holds for sums of pure pair and triple effects plus a constant. For an additive binary score a single complementary pair gives the population feature contributions exactly. The baseline is a separate scalar and (3) does not bound its variance.

[Example implementation](binary.py) targets the independent uniform binary background and uses one field per player. It is an optional post-fit procedure. An empirical sample of binary rows need not have this law. The permutation reversals in the common evaluation protocol vary the order of players, while here both games average all orders and we change the **reference**. No complementary backgrounds were used to score the tabular benchmark.

~~~python
from research.cube240.binary import explain_uniform_binary

baseline, phi = explain_uniform_binary(fitted_binary_model, binary_rows,
                                      pairs=2, random_state=240)
~~~

## 7. Verification and related results

[Exact arithmetic checks](moments.py) enumerate coalitions and pairs of rows on a nonuniform product space with a three-level player. They compute component variances by subset inversion, independently enumerate all four-reference samples on a square and verify both the equality case and the four-bit counterexample. They also check complementary pairs on parity functions through order six and on a correlated complement-symmetric distribution. [Tests on a fitted model](../../tests/test_cube_references240.py) compare the two estimators over every binary target and all pairs of references on a four-bit cube. Run `python -BS research/cube240/moments.py`.

Several known calculations lead to (1). [Owen, Theorem 2](https://arxiv.org/pdf/1205.1774#page=7) gives second moments of hybrid evaluations through variance components. [Lin, Covert and Lee, p. 29](https://arxiv.org/pdf/2306.07462#page=29) compute the diagonal of the Shapley operator times its transpose. On $m$ players the trace of that matrix gives $a_m$. [Merrick and Taly, Proposition 1 and Section 4.3](https://arxiv.org/pdf/1909.08128#page=8) treat averaging single-reference explanations and sampling variability for a fixed target. [Enouen and Liu, equations 54 and 55](https://www.jmlr.org/papers/volume27/26-1976/26-1976.pdf#page=34) describe how the variance of a population attribution depends on ANOVA variances. Antithetic sampling can also target permutation orders, as in [Mitchell et al.](https://www.jmlr.org/papers/volume23/21-0439/21-0439.pdf). We combine these ideas for finite background size, isolate the worst interaction order and apply the result to the proposed update. Priority for the individual coefficients or a complete novelty review is not claimed.
