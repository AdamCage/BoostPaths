# WeaveBoost · shrinking differences between Newton jumps

A shared threshold can serve many open nodes. Its estimated jump can also differ substantially across nodes just because many noisy estimates were made. WeaveBoost separates a common jump from a vector of **contrasts** and applies a noise-scaled threshold to the length of that vector. A second penalty uses the field history. Both penalties can be optimized together from five scalar sums per candidate.

The strongest statistical statement below concerns a **fixed** candidate. Under independent Bernoulli noise with suitable working curvatures, a contrast threshold of at least one noise radius bounds expected fitted contrast energy independently of the number of participating nodes when the population jumps agree. There is a companion bound for nearly equal jumps. These statements have narrower assumptions than the deterministic optimization identities.

## 1. One opportunity to split

Fix a tree's gradients and positive curvatures. For row $j$ the [implementation](../../src/boostpaths/weave_paths/kernel.py) uses the negative derivative and curvature

$$
g_j=y_j-p_j-\gamma(f_j-f_0),\qquad h_j=p_j(1-p_j)+\gamma,\qquad
p_j=\sigma(f_j).
$$

Here $f_j$ is the current logit, $f_0$ the initial logit and $\gamma$ the logit penalty parameter divided by the square root of the training size. Fix a sampled field, one of its encoded columns, and the same threshold test $T_j\in\{0,1\}$ in all open nodes. Consider the $m$ parents passing the child-size and curvature checks for this test. Subscripts $i$ index these parents. With $G_i,H_i$ the parent sums and $G_{iR},H_{iR}$ the right-child sums, set

$$
q_i=H_{iR}/H_i,\quad z_i=G_{iR}-q_iG_i,\quad
v_i=H_iq_i(1-q_i),\quad d_i=v_i+\lambda,\quad u_i=z_i/d_i .
$$

Write $J_i$ for the rows at parent $i$ and use a positive jump ridge $\lambda$. The change before the learning rate is $(T_j-q_i)b_i$ on $J_i$. Its weighted mean is zero, its curvature norm squared is $v_i b_i^2$, and the linear coefficient of $b_i$ is $z_i$. Thus the doubled quadratic improvement with the ridge is $\sum_i(2z_ib_i-d_ib_i^2)$. Distinct open nodes are disjoint. Earlier split columns are constant on the support of a descendant column, giving orthogonality also across generations in the frozen curvature metric. The root constant has the same orthogonality.

The open nodes form a frontier, which can include different depths. With deferral, a parent unable to take the chosen split can remain open at the **same node** if another opportunity remains and it still contains at least twice the minimum child size. An opportunity without a winning cut can also pass nodes forward. Waiting creates no predicate and no increment. At the final opportunity each remaining path terminates. The depth limit therefore bounds the number of actual splits on a path. With positive contrast penalty even a feasible $z_i=0$ must count, since its fitted jump can be nonzero. The zero-penalty control skips exact zero jumps when growing children. This changes neither the current score nor the current increment, though it can change later opportunities.

## 2. Two orthogonal directions and a joint profile

An empty candidate has score zero. For $m\ge1$ put

$$
D=\sum_i d_i,\qquad \mu=\frac{\sum_i z_i}{D},\qquad
Q=\sum_i\frac{z_i^2}{d_i},\qquad B=D\mu^2,\qquad R=Q-B .
$$

Use Euclidean coordinates $a_i=z_i/\sqrt{d_i}$ for the raw estimate and $x_i=\sqrt{d_i}\,b_i$ for the fitted jump. The unit vector $c_i=\sqrt{d_i/D}$ spans equal jumps in original units. Let $P=I-cc^\top$. Then

$$
B=(c^\top a)^2,\quad R=\|Pa\|^2=\sum_i d_i(u_i-\mu)^2,\qquad
\|Px\|^2=\min_\beta\sum_i d_i(b_i-\beta)^2
=\frac{1}{D}\sum_{i<l}d_id_l(b_i-b_l)^2 .
$$

The equality follows by expanding the squares about the weighted mean. Define

$$
\nu_c=\frac{\sum_i v_i}{D},\qquad
\nu=\sum_i\frac{v_i}{d_i}-\nu_c,\qquad \rho=\kappa\sqrt{\nu},\quad \kappa\ge0 .
$$

For $L=\operatorname{diag}(v_i/d_i)$, $\nu=\operatorname{tr}(PLP)$ and $\nu_c=c^\top Lc$. Since $0\preceq L\preceq I$, $0\le\nu\le m-1$ and $0\le\nu_c\le1$. In particular one parent has no contrast penalty.

For the current original field let $E$ be its accumulated squared jump norm including the initial offset, and $\tau\ge0$ its penalty parameter. The criterion for this threshold is

$$
\max_x\ \left\{2a^\top x-\|x\|^2-2\rho\|Px\|
             -2\tau\left(\sqrt{E+\|x\|^2}-\sqrt E\right)\right\}.       \tag{1}
$$

The two penalties act on different quantities. Only unequal jumps pay the first one. All jumps contribute to the second one.

**Proposition 1.** Put

$$
l=(\sqrt R-\rho)_+,\quad V=B+l^2,\quad
\alpha=\frac{l}{\sqrt R}\ \text{if }R>0.
$$

At $R=0$ any $\alpha\in[0,1]$ gives the same answer. The unique optimum and fitted energy are

$$
\widehat b_i=s\{\mu+\alpha(u_i-\mu)\},\qquad
\|\widehat x\|^2=s^2 V,\qquad \|P\widehat x\|^2=s^2 l^2.                \tag{2}
$$

If $V=0$ the fit is zero. Otherwise $s=r/\sqrt V$, where $r$ maximizes over $r\ge0$

$$
2\sqrt V\,r-r^2-2\tau(\sqrt{E+r^2}-\sqrt E).                           \tag{3}
$$

**Proof.** At radius $r$, decompose $x$ into its signed common coordinate and a contrast of length $t$. By Cauchy–Schwarz,

$$
a^\top x-\rho\|Px\|\le |c^\top a|\sqrt{r^2-t^2}+(\sqrt R-\rho)t
                        \le r\sqrt{B+l^2}.
$$

If $l>0$ align the contrast with $Pa$ and assign length $rl/\sqrt V$. Choose the common coordinate with the sign of $c^\top a$ and magnitude $r\sqrt{B/V}$. For $l=0$ a purely common direction attains the upper bound. When $V=0$ a common direction still attains zero and (3) chooses $r=0$. Substitution proves the scalar reduction and (2). The negative squared norm makes (1) strictly concave, ensuring uniqueness. $\square$

For $E>0$ the scalar equation is $r+\tau r/\sqrt{E+r^2}=\sqrt V$, with strictly increasing left side. For $E=0$ the solution is $(\sqrt V-\tau)_+$. In both cases $0\le s\le1$ and $0\le\sqrt V-r\le\tau$. The [field profile](../../src/boostpaths/energy_paths/kernel.py) uses this scalar solve. The [path](../../src/boostpaths/weave_paths/model.py) starts each $E$ at $(2\tau)^2$ and adds $s^2V$ after a win, before multiplying jumps by the learning rate $\eta$. Therefore $s\ge2/3$ for positive $V$, including $s=1$ at $\tau=0$. The score in (3) is at most $V\le Q$ and at least $2V/3$. For the lower bound at positive $\tau$, use $\sqrt{E+r^2}-\sqrt E\le r^2/(2\sqrt E)$ and maximize the resulting quadratic.

Thus the field penalty preserves a fraction of the **already contrast-penalized** score. There is no positive universal fraction of $Q$. For two opposed jumps with $B=0$ and $0<R\le\rho^2$ the score is zero. For a common nonzero estimate $R=0$ and the contrast step preserves all of $Q$. For $R>\rho^2$ it removes exactly $\rho$ from the contrast length before the field penalty.

**Search.** The five sums are $Q,\sum z_i,D,\sum v_i,\sum v_i/d_i$. They accumulate over all feasible parents, including opposite signs. For fixed field history (3) is nondecreasing in $V$, so each encoded column needs only its best $V$ before applying the field profile. The upper bound $Q$ also allows skipping a cut that cannot improve the running value. The search thus needs a constant number of accumulators per cut in addition to the working histogram and queue. Candidate admissibility, field masks and tie order are part of the search. Algebraic identities assume exact arithmetic. The kernel clips tiny negative calculated values of $R$ and $\nu$ to zero and checks the accumulated fitted energy against (2).

## 3. Noise in a preassigned contrast

For this section condition on a design independent of the labels used to estimate jumps, or otherwise assume explicitly that the conditional law below holds. Fix the current logits, root baseline, parents, test, curvatures, ridge and penalty settings. Let the labels be conditionally independent Bernoulli variables with means $\pi_j$ and variances $w_j=\pi_j(1-\pi_j)$. Use $\mathbb E$ for this conditional expectation and put $A=\mathbb E a$.

For a row $j\in J_i$, let $t_j=e_i(T_j-q_i)/\sqrt{d_i}$, with $e_i$ the $i$th unit vector. Take $t_j=0$ for omitted rows. Then

$$
a-A=\sum_j t_j(y_j-\pi_j),\qquad
\sum_j h_j t_jt_j^\top=L,\qquad
K=\operatorname{Cov}(P a)=\sum_j w_j k_jk_j^\top,\quad k_j=P t_j.
$$

The identity with $L$ uses $\sum_{j\in J_i}h_j(T_j-q_i)^2=v_i$. Consequently

$$
\mathbb E R=\|PA\|^2+\operatorname{tr}K.                               \tag{4}
$$

If $w_j=h_j$, the noise term equals $\nu$ exactly. More generally, if $w_j\le h_j$ then $K\preceq PLP$, $\operatorname{tr}K\le\nu$ and the variance in the common direction is at most $\nu_c$. For example, at correctly specified baseline probabilities $p_j=\pi_j$ a nonnegative stabilizer makes the noise trace bound conservative. It may also introduce a nonzero mean through the tether in $g_j$. The condition $PA=0$ says that the **expected ridge-adjusted jumps** $\mathbb E z_i/d_i$ are equal. A common underlying physical effect need not imply this equality when parent information differs.

**Lemma 2.** For $Z=\|P(a-A)\|^2$,

$$
\operatorname{Var} Z
 =2\operatorname{tr}(K^2)+\sum_j w_j(1-6w_j)\|k_j\|^4.                \tag{5}
$$

Under $w_j\le h_j$ this implies $\operatorname{Var} Z\le(2+1/\lambda)\nu$.

**Proof.** Expand the squared norm as a diagonal sum of $\|k_j\|^2(y_j-\pi_j)^2$ and twice a sum over unordered pairs. Distinct pair terms are uncorrelated by independence and centering, as are the diagonal and pair sums. The pair contribution to variance is $4\sum_{j<l} w_j w_l(k_j^\top k_l)^2$. The centered fourth moment of a Bernoulli variable is $w_j(1-3w_j)$, so the diagonal contribution is $\sum_j w_j(1-4w_j)\|k_j\|^4$. Combining yields (5). Now $\|K\|_{\rm op}\le1$, $\operatorname{tr}(K^2)\le\operatorname{tr}K$, and $\|k_j\|^2\le1/d_i\le1/\lambda$. The last sum in (5) is at most $\operatorname{tr}K/\lambda$. $\square$

## 4. A dimension-independent bound and its limit

**Theorem 3.** Under the assumptions of Section 3 with $w_j\le h_j$, let $\kappa\ge1$ and define

$$
M_\kappa=\frac{2+1/\lambda}
 {4\big(\kappa+\sqrt{\kappa^2-1}\big)^2}.
$$

If $PA=0$, then

$$
\mathbb E\|P\widehat x\|^2\le M_\kappa .                              \tag{6}
$$

For arbitrary $A$, the full estimate satisfies

$$
\left(\mathbb E\|\widehat x-A\|^2\right)^{1/2}
 \le \sqrt{(\sqrt{\nu_c}+\tau)^2+M_\kappa}+\|PA\|.                    \tag{7}
$$

These bounds concern the vector **before** the learning rate, in the $d_i$ metric. At equal population jumps and fixed $\lambda,\tau$ neither bound grows with the number of parents. By comparison the raw contrast estimate has mean squared error $\operatorname{tr}K$, which can grow linearly in that number.

**Proof.** When $PA=0$, $R=Z$ and $\mathbb E Z\le\nu$. For $\nu=0$ the noise contrast vanishes. Otherwise, for $t>\kappa$,

$$
\frac{t-\kappa}{t^2-1}
 \le \frac{1}{2(\kappa+\sqrt{\kappa^2-1})}.
$$

Indeed putting $u=\kappa+\sqrt{\kappa^2-1}$ reduces the inequality to $(t-u)^2\ge0$. With $t=\sqrt{Z/\nu}$, this gives

$$
(\sqrt Z-\kappa\sqrt\nu)_+^2
 \le \frac{(Z-\mathbb E Z)^2}{4\nu u^2}.
$$

On the active event $Z>\kappa^2\nu$, use $Z-\mathbb E Z\ge Z-\nu$. Off that event the left side is zero. Apply Lemma 2 and $s\le1$ in (2) to get (6). The common coordinate changes from $c^\top a$ by at most $(1-s)\sqrt V\le\tau$. Its root mean squared error is therefore at most $\sqrt{\nu_c}+\tau$. Orthogonality gives (7) for $PA=0$.

For the general case write $\mathcal T(a)=\widehat x$. By (1) this is the minimizer of $\|x-a\|^2/2$ plus the convex function $\rho\|Px\|+\tau(\sqrt{E+\|x\|^2}-\sqrt E)$. The optimality condition says $a-\mathcal T(a)$ is a subgradient of this function at $\mathcal T(a)$. For two inputs let $d$ be the difference of the fitted vectors and $e$ the difference of the residuals. The two subgradient inequalities give $d^\top e\ge0$, so both $\|d\|$ and $\|e\|$ are bounded by $\|d+e\|$, the input distance.

Apply this residual bound to $a$ and $a'=a-PA$, keeping the geometry and penalties fixed. The second input has the same centered noise and a purely common mean $A'=A-PA$. Since $a-a'=A-A'$, the estimation errors $\mathcal T(a)-A$ and $\mathcal T(a')-A'$ differ in norm by at most $\|PA\|$ pathwise. The common-mean result and the triangle inequality in mean square prove (7). $\square$

**Below one noise radius.** For $0\le\kappa<1$ and $PA=0$, use $s\le1$ to get
$\|P\widehat x\|\le(\sqrt R-\sqrt\nu)_++(1-\kappa)\sqrt\nu$.
The first term has root mean square at most $\sqrt{M_1}$ by (6) with $\kappa=1$ and $\tau=0$. The triangle inequality gives

$$
\left(\mathbb E\|P\widehat x\|^2\right)^{1/2}
 \le (1-\kappa)\sqrt\nu+\sqrt{M_1}.                                  \tag{8}
$$

The leading dependence on $\nu$ cannot generally be dropped. Suppose $PA=0$, $w_j=h_j$, $\nu\to\infty$ and $\lambda$ stays bounded away from zero while $\tau$ stays bounded. By (5), $\mathbb E(\sqrt{R/\nu}-1)^2\le\operatorname{Var}(R)/\nu^2\to0$. Scalar positive-part thresholding is 1-Lipschitz and the subsequent field shrinkage changes the contrast length by at most $\tau$. Hence for any fixed $\kappa\ge0$,

$$
\frac{\mathbb E\|P\widehat x\|^2}{\nu}\longrightarrow(1-\kappa)_+^2.
                                                                         \tag{9}
$$

In particular, $\kappa=0.45$ retains a limiting fraction $0.3025$ in this specific homogeneous noise regime. It has no dimension-independent guarantee from (6). The [fixed-threshold simulation](simulation.md) examines finite examples. A small fitted energy does not imply a small probability that the contrast is nonzero.

## 5. What can be asserted after a search?

For a finite family of $L_0$ candidates fixed before the labels, one can bound *activation* separately from expected energy. Suppose each satisfies the hypotheses of (6), and let $\nu_l>0$ denote its noise trace bound. For $\kappa>1$, the probability that any contrast survives is at most

$$
\min\left\{1,\ \sum_{l=1}^{L_0}
 \frac{2+1/\lambda}{2+1/\lambda+(\kappa^2-1)^2\nu_l}\right\}.            \tag{10}
$$

Indeed survival requires $R_l-\mathbb E R_l>(\kappa^2-1)\nu_l$. Apply the one-sided variance bound $\Pr(U-\mathbb EU\ge t)\le\operatorname{Var}(U)/(\operatorname{Var}(U)+t^2)$ and (5), then union bound without assuming independent cuts. The one-sided inequality follows by bounding the second moment of $U-\mathbb EU+\operatorname{Var}(U)/t$ on the event. A coarser expectation bound for the selected contrast is $L_0 M_\kappa$ for $\kappa\ge1$, by bounding its squared length by the sum. Both can be loose.

The independent-row calculation has specific limits.

- If Bernoulli means differ from the working probabilities, $w_j\le h_j$ can fail. The exact trace and fourth-moment formulas still hold under independence with the true variances. For a conservative alternative, replacing $w_j$ by $1/4$ in $K$ gives an upper bound $K_+$ for any independent Bernoulli rows. Using $\nu_+=\operatorname{tr}K_+$ **in the threshold itself** would give the analogue of (6) with $2\|K_+\|_{\rm op}+1/\lambda$ in the numerator. The implemented threshold uses $\nu$.
- With correlated rows, $\operatorname{Cov}(Pa)$ includes cross terms. For independent groups $g$ of dependent rows the covariance is bounded above by $\sum_g n_g\sum_{j\in g} w_j k_jk_j^\top$ by Cauchy–Schwarz on each scalar projection. Formula (5) need not follow from that covariance bound. Group-aware encodings alone do not supply independent noise.
- In an actual boosted ensemble, previous predictions, the root baseline, supervised encodings and selected ancestors can all depend on the same labels. Conditioning on those quantities can change both means and dependence. Selection among candidate thresholds can also favor unusually large contrasts. The one-candidate bounds cannot be assigned to an adaptive winner by treating its observed design as fixed. An independent estimation sample with frozen structure could justify the conditional argument if the remaining assumptions hold.
- The prescribed mixture uses $\kappa=0.45$ on the two depth-eight paths and zero on four others, selected using training and validation development runs. Equations (6) and (7) concern the higher-threshold regime studied as a theoretical comparison. They do not imply an error bound for the tuned ensemble, its calibration or its test loss.

## 6. Consequences for field explanations

At a fixed selected cut compare the fitted level to one using the constant jump $s\mu$ on exactly the same participating parents. Freeze all other increments and rules. For any query and reference, in the game that replaces whole original fields, the change in the logit Shapley vector satisfies

$$
\|\Delta\phi\|_1
 \le \eta \sum_i|\widehat b_i-s\mu|
 \le \eta\,s\,(\sqrt R-\rho)_+\,\sqrt{\sum_i d_i^{-1}}.               \tag{11}
$$

For the first inequality, the node contribution is a weighted difference of the indicators of its right and left child paths, with absolute coefficients $1-q_i$ and $q_i$ times $\eta|\widehat b_i-s\mu|$. Each path indicator has Shapley norm at most one for univariate predicates. To see this, intersect all requirements on each field. An impossible path contributes zero. Otherwise some $u$ fields must come from the query and some $v$ from the reference. In a random order of these fields, all query requirements precede the reference requirements with probability $1/\binom{u+v}{u}$. Only on that event can a last required query field turn the indicator on or a first required reference field turn it off. Its total absolute attribution is $(\mathbf1\{u>0\}+\mathbf1\{v>0\})/\binom{u+v}{u}\le1$. This argument includes paths reachable only by hybrids. Apply linearity, then weighted Cauchy–Schwarz and (2) for the second inequality. The bound also holds after averaging references.

If the participating parents cover the whole input domain, the common part is $\eta s\mu(T(x)-\sum_i q_i I_i(x))$, where $I_i$ is the parent indicator. For a new field absent from the ancestors, the first term is a univariate function of that field and the second depends only on the ancestors. The common part then creates no interaction with the new field. Partial participation can retain an interaction through the gate $\sum_i I_i(x)$ multiplying $T(x)$. Even (11) controls only the cost of the contrasts relative to a fixed common comparator. It does not guarantee smaller top sets, stability under reference changes or that refitting after removing contrasts would keep the tree unchanged.

## 7. Relation to the earlier sharing rule

[PooledBoost in 248](../pooled248/theory.md) allows a priced local alternative and optional participation. Its squared penalty $\rho_0\sum_i(b_i-\beta)^2$ pulls participants toward a fitted common location. Even with membership fixed, a finite positive $\rho_0$ normally leaves unequal jumps unequal. Optimizing the membership can require a truncated least-squares search. That design can reject damaging participants and bound their influence through the price of an alternative.

Here all geometrically supported parents participate at positive $\kappa$. The disagreement penalty is an unsquared norm in the Newton metric. It gives exact equality below a data-dependent radius, bounded removal of contrast length above it, and an exact composition with field shrinkage. Five streaming sums suffice for the level profile. The tradeoff is that a large parent can dominate the mean, a locally weak parent can take a jump that reduces its own quadratic improvement, and a truly opposed effect can be erased. Deferral permits a currently unsupported node to try a later test. It does not provide the local competing split or the influence cap from 248. These are differences of mechanism, without an ordering of predictive performance.
