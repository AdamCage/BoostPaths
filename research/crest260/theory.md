# CrestBoost · rectangular stopping rules for a fitted ensemble

CrestBoost calibrates the **logit** of a fixed ensemble. Its deployment cost in trees is that of the longest retained prefix of each path. The stopping rules have three useful properties.

- A nonnegative mixture has an exact representation on the original trees. Its edge multipliers obey stronger restrictions than coordinatewise monotonicity.
- The Shapley effect of changing one edge is bounded by the size of the change, **in total absolute attribution over all original fields**. A more precise bound depends on which path predicates can be satisfied by the query and the reference.
- A finite convex problem chooses the mixture. A feasible iterate and a set of weights on a subset of its margin constraints give a checkable upper bound on optimization error.

All results concern fixed inputs, trees, encodings and reference games. Probabilities are obtained only after logit averaging. No distributional or out-of-sample coverage claim is made.

## 1. Stopping and compilation

Consider one calibration half. The six retained paths have weights $1/6$. Write the full logit as

$$
F(x)=\frac16\sum_{a=1}^6\left(\alpha_a+\sum_{t\in a} v_{t,L_t(x)}\right).
$$

A tree $t$ has stopping values $v_{t,u}$ at **all** nodes, including the root and internal nodes. $L_t(x)$ is the ordinary leaf. Each predicate uses a single original field, possibly through one of several deterministic encodings fitted for that path. The same field may recur.

For each field sum $\eta_a^2 E_{a,t,l}$ over its retained split levels, where $\eta_a$ is the learning rate and $E_{a,t,l}$ is the recorded energy added by the Newton jumps before multiplication by $\eta_a$. The initial regularization history contributes nothing. Rank fields by decreasing total, breaking ties by field index. Only the resulting fixed ordering is needed in the proof.

For an edge $e=(u,v)$ define $\Delta_e=v_{t,v}-v_{t,u}$. Its demand $(r_e,h_e)$ is the largest numerical rank and the number of distinct fields among all predicates from the root **through the split at $u$**. Both demands are nondecreasing along a path. With $p$ fields and depth limit $d\ge1$, the rank budgets are the powers of two below $p$, followed by $p$. At rank budget $R$ use the distinct positive order budgets in $\{1,2,3,\min(R,d)\}$ that do not exceed $\min(R,d)$. Denote the budget set by $\mathcal J$ and the full budget by $f=(p,\min(p,d))$.

For $j=(R,H)$ stop just before the first edge requiring $r_e>R$ or $h_e>H$. If there is no such edge, use the leaf. Let $I_e(x)$ indicate traversal of $e$ in the **unmodified** tree. The stopped tree returns

$$
v_{t,0}+\sum_{e\in t} I_e(x)\Delta_e
                   \mathbf 1\{r_e\le R,\ h_e\le H\}.                    \tag{1}
$$

Indeed the accepted edges on a route form a prefix, whose increments telescope. Let $F_j$ include the same intercepts and averaging as $F$, so $F_f=F$. Write $\mu_j$ for the mean of $F_j$ on the training rows evaluated with the fitted deployment maps and $\mu=\mu_f$. The calibrated predictor and its edge multiplier are

$$
C_{b,w}(x)=\mu+b+\sum_{j\in\mathcal J} w_j(F_j(x)-\mu_j),
\qquad
M_w(r,h)=\sum_{(R,H)\in\mathcal J:\ R\ge r,\ H\ge h}w_{R,H}.                     \tag{2}
$$

Here $w\ge0$, with scale $s=\sum_j w_j$. When $s>0$ the normalized weights are a distribution on stopping rules. When $s=0$ the predictor is constant. The choice $(b,w)=(0,e_f)$ reproduces $F$.

**Compilation theorem.** Keep every predicate. Replace the root value of each tree by $s v_{t,0}$ and recursively set

$$
v'_{t,v}=v'_{t,u}+M_w(r_e,h_e)\Delta_e.
$$

Replace each path intercept by $s\alpha_a+\mu+b-\sum_jw_j\mu_j$. The resulting six-path average equals $C_{b,w}$ on every input, including every hybrid used for explanations.

**Proof.** Substitute (1) into (2) and exchange the finite sums. The coefficient of each traversed increment within its path is exactly $M_w$. The constant shift is the same in all six paths, hence enters once after averaging. Equivalently, at every node store a vector of stopping values, copying a parent's component when the next edge is disallowed. Its dot product with $w$ satisfies the recursion. This is the [vector construction](../../src/boostpaths/crest_paths/basis.py). In particular, scaling each original leaf by the multiplier of its last edge would generally give the wrong answer. $\square$

The procedure shrinks each increment relative to the global scale $s$, since $0\le M_w\le s$. It need not shrink absolute logits relative to the original model. Rank and order control different aspects of the representation. A component with limits $(R,H)$ depends only on the first $R$ fields, and (1) writes it as a sum of functions of at most $H$ fields each. Its entire prediction can involve more than $H$ fields.

## 2. Which multipliers are possible?

Let $R_1<\cdots<R_m=p$ be the rank thresholds and $D=\min(p,d)$. Round each demand rank upward to its first threshold index $i$. Use a full $m\times D$ array $W$ with $W_{ih}=w_{R_i,h}$ on the allowed budgets and zero elsewhere. Define

$$
T_{ih}=\sum_{a\ge i,\ l\ge h} W_{al},\qquad T_{m+1,h}=T_{i,D+1}=0
$$

including a zero corner. These are the possible values of $M_w$ before restricting to observed demands.

**Characterization.** A full array $T$ occurs if and only if

$$
W_{ih}=T_{ih}-T_{i+1,h}-T_{i,h+1}+T_{i+1,h+1}                          \tag{3}
$$

is nonnegative everywhere and zero on omitted budgets. The scale is $T_{11}$. Necessity follows by differencing twice. For sufficiency, summing (3) over every upper rectangle telescopes back to $T$. This is Möbius inversion on two finite chains.

Nonnegative multipliers decreasing in each demand need not satisfy (3). For $p=4,d=2$, assign the rows for rank thresholds $1,2,4$ the values $(1,0.8),(1,0.8),(0.8,0)$. These are coordinatewise nonincreasing. The required weight at $(R,H)=(2,1)$ is $1-0.8-0.8+0=-0.6$. The contradiction uses only demands possible on individual paths. Repeating a field never increases the order.

**Missing demands.** Let $S$ contain the distinct rounded demands on reachable edges of nonzero increment. A specification on $S$ is feasible exactly when it has a completion satisfying (3). Equivalently, let $A$ have rows in $S$, columns in $\mathcal J$ and entries $\mathbf 1\{R_i\le R,\ h\le H\}$. Feasibility of $t$ is $t=Aw$ for some $w\ge0$. By finite-dimensional cone separation, this holds exactly when $z^\top t\ge0$ for every vector $z$ whose sum over the demands allowed by **each** budget is nonnegative. Indeed these sums form $A^\top z$, and the cone generated by the finitely many columns of $A$ is closed.

On the complete grid the weights are unique. On $S$ the unrestricted linear ambiguity has dimension $|\mathcal J|-\operatorname{rank}(A)$. At strictly positive weights every kernel direction admits sufficiently small perturbations of either sign. More generally, a feasible $w$ is unique for its specified multipliers precisely when

$$
\ker A\ \cap\ \{v:v_j\ge0\ \text{whenever }w_j=0\}=\{0\}.
$$

Indeed the difference of another solution and $w$ lies in this intersection. Conversely a sufficiently small positive multiple of any such direction preserves nonnegativity when added to $w$. Missing cells alone need not cause ambiguity because the omitted budgets already impose equalities. If two budgets admit exactly the same nonzero edges, their centered columns coincide and their weight can be redistributed freely at fixed sum. For instance, if all splits use the first-ranked field, every budget gives the full predictor. Coincident or canceling tree functions can create further dependencies. The unique penalized solution below does not establish statistical identifiability of individual weights.

## 3. Exact attribution and sensitivity to stopping

For query $x$ and reference $z$, let $x_S:z_{-S}$ take all original fields in $S$ from $x$ and the others from $z$. The logit evaluated at this input defines the game. Univariate fitted maps commute with this replacement. Every occurrence of a field must use the same endpoint. Write $\phi(G;x,z)$ for the ordinary Shapley vector of predictor $G$. Linearity and the zero contribution of constants give

$$
\phi(C_{b,w};x,z)=\sum_jw_j\phi(F_j;x,z).
$$

The reference **logit** does include the intercept and centering. The [vector traversal](../../src/boostpaths/crest_paths/credits.py) can process all budgets together because the possible branch assignments are shared.

**Edge lemma.** For the game $I_e$ consider each field's path predicates jointly. If some field has no endpoint satisfying all its path predicates, $I_e$ vanishes on every hybrid. Otherwise let $P$ contain the fields that must use the query and $Q$ those that must use the reference. All remaining fields are free. The game is

$$
I_e(S)=\mathbf 1\{P\subseteq S,\ Q\cap S=\varnothing\}.
$$

Put $u=|P|$, $v=|Q|$, $c=\binom{u+v}{u}$. For a player in $P$ its contribution is $1/(uc)$, for a player in $Q$ it is $-1/(vc)$, and for all others it is zero. Formulas with an empty player class are omitted. Hence

$$
\kappa_e(x,z):=\|\phi(I_e;x,z)\|_1
   =\frac{\mathbf 1\{u>0\}+\mathbf 1\{v>0\}}{c}\le1.                   \tag{4}
$$

Set $\kappa_e=0$ for impossible paths. To prove (4), consider a uniformly random ordering restricted to $P\cup Q$. The indicator can switch on only when all $P$ precede all $Q$, an event of probability $1/c$. In that case the last of $P$ switches it on if $u>0$, and the first of $Q$ switches it off if $v>0$. Symmetry gives the stated shares. If both classes are present then $c\ge2$. The constant one is attained, including when $u=v=1$. In that case the two pure endpoints both have indicator zero while the mixed decisions matter.

For two mixtures on the same ensemble write $\Delta M_e=M_w(r_e,h_e)-M_{\tilde w}(r_e,h_e)$. By (1), (2) and the triangle inequality,

$$
\|\phi(C_{b,w};x,z)-\phi(C_{\tilde b,\tilde w};x,z)\|_1
 \le \frac16\sum_{a,t,e}|\Delta M_e|\,|\Delta_e|\,\kappa_e(x,z).          \tag{5}
$$

For two nested single budgets only the discarded increments contribute. In particular, for a rank cutoff $R$, the absolute attribution mass of fields ranked worse than $R$ is bounded by the right side with $|\Delta M_e|=M_w(r_e,h_e)\mathbf 1\{r_e>R\}$. This follows because an edge using only the first $R$ fields has zero contribution to every other field. For a reference distribution, average the bounds with its weights. One can replace all $\kappa_e$ by one for a bound uniform over endpoints. Summing only edges traversed by the two pure endpoints need not give a bound.

The same uniform bound controls the centered logit. In (2) each edge contributes its increment times $I_e(x)$ minus the same term averaged over training inputs. The centered indicator has absolute value at most one, so

$$
\sup_x\left|C_{b,w}(x)-C_{\tilde b,\tilde w}(x)-(b-\tilde b)\right|
 \le \frac16\sum_{a,t,e}|\Delta M_e|\,|\Delta_e|.
$$

## 4. A robust signed top set

Fix a panel of $M$ training queries, $1\le M\le128$, and eight training references. For query $i$ and reference $r$, let $\Phi_{ir}$ have one column $\phi(F_j;x_i,z_r)$ per budget. For reference weights $q$ write

$$
a_i(q,w)=\sum_{r=1}^8 q_r\Phi_{ir}w,\qquad
q^0=(1/4,1/4,1/4,1/4,0,0,0,0),\qquad a_i(w)=a_i(q^0,w).
$$

Assume $p\ge2$ and let $k=\min(3,p-1)$. Fix $T_i$ to the $k$ largest absolute entries of $a_i(e_f)$, breaking ties by field index. For $j\in T_i$ fix $\sigma_{ij}$ to the sign of that entry, using $+1$ at zero. Also fix $s_i=\max(0.25,\|a_i(e_f)\|_2)$. These quantities are computed **before** optimization. Choosing the selected fields anew at each iterate would change the convexity argument.

Move total mass at most $\rho=0.10$ from the first four references to the last four. For nonnegative transfers $\lambda_{uv}$ with $\sum_{u,v}\lambda_{uv}\le\rho$,

$$
q=q^0+\sum_{u\le4<v}\lambda_{uv}(e_v-e_u).
$$

There is sufficient mass at every donor because $\rho\le1/4$. Thus the allowed set is the convex hull of $q^0$ and the 16 points $q^0+\rho(e_v-e_u)$. Denote these 17 points by $V$. This follows by assigning weight $\lambda_{uv}/\rho$ to the corresponding point and the leftover weight to $q^0$.

Define the worst signed separation

$$
m_i(w)=\min_{\substack{q\in V,\ j\in T_i,\ l\notin T_i\\ \epsilon\in\{-1,1\}}}
  \{\sigma_{ij}\, a_{ij}(q,w)-\epsilon\,a_{il}(q,w)\}.                \tag{6}
$$

For each contrast the minimum over the hull equals the minimum over $V$ by linearity. In fact if $d_r$ denotes that contrast at a single reference, the minimum is
$(q^0)^\top d-\rho[\max_{u\le4} d_u-\min_{v>4} d_v]_+$.
Minimizing over the two signs compares with the absolute value of the outsider. Therefore $m_i(w)>0$ is equivalent to strict preservation of the specified signs and top **membership** over every allowed transfer, with no restriction on the order within $T_i$. At equality no strict certificate follows. The condition also suffices under the extra constraint of preserving the reference logit, which only restricts transfers further.

Two useful consequences are as follows.

1. For the same fixed $T_i$ and signs,

   $$
   |m_i(w)-m_i(\tilde w)|\le
     \max_{r=1,\ldots,8}\|\Phi_{ir}(w-\tilde w)\|_1 .
   $$

   Each contrast has two coefficients of magnitude one on different fields. Apply the triangle inequality, average over the references, and take minima. Thus the right side of (5), maximized over references, also bounds the loss of margin under further stopping.
2. With $m_i(w)>0$ the nominal top set carries absolute mass at least $k\,m_i(w)$, and the remaining mass is at most $\sqrt{p-k}\,\|a_i(w)_{T_i^c}\|_2$ by Cauchy–Schwarz. This gives a sufficient criterion for $90\%$ coverage by $T_i$ if the latter upper bound is at most $k\,m_i(w)/9$. A small squared tail penalty by itself does not ensure this criterion.

## 5. Objective and uniqueness

Write $n$ for the number of calibration rows, $n_g$ for their group counts and $N=n^2/\sum_g n_g^2$. Thus $1\le N\le\#\{g\}$ by Cauchy–Schwarz. This is a deterministic loss multiplier. The loss still averages rows and does not give each group equal total weight. Define $Z_{ij}=F_j(x_i)-\mu_j$ on the calibration rows, $\ell(y,t)=\log(1+\exp t)-yt$, $\xi=0.15/\sqrt k$ and $\lambda=0.75\sqrt N$. The panel index below refers to the separate training queries.

$$
\begin{aligned}
J(b,w)={}&\frac{N}{n}\sum_{i=1}^n\ell(y_i,\mu+b+Z_iw)
  +32b^2+32(w_f-1)^2+10\sum_{j\ne f}w_j^2
  +16(\mathbf1^\top w-1)^2\\
 &+\frac{\lambda}{M}\sum_{i=1}^M\left[
 \frac{\|a_i(w)_{T_i^c}\|_2^2}{s_i^2}
 +6\left[\xi-\frac{m_i(w)}{s_i}\right]_+^2\right],
 \qquad b\in\mathbb R,\quad w\ge0.
\end{aligned}                                                         \tag{7}
$$

The intercept adjustment $b$ is unrestricted in sign and penalized. The scale is learned through $w$. The first panel term charges tail magnitude, the second charges insufficient separation. Each query failing strict preservation contributes at least $6\xi^2$ inside the panel average, so the fraction failing is at most that average divided by $6\xi^2$, capped at one. This statement concerns the panel only.

Write $x=(b,w)$, $x^0=(0,e_f)$ and let $Q$ be diagonal with entries 64 for $b,w_f$ and 20 for all other weights. The three individual ridge terms are $\tfrac12\|x-x^0\|_Q^2$, where $\|u\|_Q^2=u^\top Q u$. For each query, write

$$
\delta_i(w)=\xi-m_i(w)/s_i=\max_{c\in\mathcal C_i}\{\xi+A_{ic}^\top w\}
$$

using the negatives of the contrasts in (6) divided by $s_i$. There are at most $34 k(p-k)$ rows per query. As a finite maximum of affine functions, $\delta_i$ is convex. The map $r\mapsto[r]_+^2$ is convex and nondecreasing. All other terms after removing the individual ridges are convex as well. In particular the tail term is a positive semidefinite quadratic form. Equivalently one can minimize over variables $t_i\ge0$ subject to $t_i\ge\xi+A_{ic}^\top w$ for every $c$, replacing the squared hinge by $t_i^2$.

Thus $J$ is strongly convex in the $Q$ metric, with Euclidean modulus at least 20. It is continuous, coercive and minimized over a nonempty closed convex set, so a unique minimizer $x^\star$ exists even for identical design columns. Strong convexity and constrained optimality give

$$
J(x)-J(x^\star)\ \ge\ \tfrac12\|x-x^\star\|_Q^2
\quad\text{for every feasible }x.                                    \tag{8}
$$

For example, apply strong convexity along the feasible segment from $x^\star$ to $x$ and let the segment fraction tend to zero. No interior solution assumption is needed.

## 6. A checkable gap for an incomplete working set

The [solver](../../src/boostpaths/crest_paths/calibrate.py) adds one currently worst contrast per query and uses a decreasing-temperature log-sum-exp on accumulated rows to locate candidate points. The smoothed maximum over a subset can be on either side of the full maximum. Its objective value alone cannot certify (7).

**Lower bound.** At any feasible candidate $x=(b,w)$ choose for each query arbitrary probability weights $\pi_{ic}$ on any nonempty subset of its rows. In particular these may be the softmax weights at the current iterate. Form $\bar A_i=\sum_c\pi_{ic}A_{ic}$ and **freeze** them. Let $J_\pi$ replace $[\delta_i(v)]_+^2$ in (7) by $[\xi+\bar A_i^\top v]_+^2$ for all argument weights $v$. Because an average cannot exceed the maximum and the squared positive part is nondecreasing, $J_\pi\le J$ everywhere. This is true even when the subset and its probabilities were chosen using $x$.

$J_\pi$ is differentiable and retains the same individual ridges. With $g=\nabla J_\pi(x)$ the margin part contributes $12\lambda M^{-1}\sum_i [\xi+\bar A_i^\top w]_+ \bar A_i$ to its weight gradient. In particular the hinge is evaluated at the **averaged affine form**, without a log-sum-exp correction. For every feasible $x+d$,

$$
J(x+d)\ge J_\pi(x+d)
 \ge J_\pi(x)+g^\top d+\tfrac12 d^\top Qd .
$$

The last expression separates. Its minimizing displacement on the feasible orthant is

$$
d_b=-g_b/Q_{bb},\qquad
d_j=\max(-w_j,-g_j/Q_{jj})\quad(j\in\mathcal J).
$$

The first coordinate is free. The maximum in each other coordinate enforces $w_j+d_j\ge0$. This gives the global bracket

$$
L(x,\pi)=J_\pi(x)+g^\top d+\tfrac12d^\top Qd
  \ \le\ J(x^\star)\ \le\ U(x)=J(x).                                 \tag{9}
$$

**Upper bound.** Evaluate $U$ with exact separation over all 17 transfers, irrespective of how few rows were used in the optimization. At each transfer, subtract the largest absolute outsider from the weakest signed selected attribution. Taking the smallest such difference gives (6) without storing the full contrast matrix.

**Sharpness.** If the rows can be chosen freely, some choice of $\pi$ gives equality in (9) at $x^\star$. Indeed the squared hinge is a finite maximum of the squared positive parts of the individual affine forms. Its subgradients at a positive violation are the convex hull of the gradients of the maximizing rows. At a nonpositive violation the subgradient is zero. In either case every such subgradient is attained by the gradient of the frozen surrogate there, since all maximizing affine forms have the same value. The convex subgradient sum rule applies because the terms are finite and continuous on the whole space. At a constrained optimum we can thus choose $\pi$ supported on maximizing rows so that $J_\pi(x^\star)=J(x^\star)$ and its gradient vanishes on the free and positive coordinates and is nonnegative on zero weights. Then $d=0$ in (9). The softmax used in a finite run need not find these probabilities.

The largest lower bound over iterations and the smallest upper bound remain valid even if attained at different iterates. For the retained feasible point $\hat x$ with smallest upper bound, let $\Gamma=\min U-\max L$. Equation (8) gives $\|\hat x-x^\star\|_Q\le\sqrt{2\Gamma}$. In particular the change in normalized margin between the retained and optimal weights is bounded by

$$
\left|\frac{m_i(\hat w)-m_i(w^\star)}{s_i}\right|
 \le \sqrt{2\Gamma}\max_{c\in\mathcal C_i}\|Q_w^{-1/2}A_{ic}\|_2,
$$

where $Q_w$ omits the intercept. This follows by weighted Cauchy–Schwarz for every contrast. The bracket requires no convergence claim about a fixed iteration cap. It is a real-arithmetic argument. The implementation uses floating-point arithmetic, so its reported gap is a numerical diagnostic without directed-rounding guarantees. With the panel penalty disabled, use the same calculation with $J_\pi=J$. A scale-only control restricts $w$ to the full-budget coordinate.

## 7. Combining the two calibration halves

Split validation by entire groups. In one direction use the first half to select path prefixes and the other to calibrate (7). Reverse these roles for the second fit. Recompute the rankings, centering constants, reference targets and calibration parameters for each fitted collection as needed.

For each of the six paths, suppose the two retained versions share the same fitted encoding, class orientation, thresholds and original predicates up to the shorter prefix. Compile each calibration separately. Extend the shorter path to the longer one's length by zero response arrays for the additional trees. Average corresponding node values and intercepts. For every input both compiled copies route identically in every shared tree. The absent trees contribute zero in the shorter copy. Therefore this single collection of six paths computes exactly the mean of the two logits and, by linearity, their mean field attributions. Its tree count is the sum of the six prefix-length maxima. The two demand rankings and fitted weights need not agree. The resulting average need not be representable by one common rectangular mixture.

For a **common query and reference panel**, suppose the two fits certify the same selected set with the same signs, with margins $m^{(1)},m^{(2)}$ measured in original logit units. Every contrast of the averaged model is the average of the corresponding contrasts. Hence its worst margin is at least $(m^{(1)}+m^{(2)})/2$. This suffices for strict robustness when both are positive. Separate positive margins with different signed sets give no such conclusion. Opposite logits, for example, can each have a strictly separated leading field and average to zero.

Both validation halves influence the resulting predictor. The objective gap, exact compilation and signed-set tests describe that finite procedure and the specified reference changes. They imply neither better predictive loss on unseen observations nor stability on new queries, new reference panels, refitted trees or a different explanation game.
