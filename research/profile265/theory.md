# 265. Profiling a table direction during tree growth

The unit of optimization is **one candidate threshold at one level of one
tree**. Its jumps and the current round's table coefficient can be solved
together with three scalar sums. A second result below bounds the cost of
freezing earlier jumps relative to a simultaneous refit on the same tree.
All statements concern exact arithmetic unless specified otherwise.

## 1. Conditional quadratic model

Condition on a training design, a table vector $B$, current logits $s$ and
the round's eligible cuts. The [offset construction](../../src/boostpaths/profile_paths/offset.py)
fits an entire match dictionary on the complement of each held-out group
fold. For each held-out row it sums the table outputs and subtracts the mean
of those sums on the fitting complement. A complement with fewer than three
groups or a single class contributes zeros. Thus each held-out label is
excluded from its own dictionary fit given the folds and design. Different
fits share data. The resulting vector can have nonzero ordinary and
curvature-weighted means. Validation and deployment use a separately fitted
full-training map with its own training center.

For Bernoulli loss with stabilizer $\sigma\ge0$ around a fixed prior logit
$s_0$, take $p_i=\operatorname{sigmoid}(s_i)$,
$g_i=y_i-p_i-\sigma(s_i-s_0)$ and
$H=\operatorname{diag}(p_i(1-p_i)+\sigma)\succ0$. These derivatives stay
fixed throughout the tree. Write $\|x\|_H^2=x^\top Hx$, let $\lambda>0$
be the ridge on the tree coefficients and $\rho=4$ the ridge on the
scalar **increment** $d$ in this round. The derivations allow any $\rho>0$.
There is no penalty here on the cumulative table slope from earlier rounds.

Start with $F=a\mathbf1$, where $a=G/D_0$,
$G=\mathbf1^\top g$ and $D_0=\lambda+\mathbf1^\top H\mathbf1$.
This optimizes the constant with $d=0$. Subsequently $F$ includes the
unscaled jumps already committed in this tree. For a common threshold,
each eligible parent $j$ contributes one column $X_j$ equal to the right
indicator minus its share $q_j$ of parent curvature inside that parent
and zero elsewhere. A waiting parent contributes no column. Set

$$
D=X^\top HX+\lambda I,\quad z=X^\top g,\quad c=X^\top HB,\quad
A=\rho+B^\top HB,\quad b=B^\top(g-HF).
$$

The columns have disjoint supports, so $D$ is diagonal with entries
$D_j=\lambda+H_jq_j(1-q_j)$ for parent curvature $H_j$. Centering gives
$X^\top HF=0$ since $F$ is constant on each parent. This argument also
gives pairwise $H$-orthogonality of **all** tree columns, including the
constant, across levels. An earlier predicate is constant on every later
descendant, including after skipped levels.

The twice-scaled quadratic improvement of the new variables, relative to
$F$ with $d=0$ and ignoring costs already paid, is

$$
2z^\top u-u^\top Du+2d(b-c^\top u)-Ad^2 .
\tag{1}
$$

For fixed $u$, the maximizing $d$ is $(b-c^\top u)/A$. At $u=0$ its value
is $b/A$ and its gain is $b^2/A$. Subtract that common gain. The resulting
profile is

$$
2\ell^\top u-u^\top M u,\qquad
\ell=z-cb/A,\qquad M=D-cc^\top/A .
\tag{2}
$$

Both corrections arise from the same elimination. The second accounts
for the ability to change the fitted table coefficient when the split moves.

## 2. Three sums and the field penalty

Write

$$
L=\sum_j\ell_j^2/D_j,\qquad T=\sum_j c_j\ell_j/D_j,\qquad
C=\sum_j c_j^2/D_j .
$$

By projecting $H^{1/2}B$ onto the mutually orthogonal $H^{1/2}X_j$ and
enlarging their squared norms by $\lambda$, we obtain
$C\le B^\top HB=A-\rho$. In particular $A-C\ge\rho$. Equivalently

$$
u^\top M u=\lambda\|u\|^2+
\min_t\{\|Xu+Bt\|_H^2+\rho t^2\}.
$$

Consequently $M\succeq\lambda I$ and
$(1-C/A)D\preceq M\preceq D$. Multiplication by $M$ verifies

$$
\delta=\frac{T}{A-C},\qquad
u_* =D^{-1}(\ell+c\delta),\qquad
Q=\ell^\top M^{-1}\ell=L+\frac{T^2}{A-C}.
\tag{3}
$$

Here $c^\top u_*=A\delta$. The unpenalized table update after accepting
these jumps is $b/A-\delta$. By $T^2\le CL$,

$$
L\le Q\le\frac{L}{1-C/A}\le\frac A\rho L .
$$

The first equality holds exactly at $T=0$, including orthogonality through
cancellation across parents. The middle upper bound is attained when
$\ell$ is proportional to $c$. If $z_j=0$, the corresponding jump can
still be nonzero. Dropping such parents before profiling can change the
winner. If $B=0$ all three strategies below coincide. If $B$ is constant
within each current parent, then $c=0$ and the three level decisions agree.

For the candidate's original field, let $E$ be its current energy. Subtract
$2\tau(\sqrt{E+u^\top Mu}-\sqrt E)$ from (2). For $Q>0$, Cauchy–Schwarz
in the $M$ metric gives the best jumps at norm $r$ as $u=r u_*/\sqrt Q$.
Hence maximize

$$
V_E(\sqrt Q)=\max_{r\ge0}\left\{
  2r\sqrt Q-r^2-2\tau(\sqrt{E+r^2}-\sqrt E)\right\}.
\tag{4}
$$

The norm penalty is convex and the quadratic strictly concave, giving a
unique optimum. For $E>0$ solve
$r+\tau r/\sqrt{E+r^2}=\sqrt Q$. The left side is strictly increasing
and the root lies in $[(\sqrt Q-\tau)_+,\sqrt Q]$. At $E=0$ use
$r=(\sqrt Q-\tau)_+$. At $Q=0$ use zero jumps. Only the winner advances
its energy by $r^2$ before applying the learning rate. With scale
$s_u=r/\sqrt Q$ the coefficient becomes $b/A-s_u\delta$. Using the
unscaled $\delta$ after shrinking the jumps would give the wrong update.

Advance $F\leftarrow F+Xu$ and $b\leftarrow b-c^\top u$. Reoptimizing
$d$ at each level updates the same scalar. After the last level the actual
increment is $\eta(F+Bd)$ with $d=b/A$, including the constant $a$. Only
this last coefficient is multiplied by $\eta$ and added to the accumulated
table slope. Earlier jumps remain fixed.

The [implementation](../../src/boostpaths/profile_paths/model.py) starts each
field at $E=(2\tau)^2$ and carries it across trees. As in
[256](../offset256/theory.md), when $\sqrt E\ge h>0$ the score
bound $V_E(\sqrt Q)\ge hQ/(h+\tau)$ follows by replacing the square-root
increment in (4) by its upper bound $r^2/(2h)$. Also $V_E\le Q$ and
$V_E$ is nondecreasing in $\sqrt Q$. Thus one can keep the best raw cut
per field or column, and skip candidates whose raw bound cannot improve
the incumbent. Ties, near-zero gains and floating-point tolerances can
affect the chosen representative.

**Sensitivity for a fixed state.** Holding $H,B,F$, history and candidate
columns fixed, a gradient perturbation $\Delta g$ changes $\sqrt Q$ by at
most $\|\Delta g\|_{H^{-1}}$, even when $C/A$ is close to one. To see this,
let $W$ stack $H^{1/2}X,\sqrt\lambda I,0$ vertically, and let $\Pi$ project
onto the orthogonal complement of the stacked vector
$(H^{1/2}B,0,\sqrt\rho)$. Then $W^\top\Pi W=M$ and
$\Delta\ell=W^\top\Pi(H^{-1/2}\Delta g,0,0)$. The columns of
$\Pi W M^{-1/2}$ are orthonormal, proving the bound by contraction and
the reverse triangle inequality. The same bound holds for $\sqrt{V_E}$,
since its derivative with respect to $\sqrt Q$ on the positive part is
$r/\sqrt{V_E}\le1$ by (6) below. A square-root score margin larger than
twice the perturbation norm therefore preserves a unique winner. Refitting
the table or recomputing earlier jumps is outside this fixed-state bound.

## 3. What the controls isolate

For **after**, use $z,D$ in (2) and the $D$ norm for history. This holds
$d=0$ during structure selection. For **residual**, use $\ell,D$ and the
$D$ norm, equivalent to holding $d=b/A$ fixed during the level. Freeing it
after a residual step adds $(c^\top u)^2/A$ to that step's quadratic gain.
**Profile** uses $\ell,M$ for both the jumps and the history metric.
All strategies use the same end-of-tree rule for $d$. At a common state
and candidate, profile weakly improves the score over residual. The
improvement follows from (3) and monotonicity of (4). It does not order
subsequent trajectories with different fields, states or gradients.

**A ranking reversal from the denominator alone.** There are 64 rows,
two candidate predicates and one parent. Each row has $B=+2$ or $-2$.
The counts specify the joint distribution within every cell.

| Predicate 1 | Predicate 2 | Rows | $y=1$ | $B=+2$ | Both $y=1$ and $B=+2$ |
|---|---|---:|---:|---:|---:|
| 0 | 0 | 16 | 4 | 3 | 0 |
| 0 | 1 | 16 | 8 | 13 | 5 |
| 1 | 0 | 16 | 9 | 0 | 0 |
| 1 | 1 | 16 | 11 | 16 | 11 |

Set $g=y-1/2$, $H=I/4$, $\lambda=1$, $\rho=4$ and $\tau=0$.
Then $a=b=0$, $A=68$. Both candidates have $D=5$.
Their respective $z$ values are 4 and 3, and $c$ values are 0 and 13.
After and residual both rank $16/5$ above $9/5$. Profile leaves $16/5$
unchanged but raises the other gain to $9/(5-169/68)=68/19$.
It chooses the second cut with $u=68/57$ and $d=-13/57$. The reversal
persists for equal positive initial energies because (4) then increases
strictly at positive gains. The example conditions on a supplied signal
and makes no assumption that a particular dictionary will learn it.

## 4. A certificate for the cost of freezing earlier jumps

Fix **one realized tree** with $m$ accepted levels. Retain all its columns,
the original $g,H,B$, the field assignment $f(j)$ of each level, and the
field energies at the start of the round. The following comparison allows
joint refitting of the root, all jumps and the scalar on those same columns.
It provides no comparison with trees of different structure.

Index the root by 0 and levels by $j=1,\ldots,m$. Use $X_0=\mathbf1$,
$u_0=a$, $c_0=\mathbf1^\top HB$, and write $D_j,c_j,M_j$ for the
corresponding blocks, with $M_j=D_j-c_jc_j^\top/A$ for $j>0$. Stack the
columns into $\mathcal X$, the coefficients into $u$ and the couplings
into $c$. Put $\mathcal D=\operatorname{diag}(D_0,\ldots,D_m)$ and
$\mathcal M=\mathcal D-cc^\top/A$. Orthogonality from Section 1 implies
the bounds of Section 2 for the stacked design as well. Define

$$
p_j=c_j^\top D_j^{-1}c_j/A,\qquad P=\sum_{j=0}^m p_j\le1-\rho/A<1 .
$$

For starting roots $h_f=\sqrt{E_f^{\rm start}}$, use the actual telescoping
field charge

$$
\mathcal P(u)=2\tau\sum_f\left(
\sqrt{h_f^2+\sum_{j>0:\, f(j)=f}u_j^\top M_j u_j}-h_f\right).
$$

Each term is a norm of an affine vector minus a constant. Importantly the
charge sums the **level** energies. The full quadratic includes off-diagonal
blocks from profiling the common scalar. Replacing the sum of level energies
by the full profiled norm would define a different penalty.

Let $J$ be the sequential value and $J^*$ the maximum of

$$
2g^\top w-\|w\|_H^2-\lambda\|u\|^2-\rho d^2-\mathcal P(u),
\qquad w=\mathcal Xu+Bd .
\tag{5}
$$

Write $d_j$ for the scalar optimum after level $j$, including $d_0$ after
the root. Let $r_j^2=u_j^\top M_j u_j$ for $j>0$. If $R_j$ is the field
root just after that level, $R_{f,*}$ its terminal root and $E_j$ its
energy just before the level, the profile identity gives

$$
J=D_0 a^2+A d_0^2+\sum_{j=1}^m V_{E_j}(\sqrt{Q_j})
\ \ge\ D_0a^2+A d_0^2+\sum_{j=1}^m r_j^2 .
\tag{6}
$$

Indeed, (1)–(2) telescope relative to the preceding best scalar. Substitution
of the radial first-order condition gives
$V_{E_j}=r_j^2+2\tau\sqrt{E_j}(1-\sqrt{E_j}/R_j)\ge r_j^2$
at each accepted positive step.

**Theorem.** If $\tau=0$, then $J\ge(1-P)J^*$, with a sharp factor.
If $\tau>0$ and all starting roots are at least $h>0$, put
$\kappa=\tau/(4h)$. Then

$$
\boxed{\displaystyle
J\ \ge\ \frac{1-P}{1+2\kappa\sqrt P+\kappa^2}\,J^*.}
\tag{7}
$$

The study's $\kappa$ in this bound is at most $1/8$. The following
computable certificate is often more informative. Form

$$
e_0=-c_0d_m,\qquad
e_j=c_j(d_j-d_m)+
\tau(1/R_j-1/R_{f(j),*})M_j u_j,\quad j>0.
$$

Omit the second term for $\tau=0$. Then

$$
0\le J^*-J\le e^\top\mathcal M^{-1}e
= e^\top\mathcal D^{-1}e+
\frac{(c^\top\mathcal D^{-1}e)^2}{A-c^\top\mathcal D^{-1}c}.
\tag{8}
$$

The upper bound is exact when $\tau=0$. Given the block summaries and
jumps it takes linear time in the number of coefficients.

**Proof.** Eliminate $d$ in (5). The resulting quadratic has negative
curvature matrix $-2\mathcal M$. At the sequential point half the gradient
of the complete profiled objective equals $e$. For the root this follows
from $G=D_0a$. For each later block the local first-order condition is
$X_j^\top g-D_ju_j-c_jd_j=(\tau/R_j)M_j u_j$. At the end, $d_j$ has
changed to $d_m$ and the derivative of the field charge uses $R_{f(j),*}$.
Convexity of $\mathcal P$ bounds any improvement from a change $v$ above by
$2e^\top v-v^\top\mathcal Mv$. Maximizing this quadratic proves (8)
and gives equality if the charge vanishes.

Split $e=e^{(d)}+e^{(h)}$ into the change from later scalar updates and
the change from later field use. Write $w_j=c_j^\top u_j/\sqrt A$ for
$j>0$. Then $d_j=d_{j-1}-w_j/\sqrt A$ and Cauchy–Schwarz gives
$w_j^2\le p_j(r_j^2+w_j^2)$, hence
$|w_j|\le\sqrt{p_j/(1-p_j)}\,r_j$. Therefore

$$
\begin{aligned}
\|e^{(d)}\|_{\mathcal D^{-1}}^2
&=p_0\left(-\sqrt A d_0+\sum_{j>0}w_j\right)^2
  +\sum_{i>0}p_i\left(\sum_{j>i}w_j\right)^2\\
&\le\left[p_0+\sum_{j>0}\frac{p_j}{1-p_j}\sum_{i<j}p_i\right]
     \left(A d_0^2+\sum_{j>0}r_j^2\right)\le P J .
\end{aligned}
$$

The first inequality applies Cauchy–Schwarz separately to each squared
sum. The second uses $\sum_{i<j}p_i\le1-p_j$ and (6).

For the history term use $M_jD_j^{-1}M_j\preceq M_j$. Within a field
with start $h_f$ and finish $R$, its squared contribution is at most

$$
\tau^2\sum_{j:\,f(j)=f}r_j^2(1/R_j-1/R)^2
\le \tau^2\int_{h_f^2}^{R^2}(1/\sqrt t-1/R)^2\,dt
\le \frac{\tau^2}{16h_f^2}(R^2-h_f^2).
$$

The sum uses right endpoints of a decreasing function. For $x=R/h_f$
the integral is $2\log x-3+4/x-1/x^2$, vanishing at 1 with derivative
$2x[(x-1)/x^2]^2\le2x/16$ for $x\ge1$. Summing gives
$\|e^{(h)}\|_{\mathcal D^{-1}}\le\kappa\sqrt J$. Finally use the triangle
inequality and $\mathcal M\succeq(1-P)\mathcal D$ in (8) to obtain (7).

For sharpness without history take a tree with only a root, $G=0$ and
$B^\top g\ne0$. Then $J=(B^\top g)^2/A$ and directly
$J^*=J/(1-P)$. Even an ordinary centered $B$ permits nonzero $P$.
For example, take two equal-sized blocks with $B=+x,-x$, probabilities
$1/2,\epsilon$ and empirical positive fractions $1/2+\epsilon,0$,
respectively, for rational $0<\epsilon<1/2$ and zero stabilizer.
Then $G=0$. As $x$ increases from zero, $P$ varies continuously from zero
toward a limit arbitrarily close to one for sufficiently small $\epsilon$
and sufficiently many rows. This establishes sharpness over frozen designs
for every $0<P<1$. At $P=0$ the diagonal problem is solved exactly.

## 5. Risk, computation and scope

**Step size.** For the stabilized training loss
$\mathcal L(s)=\sum_i[\log(1+e^{s_i})-y_i s_i+\sigma(s_i-s_0)^2/2]$,
suppose its Hessian along the proposed step is bounded above by $K H$.
One sufficient value is $K=(1/4+\sigma)/\min_i H_{ii}$. Taylor's
inequality applied to (5) yields

$$
2[\mathcal L(s)-\mathcal L(s+\eta w)]
\ge\eta\left[J+\lambda\|u\|^2+\rho d_m^2+\mathcal P(u)
 +(1-\eta K)\|w\|_H^2\right].
$$

For $0<\eta\le1/K$ this is at least $\eta J$. In a hypothetical infinite
training run with fixed positive $\sigma$ and fixed
$0<\eta\le\sigma/(1/4+\sigma)$, nonnegativity of the loss implies
$\sum_{\rm rounds}J\le2\mathcal L(s_{\rm start})/\eta$. Thus (6) bounds
total added energy and the round gains vanish. This sufficient condition
need not hold at the chosen learning rates. It concerns training updates
on the fixed out-of-fold design before validation selection and subsequent
calibration. It gives no global optimality or test-loss guarantee.

**Cost.** At a parent one histogram per encoded axis suffices for counts,
gradient, curvature and curvature times $B$. Each prefix yields $z_j,c_j,D_j$
in constant time. For $n$ active rows, $p$ encoded axes, $k$ parents and
$K_b$ candidate bins summed over axes, the level scan costs
$O(np+kK_b)$ plus scalar field solves and a linear pass to apply the
winner when the histograms are packed by axis. The
[kernel](../../src/boostpaths/profile_paths/kernel.py) stores a fourth sum
for the after control and pads the histograms to the largest bin count
$K_{\max}$. Including zeroing those arrays gives the implementation bounds
$O(np+kpK_{\max})$ time per level and $O(pK_{\max})$ histogram and candidate
storage, with row and parent workspaces in addition. This avoids materializing
a dense parent matrix per threshold. Fitting the cross-fitted dictionaries
is a separate cost.

**Invariances.** Complementing a predicate with the children exchanged changes
the signs of its column, $z_j,c_j,u_j$ together and preserves the update.
Replacing $B$ by $kB$ for $k\ne0$ and $\rho$ by $k^2\rho$ preserves
gains and fitted increments, with $d$ divided by $k$. With fixed ridge
only sign reversal is guaranteed among such rescalings. Adding a constant
to $B$ leaves the centered couplings unchanged but can change $A$ and $b$.
Fold-specific shifts can change even the couplings. Finally, the
[ensemble](../../src/boostpaths/profile_paths/model.py) can calibrate and
combine different trajectory prefixes on held-out data. The preceding
certificates apply to the stated quadratic decisions, with fixed designs,
derivatives and field assignments, before those later operations.
