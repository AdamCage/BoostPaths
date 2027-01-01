# Sequential gain with overlapping fields

An axis derived from two fields incurs a penalty on both. Its jump is a single decision, so optimizing a separate jump for each field would change the problem. We show that the sharp [single-field guarantee](../offset256/constant.md) survives this coupling. The proof constructs a separate list for each field **after** the sequential decisions and uses independent optimization only to bound the joint comparator.

## 1. The frozen problem

Fix a finite ordered list of offers $j$ and $p$ original fields. An offer fixes a threshold, its eligible tree parents, their centered gradient coefficients $z_{jk}\in\mathbb R$ and their regularized curvatures $d_{jk}>0$ in the notation of [256](../offset256/theory.md). Let

$$
a_j^2=\sum_k z_{jk}^2/d_{jk},\qquad r_j^2=\sum_k d_{jk}\beta_{jk}^2 .
$$

Here $\beta_{jk}$ is the jump before the learning rate. At fixed magnitude $r_j$, Cauchy–Schwarz gives the best jumps $\beta_{jk}=(r_j/a_j)z_{jk}/d_{jk}$ when $a_j>0$. A zero offer takes zero jump.

An encoded axis has a set $P_j$ of one or two distinct source fields. In 257 each receives weight $w_{ij}=1/|P_j|$ on that set and zero elsewhere. The proofs below allow any fixed $w_{ij}\geq0$ with $\sum_i w_{ij}=1$. Set $\tau>0$ and initialize every root at $h>0$. For roots $u_i$ just before offer $j$, the sequential rule chooses $r\geq0$ to maximize

$$
2a_jr-r^2-2\tau\sum_i(\sqrt{u_i^2+w_{ij}r^2}-u_i).
$$

Writing $v_{ij}=\sqrt{u_i^2+w_{ij}r_j^2}$ for the updated roots gives the stationarity equation

$$
a_j=r_j\left(1+\tau\sum_i w_{ij}/v_{ij}\right). \tag{1}
$$

The right side increases with derivative $1+\tau\sum_i w_{ij}u_i^2/v_{ij}^3$. Thus the solution is unique and lies between $a_jh/(h+\tau)$ and $a_j$. The score is at least $a_j^2h/(h+\tau)$ by using $\sqrt{u_i^2+w_{ij}r^2}-u_i\leq w_{ij}r^2/(2h)$. These local bounds hold regardless of overlap.

The increments telescope. For the sequential vector $r$, let $S=F(r)$, and for retrospective joint fitting let $J=\max_{t\geq0}F(t)$, where

$$
F(t)=\sum_j(2a_jt_j-t_j^2)
-2\tau\sum_i\left(\sqrt{h^2+\sum_j w_{ij}t_j^2}-h\right).
$$

Both use **exactly the same offers and order**. The comparator can refit all magnitudes. It cannot change a feature, a weight, a threshold, a derivative or a parent. The result concerns a frozen quadratic surrogate. It gives no guarantee on a rerun of tree search, training loss, test performance or attribution stability.

## 2. Field copies and the sharp ratio

**Theorem.** For $h=2\tau$, every such list satisfies $S\geq\gamma J$, where

$$
0.9903472644261834100<\gamma<0.9903472644261834101.
$$

The constant is optimal even for pairs only, including lists whose distinct pairs form a connected cycle. No independence of fields or offers is required.

**Proof.** Construct one virtual coordinate per incidence $w_{ij}>0$, with magnitude and input

$$
b_{ij}^*=\sqrt{w_{ij}}r_j,\qquad
c_{ij}=b_{ij}^*(1+\tau/v_{ij}).
$$

In the single-field problem on the sequence $(c_{ij})_j$, the sequential magnitudes are exactly $b_{ij}^*$. This follows by induction from single-field stationarity and the common root update. Equation (1) gives $\sum_i\sqrt{w_{ij}}c_{ij}=a_j$. In general $c_{ij}$ differs from $\sqrt{w_{ij}}a_j$ because the roots differ.

Let $\widetilde F$ sum the independent single-field objectives on these virtual lists, with variables $b_{ij}$. On the tied subspace $b_{ij}=\sqrt{w_{ij}}t_j$, the preceding identity recovers the linear term in $F$, and normalization recovers its quadratic term. The field penalties coincide directly. Consequently, writing $S_i,J_i$ for the individual sequential and joint scores,

$$
S=\sum_i S_i,\qquad J\leq\sum_i J_i,\qquad
S\geq\gamma\sum_i J_i\geq\gamma J.
$$

The third relation uses the [single-field result](../offset256/constant.md) for each virtual list. Its [rational certificate](../offset256/constant.py) fixes the numerical interval for $\gamma$. The virtual inputs stay fixed when the comparator changes $t$. Equality of objectives on the entire tied subspace is essential for the argument.

**A stronger certificate for a particular list.** Let $\widehat b$ maximize $\widetilde F$ and let $D$ be its distance to the tied subspace. The penalty is convex and the negative squared norm contributes an exact quadratic remainder. Since the maximizing coordinates satisfy stationarity even for zero inputs,

$$
J\leq\sum_i J_i-D^2,\qquad
D^2=\sum_j\left[\sum_i\widehat b_{ij}^2-
\left(\sum_i\sqrt{w_{ij}}\widehat b_{ij}\right)^2\right].
$$

Indeed the loss from $\widehat b$ to any feasible copy vector is at least their squared distance. The projection formula uses the unit vector $(\sqrt{w_{ij}})_i$ for each offer. This also yields $S\geq\gamma(J+D^2)$ at $h=2\tau$.

## 3. Sharp bounds at fixed total gain

The following statements hold for any $h>0$. Write $M=\sum_j a_j^2$ and let $V_h(a)$ denote the single-field score from an initial root $h$ on one offer $a$. Use the [single-field envelope](../offset256/theory.md)

$$
E=C\circ B^{-1},\qquad B(x)=x^2-h^2+4\tau(x-h)+2\tau^2\log(x/h),
\qquad C(x)=x^2-h^2+2\tau(x-h),\quad x\geq h.
$$

If $w_{ij}\leq1/m$ for an integer $1\leq m\leq p$, then

$$
pE(M/p)\ \leq\ S\ \leq\ J\ \leq\ m V_h(\sqrt{M/m}). \tag{2}
$$

Use $m=1$ for mixed offers and $m=2$ for pairs only. To prove the lower bound, let $M_i=\sum_j c_{ij}^2$. The total virtual mass exceeds the input mass by an explicit variance,

$$
\sum_i M_i=M+\Delta,\qquad
\Delta=\tau^2\sum_j r_j^2
\left(\sum_i w_{ij}/v_{ij}^2-\left(\sum_i w_{ij}/v_{ij}\right)^2\right)\geq0 .
$$

This follows by squaring (1) and subtracting from the virtual sum of squares. Since $E'(B(x))=x/(x+\tau)$, the function $E$ is increasing and convex. Thus $S\geq\sum_i E(M_i)\geq pE((M+\Delta)/p)$, strengthening (2).

For the upper bound put $T=\sum_j t_j^2$ and $e_i=\sum_jw_{ij}t_j^2$. Then $\sum_i e_i=T$ and $e_i\leq T/m$. The concave function $f(e)=\sqrt{h^2+e}-h$ lies above the chord from zero to $T/m$, giving $\sum_i f(e_i)\geq m f(T/m)$. Cauchy–Schwarz bounds the linear term by $2\sqrt{MT}$. Optimizing in $\sqrt{T/m}$ proves the upper bound, attained by one offer with exactly $m$ equal weights.

## 4. Sharpness with genuine overlap

Two fields tied in every offer simply divide the mass equally between identical copies. More generally, fix a block of $q$ offers balanced so that $\sum_{j=1}^q w_{ij}=q/p$ for every field. For $p\geq3$ the $p$ consecutive pairs of a cycle, including the closing edge, give this balance with overlapping supports. Repeat the block $k$ times with equal raw gains $\delta=M/(kq)$. The joint optimum has uniform magnitudes. Indeed the final roots for equal magnitudes coincide by balance, so the common stationarity equation solves all coordinates of the strictly concave objective. It gives

$$
J=p V_h(\sqrt{M/p}).
$$

We show $S\to pE(M/p)$ as $k\to\infty$ at fixed $M,p,q$. Write $e_i$ for the current root squared minus $h^2$. By (1), $r_j^2/\delta$ equals

$$
f_j(e)=\left(1+\tau\sum_i w_{ij}(h^2+e_i)^{-1/2}\right)^{-2}
$$

evaluated **after** the update. Each $f_j$ is Lipschitz in the maximum norm with constant $L=\tau/h^3$, by summing absolute partial derivatives. On a constant vector all $f_j$ agree. Let $d$ be the spread of the $e_i$ at the start of one block. Throughout the block each coordinate changes by at most $q\delta$. Comparing with the constant vector at the starting minimum shows that every $f_j$ differs from one common value by at most $L(d+q\delta)$. By balance, the next spread is at most

$$
d+2(q/p)\delta L(d+q\delta).
$$

Starting at zero and iterating, the spread at block boundaries is bounded by $q\delta(\exp(2LM/p)-1)$. The spread within blocks also tends uniformly to zero. Consequently $c_{ij}^2=w_{ij}\delta(1+o(1))$ uniformly by (1), so $M_i\to M/p$.

Each root advances by at most $\delta/(2h)$. As in the [single-field proof](../offset256/theory.md), the virtual mass and score sums for field $i$ converge to the integrals of $B'$ and $C'$ up to its final root. The mesh vanishes and all roots remain in $[h,\sqrt{h^2+M}]$. Therefore $S_i\to E(M/p)$. This proves sharpness of the lower bound in (2) for the cycle. At $h=2\tau$ choose $M/(p\tau^2)$ equal to the [minimizing normalized mass](../offset256/constant.md), approximately $54.60598757$. The ratio then tends to $\gamma$, proving the claimed optimality even under connected overlap.

[Numerical checks](proof.py) test the copy construction, the joint optimization bounds and the cycle limit.
