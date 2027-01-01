# Why a smaller explanation penalty can leave every field ranking unchanged

This note interprets [the scale diagnostic](diagnostics.md). Its conclusions apply to one fitted direction before averaging the two validation fits.

## A ray of identical field rankings

Write the nonnegative weight vector as $w=t u$ with $t>0$ and $\sum_j u_j=1$. Fix $u$. Up to a constant the logit becomes $t$ times the same function of the input. All raw-logit Shapley values and all signed margins scale by $t$. The signed order and the proportion of fields needed for 90% of absolute attribution mass are invariant, ignoring numerical tolerances. The extra constraint of preserving the reference logit is invariant too. The constant cancels and the equality can be divided by $t$. Relative restoration error is unchanged when its denominator is nonzero and the same fields are selected.

The training penalty in [equation 7](theory.md) uses scales fixed **before** fitting. Put $D_i=m_i(u)/s_i$ for the normalized signed margin, let $T$ denote mean squared normalized tail at $u$, and put $\xi=0.15/\sqrt k$. Apart from the global coefficient, the explanation penalty as a function of $t$ is

$$
P(t)=Tt^2+\frac6M\sum_i[\xi-tD_i]_+^2 .
$$

This convex function has derivative

$$
P'(t)=2Tt-\frac{12}{M}\sum_i D_i[\xi-tD_i]_+ .
$$

At zero the right derivative is $-12\xi\,\mathrm{mean}(D_i)$. A nonpositive mean margin makes the zero scale optimal for this penalty alone. Positive mean margin and $T>0$ give a unique positive optimum. On an interval with active set $A=\{i:tD_i<\xi\}$ the stationary candidate is

$$
t_A=\frac{6\xi\sum_{i\in A}D_i}{MT+6\sum_{i\in A}D_i^2}.
$$

It is valid if the denominator is positive and the candidate lies in that interval or at its endpoints. This calculation concerns only the explanation part. The fitted objective includes log loss and the individual and total-weight penalties.

**Example.** Assume two fields, top one and identical per-reference contributions $(1,1/2)$ at $u$ equal to the full budget. The target scale is $\sqrt{5}/2$, so $T=1/5$ and $D=1/\sqrt5$. For all $t\ge0.15\sqrt5$ the hinge vanishes. Reducing $t$ from 1 to 0.5 cuts the penalty from 0.20 to 0.05. The signed list is unchanged, stable under every transfer, and still needs both fields to cover 90% of the mass.

## Why normalization changes optimization

Normalizing away scale makes these comparisons easier to interpret, but a degree-zero function generally loses convexity. A finite, convex, degree-zero function $f$ on the open positive orthant must be constant. For any two positive vectors $x,y$ and $0<a<1$, convexity and homogeneity give

$$
f(x+y)=f\big(a(x/a)+(1-a)(y/(1-a))\big)\le a f(x)+(1-a)f(y).
$$

Taking both endpoint limits gives $f(x+y)\le\min(f(x),f(y))$. For any $x,y$, choose $c>0$ large enough that $cx-y$ is strictly positive. Applying the inequality to $y$ and $cx-y$ gives $f(x)=f(cx)\le f(y)$. Exchanging $x,y$ proves the claim. Only positive inputs are needed in this argument.

A convex alternative is to fix $\sum_jw_j=1$ during shape estimation. The penalty then operates on a simplex that contains a single representative of each positive ray. Subsequently calibrating a strictly positive common slope and free shift preserves raw-logit field rankings of that **fixed** model. Performing separate slope adjustments on two models before averaging need not preserve their combined ranking. Neither the simplex variant nor that subsequent calibration is a reported competitor in 260.
