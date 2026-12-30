# Local Gaussian scale integration in 211

This note concerns the raw output of [estimate](../../src/boostpaths/scale_paths/kernel.py) for fixed routing, signed negative gradients $g_i$, positive working curvatures $h_i$, power $\kappa>0$, ridge $r>0$ and gate probability $0<\pi<1$. Put $H=\operatorname{diag}(h_i)$. The working likelihood ratio for a raw step $f$ is

$$
L(f)=\exp\{\kappa(g^\top f-f^\top H f/2)\}.
$$

The result applies before rate scaling and clipping. The data-dependent construction of routes and curvature and the use of this quadratic surrogate limit the interpretation of evidence. It is conditional on those choices. It gives no marginal likelihood for the full adaptive logistic model.

## One active address

Let $B$ have one indicator column per occupied child of a fixed address and zero rows outside the parent. Write $a=B^\top h$, $m=\dim a$. Addresses with $m<2$ pass through without a gate or contrast. For $m\ge2$ take any orthonormal basis $U$ of $a^\perp$, with $d=m-1$ columns. A contrast is $BU\theta$. Unoccupied children always receive zero local increment. Set

$$
J=\kappa U^\top\operatorname{diag}(a)U,\qquad
b=\kappa U^\top B^\top g,\qquad
s=\frac{\operatorname{tr}J}{d}
=\frac{\kappa}{d}\left(\sum_j a_j-\frac{\sum_j a_j^3}{\sum_j a_j^2}\right).
$$

The last equality follows by inserting $UU^\top=I-aa^\top/(a^\top a)$ in the trace. In particular, $s$ is invariant under changes of basis. Expanding $\|J-tI\|_F^2$ gives $\|J\|_F^2-2t\operatorname{tr}J+dt^2$, uniquely minimized by $s$. Thus $(r+cs)I$ is the closest scalar precision to $rI+cJ$ in Frobenius norm. This is a geometric property of precision matrices. It provides no optimality claim for predictive risk or approximation in distribution. When there are two occupied children or all masses are equal, $J=sI$. See [related work](related.md) for the comparison with information-based regression priors.

Conditional on an open gate, choose $c$ uniformly in $\{0,1/4,2\}$ and draw $\theta\mid c\sim N(0,\lambda_c^{-1}I)$ with $\lambda_c=r+cs$. Completion of the square in the normalized Gaussian integral gives

$$
M_c=J+\lambda_c I,\qquad
\mu_c=M_c^{-1}b,\qquad
z_c=\tfrac12\left(b^\top\mu_c-\log\det(I+J/\lambda_c)\right).
$$

In child coordinates the solution $v_c=U\mu_c$ equals
$D^{-1}(w-a(a^\top D^{-1}w)/(a^\top D^{-1}a))$, with $D=\lambda_c I+\kappa\operatorname{diag}(a)$ and $w=\kappa B^\top g$. This follows from the linear constraint $a^\top v_c=0$. In the orthonormal basis $[U,a/\|a\|]$, the last diagonal entry of the inverse of $D$ is the reciprocal of the scalar Schur complement. Consequently $\det M_c=\det D\,(a^\top D^{-1}a)/(a^\top a)$. Dividing by $\lambda_c^d$ recovers the determinant correction in [contrast](../../src/boostpaths/subtree_kernel.py).

The integrated likelihood ratio and conditional mean increment are

$$
Z=\tfrac13\sum_c \exp z_c,\qquad
v=\frac{\sum_c \exp(z_c)v_c}{\sum_c \exp z_c}.
$$

The divisor three affects gate probabilities even though it cancels in $v$. With zero projected score every $v_c$ vanishes and $Z<1$ for an active address.

## Joint integration over the table

Distinct blocks $BU$ are orthogonal under $H$. Siblings have disjoint support, and an ancestor contrast is constant throughout each descendant's support while the descendant contrast has zero weighted sum. The constant intercept is likewise orthogonal to every block. Independent Gaussian priors conditional on gates and scales therefore give a product of the above integrals. The common intercept has prior precision $r$ and mean $\kappa\sum_i g_i/(r+\kappa\sum_i h_i)$ after the update. The returned log evidence omits its common factor.

Let $F_j$ denote the subtree integral and $C_j$ the product of child integrals, with empty product one. A transparent address gives $F_j=C_j$. In nested mode a closed gate suppresses descendants, hence $F_j=1-\pi+\pi Z_j C_j$. Conditional on reaching $j$, the posterior opening probability is $\pi Z_j C_j/F_j$. Multiplying those probabilities along the path gives unconditional inclusion. In independent mode $F_j=(1-\pi+\pi Z_j)C_j$ and inclusion is $\pi Z_j/(1-\pi+\pi Z_j)$. Transparent addresses report reach probability. Summing inclusion-weighted mean increments along each route plus the common intercept yields the expected step $\bar f$.

Two checks follow. First, $h^\top\bar f$ equals the intercept mean times total mass. Second, $g^\top\bar f\ge\bar f^\top H\bar f$. For each fixed gate and scale assignment the ridge normal equations give the inequality for its conditional mean, since the omitted penalty is nonnegative. Average and use convexity of the quadratic form. Neither property controls unobserved inputs.

[Independent tests](../../tests/test_scale211.py) enumerate assignments, including hidden gates under pruned ancestors. They use singular vectors of child masses and one joint dense Gaussian solve per configuration. They check evidence, conditional integration, inclusion and predictions on every address, including empty cells, against the production recursion.
