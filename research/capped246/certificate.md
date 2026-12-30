# Stability of one strict contrast under RelayBoost recalibration

The [implementation](../../src/boostpaths/capped_paths/certificate.py) takes the
same raw validation logits, binary responses and fixed design as
[the calibrator](../../src/boostpaths/capped_paths/model.py). It optimizes no
trees. The [numerical checks](../../tests/test_capped_certificate246.py) use
synthetic inputs. This is a deterministic statement about a fitted path and a
specified objective, without a sampling model or a claim of statistical coverage.

## What the boundary measures

Write \(r_i\) for the frozen raw score, \(X_i\) for a design row and
\(D=\operatorname{diag}(16,16,64,64)\), restricted to the first two coordinates
for global calibration. Let \(s_i=1-2y_i\) and

\[
 J(\theta)=\sum_i \log(1+\exp(s_i(r_i+X_i\theta)))
             +\tfrac12\theta^\top D\theta .
\]

The loss is **summed**, including the regularizer once. For the strict statement
\(d(\theta)=b+n^\top\theta>0\), define

\[
 \Delta=\inf_{d(\theta)\le0}J(\theta)-J(\theta_*),
 \qquad \theta_*=\arg\min_\theta J(\theta).
\]

Every correction with excess objective strictly less than \(\Delta\) preserves
the statement. If the boundary is finite, some correction costing exactly
\(\Delta\) violates it. Indeed the objective is coercive and strictly convex,
and every nonempty closed halfspace has a unique minimizer. An already lost
contrast or a tie costs zero. For \(n=0,\ b>0\) failure is impossible and the
cost is infinite. Otherwise, when \(d(\theta_*)>0\), the constrained minimum
is on the hyperplane. Any point strictly past it can be improved by moving
towards \(\theta_*\) until equality. The sharp quantity here is the exact
optimization target. The algorithm brackets it to numerical precision.

### Example with a fixed reference game

For any one grouped field let \(p,f,t\) be its unadjusted single-reference
Shapley values for the path increments before, on and after the first two-field
decision, respectively. All three are computed with identical routes, groups,
object and reference. With \(a=p+f+t\), linearity gives

\[
 \phi(\theta)=a+(0,a,f,t)^\top\theta .
\]

The bias cancels in every marginal contribution. It remains free in the
calibration optimization. The formula also holds with the same fixed average
over references. Global calibration drops the final two coordinates.

For a selected set \(S\) of three fields with specified signs \(\sigma_i\),
use all contrasts \(\sigma_i\phi_i-\eta\phi_j\) for \(i\in S,\ j\notin S\)
and \(\eta\in\{-1,+1\}\). Strict positivity is equivalent to strict signed
membership when there is at least one outside field. If there are no outsiders,
use the individual sign tests \(\sigma_i\phi_i>0\). This specification imposes
no ranking within the selected set. The failure region is the union of the
closed halfspaces, so its cost is exactly the smallest of their costs.

## Whitening and sharp dependence on the margin

Put \(w=D^{1/2}\theta\), \(A_i=s_i X_i D^{-1/2}\),
\(z_i(w)=s_i r_i+A_iw\) and \(F(w)=J(D^{-1/2}w)\).
Normalize a nonzero normal by \(q=\|D^{-1/2}n\|_2\), with
\(u=D^{-1/2}n/q,\ c=b/q\). Failure means \(h(w)=c+u^\top w\le0\).
Positive rescaling of the original contrast leaves the problem unchanged.
Writing \(\sigma\) for the logistic function gives

\[
 g(w)=w+A^\top\sigma(z(w)),\qquad
 I\preceq K(w)=I+A^\top\operatorname{diag}
    \big[\sigma(z_i(w))\sigma(-z_i(w))\big]A
 \preceq M=I+\tfrac14 A^\top A.
\]

One can quantify how the cost grows when the same normalized boundary is
moved away from the free minimum \(w_*\). Let \(V(d)\) denote the minimum
excess for \(u^\top(w-w_*)\le-d\), \(d>0\). The constrained optimum \(w_d\)
and multiplier \(\mu_d>0\) obey

\[
 g(w_d)+\mu_d u=0,\qquad u^\top(w_d-w_*)=-d .
\]

The bordered derivative matrix is nonsingular since \(K\succ0\) and \(u\ne0\).
Differentiation gives \(K w_d'=-\mu_d' u,\ u^\top w_d'=-1\), hence

\[
 V'(d)=\mu_d,\qquad
 V''(d)=\frac{1}{u^\top K(w_d)^{-1}u}.
\]

The equality system extends smoothly to \(d=0\) with \(w_0=w_*,\ \mu_0=0\).
Integrating twice yields the global comparison

\[
 \frac{d^2}{2}\ \le\ V(d)\ \le\ \frac{d^2}{2u^\top M^{-1}u}.
\]

For small positive \(d\) the leading term is
\(d^2/(2u^\top K(w_*)^{-1}u)\). Equal normalized margins can have substantially
different failure costs. The Hessian at the free optimum alone gives a local
approximation. The full nonlinear solve also handles margins far from a tie.

## Bounds from feasible points and gradient residuals

Let \(v\) be an approximate free optimum and \(E=\|g(v)\|\). Unit strong
convexity implies \(F(v)-E^2/2\le F(w_*)\le F(v)\) and
\(\|v-w_*\|\le E\). The first inequality minimizes the tangent quadratic
minorant over all displacements. The second follows from strong monotonicity
of the gradient. Thus \(h(v)\le-E\) certifies an already failed contrast.
A feasible \(v\) closer to a tie gives the enclosure \([0,E^2/2]\).

For any point \(w\) and any \(\mu\ge0\), the constrained minimum is at least
the unconstrained minimum of \(F+\mu h\). Applying the same minorant to this
function yields the lower endpoint below. If \(w\) is feasible it also supplies
the upper endpoint.

\[
 \max\{0,\ F(w)-F(v)+\mu h(w)-\tfrac12\|g(w)+\mu u\|^2\}
 \ \le\ \Delta\ \le\ F(w)-F(v)+\tfrac12 E^2 .
\]

The best multiplier in this bound is \([h(w)-u^\top g(w)]_+\). At exact
equality with the correct multiplier sign the residual is just the tangent
gradient. Keeping the positive part protects the lower bound even when a
numerically ambiguous free solution lies on the wrong side of a tie. At the
two exact minimizers the endpoints coincide.

The solver starts from the projection of \(v\) onto the hyperplane in metric
\(K(v)\). Damped Newton updates use an orthonormal basis of the nullspace of
\(u^\top\), with one or three free coordinates. A final correction on the
largest component of \(u\) restores feasibility. The residual is evaluated
again at the actual witness.

## Screening many contrasts

The free solve is shared. Using \(w=v\) in the lower bound, even if it is
infeasible, gives a global screening value

\[
 B_i=\tfrac12\max\{0,\ [h_i(v)-u_i^\top g(v)]_+^2-E^2\}.
\]

Visit candidates in increasing order of \(B_i\). Once an upper bound \(U\)
has been obtained, any \(B_i>U\) excludes a cheaper witness.

A second screen uses the curvature inside a ball. A point satisfying
\(F(w)-F(w_*)\le U\) necessarily has
\(F(w)-F(v)\le U\). With \(r=\|w-v\|\), strong convexity gives
\(r^2/2-Er\le U\), so \(r\le R=E+\sqrt{E^2+2U}\).
Throughout the ball, including every segment from its center, the Hessian
dominates

\[
 K_R=I+A^\top\operatorname{diag}[\sigma(s_j')\sigma(-s_j')]A,\qquad
 s_j'=|z_j(v)|+\|A_j\|R .
\]

This follows from the even logistic curvature decreasing with absolute logit.
For a point in the ball violating contrast \(i\), Taylor's formula and
Cauchy–Schwarz in the \(K_R\) metric now give

\[
 F(w)-F(w_*)\ \ge\
 \frac{[h_i(v)]_+^2}{2u_i^\top K_R^{-1}u_i}-ER .
\]

If this exceeds the incumbent, no cheaper failure of that contrast exists.
The implementation builds the metric once, after the first witness. A later
smaller incumbent is still valid for this screen because the original ball
contains every point competitive with it. The local expression only eliminates
competitors. It need not bound their optima outside the ball. For a computed
solution \(a\) to \(K_R a=u_i\), the denominator uses
\(u_i^\top K_R^{-1}u_i\le u_i^\top a+\|u_i-K_Ra\|\), since \(K_R\succeq I\).

The smallest lower endpoint of the solved candidates remains valid for the
whole family. Every skipped candidate costs at least the incumbent at the
time of skipping, hence at least the final upper endpoint. The returned
index identifies a feasible upper witness. Near equal minima it need not
identify a unique exact minimizer. For \(m\) contrasts and \(k\) coefficients,
screening takes \(O(m\log m+mk^2)\) work plus a common \(k\)-column curvature
calculation. A Newton step on \(N\) rows costs \(O(Nk^2+k^3)\). In the worst
case every contrast requires a solve.

## Interface, numerical precision and limits

Use the functions in [certificate.py](../../src/boostpaths/capped_paths/certificate.py).
The scalar call takes a scalar offset and a length-\(k\) normal. The batch call
takes a nonempty length-\(m\) vector and an \(m\times k\) matrix.

```python
from boostpaths.capped_paths.certificate import boundary, first_boundary

one = boundary(raw, y, x, offset, normal)
many = first_boundary(raw, y, x, offsets, normals)
print(many.lower, many.upper, many.index, many.solved)
```

Both results contain the free solution estimate `optimum` and a failing
`witness` in original coefficient units. The zero-based `index` and witness
are both `None` if every contrast is a positive constant, in which case both
endpoints are infinite. `solved` excludes the free solve and counts only
constrained optimizations. An exact tie violates strict positivity.

The derivation holds in real arithmetic. The implementation uses binary64.
With unit roundoff scale \(\epsilon=\texttt{finfo(float).eps}\), the projected
gradient tolerance is \(10^{-10}+64\epsilon(1+\|w\|+\||A|^\top\mathbf1\|)\).
Newton uses at most 100 steps and 60 halvings per step, with Armijo coefficient
\(10^{-4}\) and slack \(16\epsilon\max(1,F)\). The last coordinate correction
includes a feasibility allowance of \(16\epsilon(|c|+|u|^\top|w|)\).
Screening and residual estimates include floating-point allowances. Small
changes in a signed logit use
\(\log(1+\sigma(z)\operatorname{expm1}(\delta))\) for the softplus difference
when \(|\delta|\le 1/2\). This avoids subtracting two large summed losses.
No directed rounding is used. These allowances are numerical safeguards,
without a rigorous floating-point enclosure guarantee. Treat near-zero
intervals and overlapping competitors as unresolved at their reported scale.
Extremely ill-conditioned or out-of-range problems may raise arithmetic errors.

The returned free solution is recomputed from the objective. It can differ
slightly from a stored correction stopped at another tolerance. This certificate
does not cover a change of training sample, path, stopping time, reference
distribution, input or feature grouping. An objective tolerance is not a
probability of a ranking error or a guarantee on test loss.

Run the standalone synthetic tests in the project environment with
`python -m pytest -q tests/test_capped_certificate246.py`. They include exact
quadratic costs, a high-precision balanced logistic example, independent
primal-dual equations in original units and a comparison against every
signed top-three halfspace.
