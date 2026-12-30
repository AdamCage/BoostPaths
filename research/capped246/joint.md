# Joint stability under reference transfers and recalibration

The [joint solver](../../src/boostpaths/capped_paths/joint.py) computes the least
excess calibration objective needed to lose strict signed top-\(k\) membership
when the reference weights may also change. The [profile wrapper](../../src/boostpaths/capped_paths/robust.py)
constructs the games for a fitted RelayBoost. The target is one input at a
time, with fixed tree structures, stopping time, validation data and reference
pool. The result is a sensitivity calculation, without a probability model
for either perturbation.

## Affine field contrasts

Write \(\theta=(a,c,d,e)\) for the correction. Let \(L\) be the total
uncalibrated tree score excluding the intercept, \(P\) the sum of jumps across
the first two-field decision on each route, and \(T\) the sum of subsequent
jumps. A route without a pair contributes zero to \(P,T\). The logit is

\[
 f_\theta(x)=b+a+(1+c)L(x)+dP(x)+eT(x).
\]

For a fixed object and reference \(z_l\), let
\(F_{li}=(\phi_i(L),\phi_i(P),\phi_i(T))\) be the three single-reference
Shapley values for field \(i\). Each game evaluates its score on the entire
hybrid input. Earlier fields can therefore contribute to the tail game by
changing the route. Repeated occurrences of a field are one player.
Linearity and cancellation of constants give the attribution at weights \(q\)

\[
 \Phi_i(q,\theta)=\sum_l q_l F_{li}^{\top}(1+c,d,e).
\]

The initial distribution \(p\) assigns \(1/m\) to each of the first \(m\)
references and zero to the \(m\) reserves. Freeze the selected set \(S\) of
\(1\le k<D\) fields and their signs \(\sigma_i\) at \((p,\theta_0)\),
where \(D\) is the field count and \(\theta_0\) is the deployed correction.
The implementation sorts decreasing absolute scores stably and assigns a
positive sign to an exact zero. For nonnegative slack \(\epsilon\), require

\[
 \sigma_i\Phi_i(q,\theta)-\eta\Phi_j(q,\theta)-\epsilon>0
 \qquad(i\in S,\ j\notin S,\ \eta\in\{-1,+1\}).
\]

Together these inequalities preserve each selected sign and its separation
from every outsider by more than \(\epsilon\). A boundary tie is a failure.
Internal order among selected fields is unrestricted. For fixed \(q,i,j,\eta\)
let \(v=\sum_l q_l(\sigma_i F_{li}-\eta F_{lj})\) with components
\((v_L,v_P,v_T)\). The left side is affine in the correction with offset
\(v_L-\epsilon\) and normal \((0,v_L,v_P,v_T)\). The intercept can change
in the optimization even though it cancels from the contrast.

## Transfer geometry and the fixed moment

The allowed reference weights obey

\[
 \mathbf 1^\top q=1,\quad 0\le q_l\le 1/m,\quad
 \operatorname{TV}(q,p)=\tfrac12\|q-p\|_1\le r,\qquad 0\le r\le 1/m.
\]

The optional equality is \(q^\top B=p^\top B\), where
\(B_l=f_{\theta_0}(z_l)\) is a **fixed nominal logit**. At the deployed
correction, Shapley efficiency gives
\(\sum_i\Phi_i(q,\theta_0)=f_{\theta_0}(x)-q^\top B\). Holding this mean
fixed isolates redistribution of a given total attribution at deployment.
If the correction changes, the reference logits change as well. In fact,
writing \(L,P,T\) now for their vectors on the references,

\[
 (q-p)^\top f_\theta(z)
 =(q-p)^\top\big[(c-c_0)L+(d-d_0)P+(e-e_0)T\big]
\]

under the nominal equality. This quantity can be nonzero. A requirement
to conserve the mean at every new correction would change the feasible
polytope with \(\theta\) and falls outside this certificate.

**Finite reduction.** The full set of feasible \(q\) is the convex hull of
the initial vector and the full-radius transfers returned by
`transfers(m, r, baseline)`. To see this, the coordinate caps force the
first \(m\) entries to donate and the last \(m\) to receive. Their common
transferred mass \(t=\sum_{l>m}q_l\) is exactly the total variation. For
\(t>0\) write

\[
 q=p+t(-\alpha,\beta),\qquad \alpha,\beta\in\Delta_{m-1}.
\]

When the moment is imposed, \(B_{\rm donors}^\top\alpha
=B_{\rm reserves}^\top\beta\). Every such direction extends to \(t=r\)
because each component of either probability vector is at most one and
\(r\le1/m\). For \(r>0\), interpolation with \(p\) recovers each smaller
transfer. At zero radius, or if no direction meets the moment, only \(p\)
is feasible.

The direction polytope has two simplex equalities and at most one additional
equality. At a vertex at most three coordinates are positive. Otherwise
their constraint columns would have a nontrivial linear dependence, allowing
a small perturbation in both directions while preserving nonnegativity.
Both sides must be nonempty. Without the moment, one donor and one receiver
suffice. With the moment, either a single donor and receiver have equal scores,
or one side is a single point with score \(B_i\) strictly between the scores
\(B_j,B_l\) of two points on the other side. The two masses on that side,
as proportions of \(r\), are

\[
 \frac{B_l-B_i}{B_l-B_j},\qquad
 \frac{B_i-B_j}{B_l-B_j}.
\]

Endpoints collapse to single transfers. Equal scores on the two-point side
give no new vertex. There are at most \(1+m^2+2m\binom m2=1+m^3\)
candidate distributions including the initial one. The implementation uses
integer ratios of the supplied binary64 scores for all equality and ordering
decisions. Mixture weights and downstream calculations are floating point.

The radius restriction matters. For \(m=2\), let both donors have two
attributions \((2.5,0.5)\) and both reserves have \((1,2)\), with a common
nominal reference score. The top-field gap at transferred mass \(t\) is
\(2-3t\). No single donor can place it at zero because its mass is only
\(1/2\). At \(r=3/4\) the feasible weights
\((1/8,1/8,3/8,3/8)\) reverse the ranking. A larger-radius method would
have to account for saturated coordinates.

## Exact objective threshold

Let \(J\) be the summed validation log loss plus the diagonal penalty from
[the calibration certificate](certificate.md), and \(J_*=\min_\theta J(\theta)\).
The joint threshold is

\[
 \inf_{\theta,q}\big\{J(\theta)-J_*:
 q\text{ feasible and some required contrast is nonpositive}\big\}.
\]

For each fixed \(\theta\), each contrast is affine in \(q\). If a feasible
mixture violates one, at least one member of the finite generating set
violates that same contrast at that same correction. The converse follows
by feasibility. Thus the failure region in correction space is exactly a
finite union of closed affine halfspaces. This argument needs no joint
convexity of the expression in \((q,\theta)\).

For \(M\) generated distributions the code sends \(2Mk(D-k)\) affine rows
to `first_boundary`. The least excess over their union is the sharp
threshold. Every smaller excess protects against **all** allowed transfers.
At the threshold some transfer and correction attain failure by coercivity
and finiteness of the union. Taking \(c=-1,\ d=e=0\) removes all field
contributions, so failure is always possible here. An unconstrained optimum
already violating a contrast yields threshold zero.

The returned lower and upper estimates inherit the residual bounds and
floating-point limitations in [certificate.md](certificate.md). The witness
reports a distribution, a correction, two field indices, the outsider sign
and the signed gap after subtracting slack. `contrasts` counts all affine
rows and `solved` counts constrained optimizations remaining after screening.
The nominal correction determines the ranking. The cost origin is the
minimum of \(J\), which can differ slightly from the objective at a numerically
stopped fit. Near ties and overlapping intervals require care.

## Separate robustness need not survive simultaneous changes

The [two-field example](../../tests/test_capped_joint246.py) uses one
reference, one reserve, \(k=1\), zero slack and zero deployed correction.
The component attributions are

| Reference | Field A, \((L,P,T)\) | Field B, \((L,P,T)\) |
|---|---|---|
| Initial | \((2,0,0)\) | \((1,1,0)\) |
| Reserve | \((0,0,0)\) | \((3,1,0)\) |

This is an algebraic example. Both nominal sums equal three, so equal
nominal baselines are consistent with efficiency and preserve every transfer.
Validation has two zero raw logits, one response per class and only the
intercept column nonzero. At minimum cost \(a=e=0\), leaving the excess
\(8c^2+32d^2\). With reserve mass \(t\in[0,1/5]\), the two margins are

\[
 (1-4t)(1+c)-d,\qquad 3(1+c)+d.
\]

Reference change alone leaves at least \(1/5\) of margin. For
\(\alpha=1-4t\), reaching the first boundary costs
\(\alpha^2/[2(\alpha^2/16+1/64)]\), increasing in positive \(\alpha\).
The second costs \(288/37\) for any \(t\). At \(t=0\) the cheaper boundary
therefore costs \(32/5=6.4\). At \(t=1/5\) its cost drops to \(32/29\).
Indeed \(q=(4/5,1/5)\) and \(\theta=(0,-4/29,5/29,0)\) give both fields
the value \(40/29\). Each separate audit would preserve the strict winner
with reference radius \(1/5\) or calibration budget \(1.11\) alone. Their
simultaneous use permits a tie within those budgets.

## Using the local profile

Supply the original validation rows and labels, the objects to explain, and
an even number of references with the active half first.

```python
from boostpaths.capped_paths.robust import profile

p = profile(fitted_relay, X_validation, y_validation, objects, references)
field_values = p.contributions()  # reference, object, field
radii = p.audit(fraction=0.1, fixed=True, k=3, slack=1e-10)
```

The example assumes \(m\le10\) and at least four columns. The implementation
uses individual input columns as players. The wrapper checks calibration
agreement and the compiled logits on validation. This cannot authenticate the
identity of the supplied rows. The lower-level `from_path` checks compiled
agreement without independently solving for the nominal correction. A profile
contains validation labels and should remain local. Per-object witnesses can
differ, so they do not supply a single joint attack on an entire dataset.

The [wrapper tests](../../tests/test_capped_robust246.py) enumerate hybrid
inputs for hand-written trees and re-evaluate the reported witnesses using
compiled logits and field contributions. The [geometry tests](../../tests/test_capped_joint246.py)
compare transfer minima with linear programming. Run both with
`python -m pytest -q tests/test_capped_robust246.py tests/test_capped_joint246.py`.
