# SieveBoost · simultaneous bounds for a categorical logit correction

The question is whether a weighted combination of proposed corrections lowers
expected log loss on the **fixed scoring inputs**. A pair of categories can
have little support, and a single repeated profile can dominate the data.
We allow arbitrary dependence within each group of scoring rows. The
correction coefficients may use all scoring labels jointly.

The [implementation](../../src/boostpaths/sieve_paths/bounds.py) combines a
range bound with a betting bound. The latter uses the product in
[Mineiro (2022), Definition 1, equation (1)](https://arxiv.org/pdf/2210.11133#page=2).
For background on betting and mixtures see
[Waudby-Smith and Ramdas (2024)](https://doi.org/10.1093/jrsssb/qkad009).
The linear dependence of log-loss differences on labels also underlies the
single-direction selection in [study 075, section 3](../step075/manuscript.md).
Here the comparison uses exact log loss, group totals and simultaneous
optimization of a whole vector of coefficients.

## One scoring block

Condition on a construction sample, the scoring features, the split, and any
randomness used to construct the dictionary. Write $E$ for expectation given
this information. The scoring labels $Y_i\in\{0,1\}$ have means $p_i=E Y_i$.
The vectors of labels in different groups $g$ are conditionally independent.
Distributions and group sizes can differ. The baseline logits $f_i$, the
$m$ columns $d_{ij}$ of a matrix $D$ and weights $w_i\ge 0$ are fixed under
this conditioning. A column can have either sign in each row. For example,
it can be the change from a prediction based on two separate categorical
fields to one using their joint cell, estimated on the construction sample.

Use $A(z)=\log(1+\exp z)$ and $\ell(y,z)=A(z)-yz$. For $\beta\ge0$ define

$$
\widehat G(\beta)=\sum_i w_i
  \big[\ell(Y_i,f_i)-\ell(Y_i,f_i+(D\beta)_i)\big],
\qquad
G(\beta)=\widehat G(\beta)\big|_{Y_i\gets p_i}.
$$

For fixed $\beta$, $G(\beta)=E\widehat G(\beta)$. For a selected vector we
evaluate this same function at that vector. Equivalently, resample labels
from their conditional law while holding the selected predictor fixed.

**Theorem.** For $0<\alpha<1$, construct charges $c_j$ as below. With
conditional probability at least $1-\alpha$,

$$
G(\beta)\ \ge\ B(\beta)=\widehat G(\beta)-\sum_j c_j\beta_j
\qquad\text{for every }\beta\in[0,\infty)^m. \tag{1}
$$

No independence between directions is required. In particular, any
data-dependent choice with $B(\beta)\ge0$ has nonnegative conditional gain
on this event. At zero the two sides are equal.

### Reduction to one scalar per direction

Suppress the column index. Put $x_+=\max(x,0)$ and define

$$
U_g=\sum_{i\in g}w_i\{(d_i)_+Y_i+(-d_i)_+(1-Y_i)\},
\quad R_g=\sum_{i\in g}w_i|d_i|,
\quad U=\sum_g U_g,\quad \mu=EU,\quad r=\sqrt{\sum_g R_g^2}.
$$

Thus $0\le U_g\le R_g$. A negative direction uses the complementary
label. The shift by $\sum_i w_i(-d_i)_+$ cancels upon centering. Restoring
the indices gives the exact identity

$$
\widehat G(\beta)-G(\beta)
=\sum_j\beta_j\sum_i w_i d_{ij}(Y_i-p_i)
=\sum_j\beta_j(U_j-\mu_j). \tag{2}
$$

The code uses sums and unit row weights. For arbitrary fixed weights,
pass $w_i d_{ij}$ to the charge calculation and use the original $D$ with
weighted losses in the optimization. A repeated row of multiplicity $k$
can carry weight $k$ when its copies have the same label. If copies have
different labels, retain all of them in one group. Duplicating every row
$k$ times within its group multiplies all charges and gains by $k$.

### Two bounds on the same error

For $m>0$ put $K=\log(2m/\alpha)$. Zero directions with $r=0$ incur zero
charge. For every other column the range charge is
$c_H=r\sqrt{K/2}$. By [Hoeffding's inequality, Theorem 2](https://doi.org/10.1080/01621459.1963.10500830)
on independent group totals, $\Pr(U-\mu>c_H)\le e^{-K}$.

For the second bound calculate $\nu_g$ by replacing every $Y_i$ in $U_g$
with $\sigma(f_i)=1/(1+\exp(-f_i))$. These are forecasts. Their accuracy is
unrestricted. Take nine positive rates and their corresponding centers

$$
\Lambda=\left\{2^k\sqrt{8K}/r\ :\ k=-3,\ldots,5\right\},
\qquad q_{g\lambda}=\min(\nu_g,0.9/\lambda).
$$

For each fixed rate form

$$
e_\lambda(\mu)=
\exp\left[\lambda\left(\sum_g q_{g\lambda}-\mu\right)\right]
\prod_g\left[1+\lambda(U_g-q_{g\lambda})\right].
$$

Each bracket is at least $0.1$, even for rates larger than one. By
independence, its product has expectation equal to the product with
$U_g$ replaced by $E U_g$. Applying $1+x\le\exp(x)$ to each factor gives
$E e_\lambda(\mu)\le1$. This fixed-block proof allows the group means to
vary arbitrarily. The arithmetic mean of the nine statistics still has
expectation at most one. By Markov's inequality its probability of reaching
$\exp K$ is at most $e^{-K}$.

For inversion put $t_{g\lambda}=\lambda(U_g-q_{g\lambda})$ and
$P_\lambda=\sum_g[t_{g\lambda}-\log(1+t_{g\lambda})]\ge0$. Then
$\log e_\lambda(\mu)=\lambda(U-\mu)-P_\lambda$. Solve for $c_*$ in

$$
\frac1{9}\sum_{\lambda\in\Lambda}
\exp(\lambda c_*-P_\lambda)=\exp K. \tag{3}
$$

The left side increases strictly from at most one at zero to infinity.
The unique root is positive. Take $c_B=\min(U,c_*)$ since $\mu\ge0$.
The event $U-\mu>c_B$ requires the mixture to exceed $\exp K$.

Finally let $c_j=\min(c_H,c_B)$ in each column. A union bound over the
two methods and all $m$ columns costs at most $2m e^{-K}=\alpha$.
Equation (2) and nonnegative coefficients prove (1). An empty dictionary
has only the zero correction. To allow both signs one can include both
$d$ and $-d$ in the original dictionary, charging each as a separate
column.

### Why the betting charge can be small

One term reaching $9\exp K$ suffices in (3). For $t\ge-0.9$,

$$
t-\log(1+t)=t^2\int_0^1\frac{u}{1+tu}\,du
\le \kappa t^2,\qquad
\kappa=\frac{-0.9-\log(0.1)}{0.9^2}.
$$

Consequently

$$
c_B\le\min_{\lambda\in\Lambda}
\left\{\frac{K+\log 9}{\lambda}
 +\kappa\lambda\sum_g(U_g-q_{g\lambda})^2\right\}.
$$

This depends on realized squared group errors, whereas the range charge
uses only possible widths. The implementation uses (3) directly. It
normalizes columns by $r$, takes logarithms and bisects 56 times, starting
from the upper bracket $\min_\lambda(K+\log 9+P_\lambda)/\lambda$ in
original units. The proof uses real arithmetic.

For example, consider 2,000 rows, the first 30 positive, $f_i=-6$,
$d_i=1$, $m=1$ and $\alpha=0.05$. The observed gain at $\beta=1$ is
21.521. With independent rows $c_H=60.736$, $c_B=14.635$, and (1) gives
6.885. With consecutive groups of ten, $c_B=27.975$ and the derivative
of $B$ at zero is negative. The same labels then lead to a zero correction.

## Two scoring halves

The [calibration code](../../src/boostpaths/sieve_paths/gate.py) screens
pairs by recurrence across distinct groups using features alone. It splits
whole groups into two halves. Each half fits an additive categorical logit
and proposes two directions per pair for the opposite half. One uses
residuals within a specific cell and the other pools residuals in buckets
of recurrence counts. Both are fixed before scoring on that opposite half.

Apply (1) in each direction, conditioning on its own construction half.
Integrating out that half and taking a union bound gives simultaneous
coverage at least $1-\alpha_1-\alpha_2$. The two scoring events can depend
on each other. Align the columns by field pair and type of correction.
Add the two observed gains and add the two charge vectors, taking the
minimum of the charges **within each half** before summing. Then (1) holds
for the **sum of the two fixed-design gains** and any common $\beta\ge0$,
including an optimizer fit using both halves. Each gain uses the baseline
and directions from its own construction half. The default total error
budget is 0.1. At 0.05 per call the bound is 90% for this one split,
under the stated assumptions.

## Joint optimization and coordinate removal

Use the stacked baseline and direction matrix and the summed charges.

On the box $[0,1]^m$, $B$ is concave. Its gradient at zero is
$D^\top(w\odot(Y-\sigma(f)))-c$. Zero is optimal exactly when every
component is nonpositive. Otherwise some sufficiently small positive move
improves the bound. If a numerical solver stops at $b$ with gradient
$h=\nabla B(b)$, concavity gives

$$
\max_{\beta\in[0,1]^m} B(\beta)-B(b)
\ \le\ \max_{\beta\in[0,1]^m}h^\top(\beta-b)
=\sum_j[(h_j)_+(1-b_j)+(-h_j)_+ b_j]=:\Delta.
$$

The equality follows by moving each coordinate to one or zero according
to the sign of its derivative. The code minimizes $-B$, thresholds
coefficients below $10^{-9}$ to zero, recomputes value and gradient,
and falls back to zero if the returned vector fails to improve $B$.
Checking $B(b)\ge0$ suffices for the comparison with the baseline.

**Removal guarantee.** On the same event, for every $0\le b'\le b$
coordinatewise,

$$
G(b)-G(b')\ \ge\ B(b)-B(b')\ \ge\ -\Delta. \tag{4}
$$

Indeed, (2) makes $G-B$ linear in $\beta$ with coefficients
$c_j-(U_j-\mu_j)$, summed over the halves. They are all nonnegative
on the simultaneous event. This proves the first inequality directly.
Subtracting two lower bounds from (1) alone would be insufficient.
The second inequality follows from the optimization gap.

For deletion of coordinate $j$ the recorded margin is
$\widehat G(b)-\widehat G(b-b_j e_j)-c_j b_j$ with $e_j$ the unit
vector. It gives the middle difference in (4). Deleting both columns
of a pair, or any subset of selected columns, costs the same single
gap bound when all remaining coefficients are held fixed. This permits
an individual column to perform poorly in isolation. Reoptimizing the
other coefficients can increase some of them and falls outside (4).
The **loose** ablation sets charges to zero, so its gap measures
optimization of observed gain only.

## Scope of the guarantee

* Group assignments, splits and dictionaries must preserve the conditional
  independence used above. Grouping identical profiles handles dependence
  within those profiles. A shared entity spanning several profiles can
  require a larger group. Splitting one dependent group across halves can
  invalidate the argument. Stratification using labels, even in an outer
  split, can induce dependence conditional on the assigned roles.
* Screening by construction labels and scoring features is allowed.
  Screening by scoring labels is covered only if the original simultaneous
  bound already includes all considered directions. Reducing $m$ to the
  number of winners after examining their losses can invalidate coverage.
* Multiple nested splits, seeds or dictionaries need their own error
  accounting for a joint claim. For $L$ prespecified two-half comparisons
  with individually valid assumptions, $\alpha=\delta/(2L)$ per call
  suffices for total error at most $\delta$. Reusing outcomes to change
  uncharged candidates or centers needs a separate argument.
* The result measures improvement over the supplied logits on the scoring
  inputs. It does not test a population interaction null. Refitting
  categorical tables, training trees on the selected features, early
  stopping, ensemble selection and prediction on new inputs change the
  comparison. Their performance requires independent evaluation.

[Synthetic checks](../../tests/test_sieve259_bounds.py) include direct
product inversion, invariance to group-preserving duplication, all 512
outcomes of nine independent groups with dependent rows, and all 256
outcomes in a two-half comparison with dictionaries that depend on the
opposite labels.
