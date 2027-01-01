# StrandBoost · optimization and exact deployment

StrandBoost solves three convex problems in sequence. It estimates the strengths of match patterns, fits cell effects at those strengths and calibrates their mixture with stopped tree paths. Each optimum and each numerical gap refers to **one** problem with its inputs fixed. There is no claim of joint optimality over the dictionary, the trees and the final predictor.

The [plan](plan.md) fixes the choices. The [moment analysis](theory.md) gives the underlying projection and its assumptions. The fitting details below follow [solver.py](../../src/boostpaths/strand_paths/solver.py), [atlas.py](../../src/boostpaths/strand_paths/atlas.py), [trees.py](../../src/boostpaths/strand_paths/trees.py) and [model.py](../../src/boostpaths/strand_paths/model.py).

## 1. One certificate for the three objectives

Suppose $J(x)-\tfrac12 x^\top Hx$ is convex, with $J$ differentiable and $H$ diagonal with positive entries $h_j$. Each coordinate is free or nonnegative. At any feasible $x$ put $g=\nabla J(x)$ and choose the displacement

$$
d_j=
\begin{cases}
-g_j/h_j & \text{free},\\
\max\{-x_j,-g_j/h_j\} & \text{nonnegative}.
\end{cases}
$$

The quantity stored as `gap` is, up to rounding,

$$
\Gamma=-g^\top d-\tfrac12d^\top H d,\qquad
J(x)-\Gamma\le J(x^\star)\le J(x).                                    \tag{1}
$$

**Proof.** The tangent inequality for the convex remainder gives $J(x+u)\ge J(x)+g^\top u+u^\top Hu/2$. The displayed $d$ minimizes the right side over feasible displacements, coordinate by coordinate. Zero displacement is feasible, so $\Gamma\ge0$. This also proves the lower bound. Strong convexity and coercivity on the closed feasible set give a unique minimizer. Applying the same inequality at $x^\star$ and using $\nabla J(x^\star)^\top(x-x^\star)\ge0$ gives

$$
\tfrac12\|x-x^\star\|_H^2\le J(x)-J(x^\star)\le\Gamma.                  \tag{2}
$$

This argument allows boundary optima and does not depend on the optimizer's stopping flag. For a free coordinate the gap contribution is $g_j^2/(2h_j)$. For a nonnegative coordinate with $g_j>h_jx_j$ it is $x_jg_j-h_jx_j^2/2$. In particular, a positive derivative at a zero constrained coefficient costs nothing. $\square$

The code uses L-BFGS-B for numerical optimization, with explicit solutions in simple cases below. It evaluates the objectives and gradients again at the retained parameters and clips tiny negative calculated gaps to zero. The proofs use real arithmetic, exact Gram positivity and feasible iterates. They give numerical checks in floating point, without rigorous roundoff enclosures.

## 2. Match strengths

On the training role, let $G$ count groups, $W_i=1/n_{g(i)}$ and $p=G^{-1}\sum_i W_i y_i$. Both classes are present. Write $h=p(1-p)$ and take the projected Gram matrix $C$ and score $b$ with both orientations of intergroup pairs and no normalization. Keep $q_A=\sqrt{C_{AA}}>10^{-3}$, with other components fixed to zero. The implementation floors the squared norm at zero before the square root. In this section $D=\operatorname{diag}(q)$ acts on the retained keys.

Let $R=D^{-1}CD^{-1}$ and $r=D^{-1}b$. With $t=D\theta$ and $\lambda=2.5\sqrt{2}\,h$, the component program is

$$
\min_{t\ge0}
  J_1(t)=\tfrac12 t^\top(R+0.02 I)t-(r-\lambda\mathbf1)^\top t.         \tag{3}
$$

Indeed the profiled pair loss, after dropping its constant, equals $\theta^\top C\theta/2-b^\top\theta$. The added penalty is $0.01\|D\theta\|_2^2+\lambda\mathbf1^\top D\theta$. The normalized columns have unit norm. For the diagonal control $R=I$, so $t_A=[r_A-\lambda]_+/1.02$. For the full problem, zero is optimal exactly when $r_A\le\lambda$ for every retained key, by the first-order conditions at zero. An empty set gives the zero fit. Otherwise the full problem can be solved from zero under nonnegativity.

Since $R\succeq0$, (1) uses $H=0.02 I$. The actual reported point is nonnegative with entries below $10^{-9}$ set to zero **before** computing the objective, gradient and gap. The comparison is to the continuous optimum of (3) after eligibility screening. Equation (2) bounds $\|D(\theta-\theta^\star)\|_2$ by $\sqrt{2\Gamma_1/0.02}$. The additional ridge fixes a unique solution even for redundant projected directions. It can favor dividing mass among copies, which is one reason the dictionary already removes exact duplicate training partitions.

**Scope of the moment interpretation.** For a fixed dictionary and the off-group second-moment model in the [theory](theory.md), $\mathbb E[b\mid X]=C\theta_{\rm true}$. Only the projected signal is always identified. Penalties change the estimator and cannot supply missing statistical identification. Under the constant-probability null with true success probability $p_0$, the standard deviation of each normalized score is bounded by $\sqrt2\,p_0(1-p_0)$. Substituting empirical $p$, multiplying by 2.5, screening fields by supervised scores when there are more than twelve candidates, and truncating small components are design choices. The resulting rule has no claimed false-selection probability. The sample shift invariance of $b$ does not make the penalty independent of $p$.

## 3. Joint logistic cell effects

Fix the positive components and their training key assignments. For each active key $A$ and cell $v$ write $X_{i,Av}=\mathbf1\{K_A^{\rm train}(x_i)=v\}$, $c_{Av}=\sum_i W_i X_{i,Av}$ and $\pi_{Av}=c_{Av}/G$. Include one intercept column $X_{i,0}=1$, with $c_0=G$ and $\pi_0=0$. Define $B=X-\mathbf1\pi^\top$ and $\eta=\log(p/(1-p))$. Let

$$
V_A=\min\{9,\theta_A/h^2\},\qquad
\Lambda_{00}=0.05,\qquad \Lambda_{Av,Av}=1/V_A,
$$

where $\Lambda$ is diagonal. The unrestricted coefficient vector $\beta$ minimizes

$$
J_2(\beta)=\sum_i W_i\ell(y_i,\eta+B_i\beta)
                  +\tfrac12\beta^\top\Lambda\beta,\qquad
\ell(y,f)=\log(1+\exp f)-yf.                                          \tag{4}
$$

This is a **sum** of group means. The slope of the sigmoid at $\eta$ equals $h$, so a small logit perturbation of variance $V$ corresponds to a probability perturbation of variance approximately $h^2 V$. This motivates the conversion. The linearization, variance cap and intercept penalty are working choices. The exact conditional moment equation does not imply these logit variances.

For $f=\eta\mathbf1+B\beta$, the gradient is $B^\top[W\odot(\sigma(f)-y)]+\Lambda\beta$. The Hessian adds a positive semidefinite weighted design Gram to $\Lambda$. At zero its diagonal is $\Lambda_{jj}+h c_j(1-\pi_j)$, since the centered indicators have weighted squared norm $c_j(1-\pi_j)$ and the intercept has squared norm $G$. Set $S_{jj}=(\Lambda_{jj}+h c_j(1-\pi_j))^{-1/2}$ and optimize in $\beta=Sx$. The diagonal change of variable preserves the model. The gap uses $H=S\Lambda S$ on the free coordinates, equivalently

$$
\Gamma_2=\tfrac12\nabla_\beta J_2^\top\Lambda^{-1}\nabla_\beta J_2.
$$

This expression is invariant to the diagonal rescaling. Every cell column with zero centered norm has coefficient zero at the optimum. Adding a constant to all cells of one key leaves the centered training logits unchanged. Minimizing the ridge in that direction gives $\sum_v\beta_{Av}=0$ at the optimum, an unweighted sum over cells. The intercept and all active tables are fitted jointly. If there are no active tables, the intercept adjustment is exactly zero at the optimum, since $\sum_i W_i(p-y_i)=0$ by the choice of $p$.

**Two different centerings.** At any fitted $\beta$, (4) uses exactly the uncentered lookups and intercept

$$
\eta+\beta_0-\pi^\top\beta .
$$

This identity gives the intercept in the logistic fit report. The output passed to calibration consists only of three sums of cell effects $T(x)$, for direct single fields, direct combinations and recurrence buckets, respectively. Their addresses use the **deployment** maps. If a key has $c$ training groups, a training row uses $\lfloor\log_2 c\rfloor$ for its recurrence cell after excluding its own group. A new row uses $\lfloor\log_2(1+c)\rfloor$. For $c\ge1$ these differ exactly when $c+1$ is a power of two. Unseen direct keys contribute zero, while a new recurrence key can use a nonzero effect learned for bucket zero.

For calibration compute $\nu$ as the ordinary row mean of $T(x)$ on training inputs re-evaluated through those deployment maps. The design is $T(x)-\nu$. Adding a constant vector to every deployed output, including the outputs for unknown keys, adds exactly the same vector to $\nu$ and cancels. In particular discarding the fitted intercept before this centering loses no variation. It would be incorrect to substitute the group-weighted training-design means from (4) for $\nu$. Changing the centering inside (4) while adjusting the intercept could preserve logits but change its intercept penalty.

## 4. Calibration with two validation roles

Validation groups are split in two. In each direction, one half selects six retained tree prefixes and the opposite half calibrates the mixture. The roles then reverse. Both directions use the same fitted tables for a given policy. Those tables are trained on the training role alone. The tree learner never receives the fitted multivariate tables as inputs. Its high-cardinality single-field target encodings for training exclude the row's entire fold of groups. At deployment their maps are fixed and univariate.

Consider one direction and suppress its index. Write $F_j(x)$ for the mean logit across the six paths stopped at budget $j$, let $f$ be the full budget, and put $c_j$ equal to the ordinary training row mean of the deployed $F_j$. Write $\mu=c_f$, $Z_j(x)=F_j(x)-c_j$ and $A(x)=T(x)-\nu$. A table column that is zero on every calibration row is omitted and its slope fixed to zero. A nonzero constant on this half is still enabled. With $n$ calibration rows in groups of sizes $n_g$, put $N=n^2/\sum_g n_g^2$. The prediction and objective are

$$
\begin{aligned}
L(x)&=\mu+u+Z(x)^\top w+A(x)^\top a,\\
J_3(u,w,a)&=\frac Nn\sum_i\ell(y_i,L(x_i))
 +32u^2+32(w_f+a_0-1)^2+10\sum_{j\ne f}w_j^2\\
 &\quad +16(\mathbf1^\top w+a_0-1)^2+2\|a\|_2^2,
 \quad w,a\ge0,\quad u\in\mathbb R .
\end{aligned}                                                         \tag{5}
$$

The reference point $(u,w,a)=(0,e_f,0)$ gives $F_f$. The main table slope $a_0$ can replace full path weight while keeping the two squared sums unchanged. It still pays its own ridge. The other table blocks enter neither squared sum. This loss uses a scaled row mean. $N$ is a deterministic scale and does not justify a claim of independent effective observations.

**Curvature.** Drop the positive semidefinite Hessian of the logistic loss and the last squared sum with coefficient 16. The remaining penalty Hessian has diagonal entries 64 for the intercept, 20 for each non-full budget and 4 for each auxiliary table slope. When $a_0$ is enabled the block for $(w_f,a_0)$ is

$$
\begin{pmatrix}64&64\\64&68\end{pmatrix},
$$

with eigenvalues $66\pm\sqrt{4100}$. Otherwise the full coordinate has curvature 64. Consequently the entire Hessian dominates $\rho I$ with $\rho=66-\sqrt{4100}>1$. This proves uniqueness and validates the implementation of (1) with $H=I$, taking the intercept step freely and clipping only the other steps to preserve nonnegativity. The stronger lower curvature also implies a Euclidean distance bound of $\sqrt{2\Gamma_3/\rho}$ to the exact optimum.

## 5. Compilation, merging and the hybrid game

For a fixed direction, set

$$
s=\mathbf1^\top w,\qquad
\Delta=\mu+u-c^\top w-\nu^\top a.
$$

Equation (5) gives $L(x)=\Delta+\sum_j w_jF_j(x)+a^\top T(x)$. The [compilation routine](../../src/boostpaths/crest_paths/basis.py) changes each path intercept $\gamma$ to $s\gamma+\Delta$. The shift therefore enters once after averaging the six paths. At each node, the response for budget $j$ is the node's original value if no rank or order limit has been exceeded, and otherwise the last affordable ancestor's value. Copying the parent's budget response at the first prohibited edge and all later edges proves this description by induction, since both demands are nondecreasing. Taking the dot product of the response vector at every node with $w$ realizes precisely the weighted sum of the stopped responses. This is the [rectangular stopping identity](../crest260/theory.md) with the additional constant $-\nu^\top a$ in the shift.

Let the two compiled tree averages be $B_1,B_2$ with slopes $a^{(1)},a^{(2)}$. Their retained lengths may differ by path. Assume identical input maps, bin thresholds, predicates and class orientation on corresponding common prefixes. Here the tree maps use the same training inputs, labels, groups and path seeds in both directions. The merge routine also checks the split rules, field assignments, classes and thresholds. Extend the shorter version by zero responses on the extra trees. Averaging the two intercepts and the corresponding node values yields $(B_1(x)+B_2(x))/2$ for every input because traversal is shared. Only the longer prefix is needed for each of the six paths. Finally the table map $T$ is shared, so the deployed logit is

$$
L_{\rm merged}(x)
 =\tfrac12\big(B_1(x)+B_2(x)\big)
      +\tfrac12(a^{(1)}+a^{(2)})^\top T(x)
 =\tfrac12\big(L_1(x)+L_2(x)\big).                                    \tag{6}
$$

The equality is pointwise. It does not require the two rankings, budget coefficients or centers to agree. The implementation checks compilation on the calibration rows and merging on all validation rows with absolute tolerance $10^{-9}$.

For a query $x$, a reference $z$ and raw-field subset $S$, apply (6) to the hybrid with fields in $S$ from $x$ and all others from $z$. Encoded columns at each tree split depend on one original field. Each table lookup uses only its one, two or three raw fields, with the tuple and the support bucket **recomputed** from those hybrid values. Mixing two precomputed tuple codes would generally give a different game. Equation (6) holds also for hybrids whose joint keys are absent at training.

Shapley values are weighted sums of differences of game evaluations. Thus the merged reference logit and attribution vector equal the means of their counterparts in the two directions. For a table using $d$ fields, restricting a uniform permutation to those fields gives a uniform relative order. In that restriction a specified predecessor set of size $j$ has probability $1/[d\binom{d-1}{j}]$. This proves the exact table calculation from at most eight evaluations per reference. Linearity also permits averaging over references. These identities apply to logits, with no corresponding claim after applying the sigmoid.

## 6. What a reported gap can certify downstream

Here are two conditional consequences of (2) that distinguish numerical error from model selection.

- **Calibration.** Fix the deployed columns. Let $v(x)$ collect the intercept column, $Z(x)$ and the enabled $A(x)$ entries. The logit error from approximate calibration alone is at most $\|v(x)\|_2\sqrt{2\Gamma_3/\rho}$. For a particular field in a fixed reference game replace $v(x)$ in the bound by the vector of that field's Shapley values for the same columns. Both follow by Cauchy–Schwarz because the constant baseline $\mu$ is fixed.
- **Cell estimates.** Fix the selected keys, variances, maps and calibration slopes, recomputing the block means for any changed coefficients. For key $A$ in block $k(A)$, the difference between a deployed cell indicator vector and its training mean has norm at most $\sqrt2$. Both belong to the convex hull of zero and the coordinate unit vectors. A difference of indicators at two hybrids satisfies the same bound, hence so does a Shapley average of such differences. Applying (2) in the $\Lambda$ metric and weighted Cauchy–Schwarz gives an absolute logit error at most
  $2\sqrt{\Gamma_2\sum_A a_{k(A)}^2 V_A}$.
  For one field's attribution one may restrict the sum to keys using that field, since the remaining marginal contributions vanish.

Average the two directional bounds for a merged prediction. These inequalities do not cover changes in the selected dictionary, thresholding of small components, subsequent refitting of slopes, or generalization to another sample. In particular, adding the three gaps does not yield a bound on the test loss.

Independent checks cover [face enumeration and dense score equations](../../tests/test_strand261_solver.py), [the lookup game](../../tests/test_strand261_atlas.py) and [the assembled model](../../tests/test_strand261_model.py).
