# Mixing validation logits with a KL penalty

[Implementation](../../src/boostpaths/scale_paths/weights.py) · [Independent numerical checks](../../tests/test_weights211.py) · [Development data audit](errors.md)

## Criterion

Let $Z\in\mathbb R^{n\times d}$ contain finite validation logits at the horizon already chosen for each path. Fix binary labels $y$, nonnegative prior weights $\pi$ normalized to sum to one, and $\tau>0$. With six paths the default is $\tau=4$. Define $b_j=0.95\pi_j+0.05/d$. Choose one vector for all rows by minimizing over the simplex

$$
F(w)=L(w)+\tau\operatorname{KL}(w\Vert b),\qquad
L(w)=\sum_{i=1}^{n}\log\bigl(1+\exp((1-2y_i)Z_iw)\bigr).
$$

The predictor averages **logits** before applying the sigmoid. Loss is summed in nats. A mean-loss implementation needs coefficient $\tau/n$. The prior can be obtained from the existing entropy-constrained path weights. The 5% uniform component gives each path positive reference mass.

The distinction from weighting six separate losses matters. By convexity $L(w)\le\sum_j w_j L(e_j)$, where $e_j$ selects path $j$. Two equally predictive paths can cancel opposite errors, and the difference between the two objectives depends on those joint predictions. A single monotone calibration of the old ensemble cannot change the ordering of its scores. A change of path weights can do so.

## Existence and bounds

Continuity on the closed simplex with $0\log 0=0$ gives existence. KL is strictly convex, hence the minimizer $w_*$ is unique even for identical columns. It is interior. Moving positive mass to a zero coordinate has one-sided derivative $-\infty$ in the penalty and finite derivative in the loss. At the optimum all coordinates of

$$
g(w)=Z^\top(\sigma(Zw)-y)+\tau\log(w/b)
$$

are equal. In particular two identical columns receive weights in the ratio of their base masses.

Comparison with $b$ and $\pi$ gives two bounds for this same matrix and sample.

$$
L(w_*) \le L(b),\qquad
L(w_*) \le L(\pi)+\tau\operatorname{KL}(\pi\Vert b)
\le L(\pi)+\tau\log(1/0.95).
$$

The last step uses $b_j\ge0.95\pi_j$ for every coordinate. At $\tau=4$ the maximum allowed excess relative to $\pi$ is about **0.2052 nats in total**, or $0.2052/n$ per validation row. The excess relative to $b$ is nonpositive.

For any interior numerical candidate $w$, let $R=\max_jg_j(w)-\min_jg_j(w)$. The tangent plane to $L$ and the exact KL remainder give

$$
F(u)\ \ge\ F(w)+g(w)^\top(u-w)+\tau\operatorname{KL}(u\Vert w).
$$

Setting $u=w_*$, subtracting the midrange from the entries of $g(w)$ and using Pinsker's inequality with natural logarithms yields

$$
0\le F(w)-F(w_*)\le
\frac R2\|w-w_*\|_1-\frac{\tau}{2}\|w-w_*\|_1^2
\le \frac{R^2}{8\tau}.
$$

Thus a measured residual gives an additive numerical tolerance for the two loss bounds. This argument requires a positive represented vector for evaluating the logarithms.

## Numerical method

Take a heavy path $r$ as the pivot, set $u=w_{-r}$ and use the relative coordinates $q_j=\log(w_j/b_j)-\log(w_r/b_r)$ for $j\ne r$. The vector $w$ is a normalized exponential of log base masses plus offsets. Let $A_i=(1-2y_i)Z_i$, $C_j=A_{\cdot j}-A_{\cdot r}$ and $p=\sigma(Aw)$. The reduced stationarity residual and its Jacobian in $q$ are

$$
f=C^\top p+\tau q,\qquad J=GS+\tau I,\qquad
G=C^\top\operatorname{diag}(p_i(1-p_i))C,\quad
S=\operatorname{diag}(u)-uu^\top.
$$

On the interior $S$ is positive definite because the pivot has positive mass. Hence $J=(G+\tau S^{-1})S$ is invertible. The Newton solution $Jv=-f$ induces the ordinary constrained Newton direction $Sv$ in the free weights. The directional derivative $f^\top Sv$ is strictly negative unless $f=0$.

The solver uses one small dense system per iteration, with $O(nd^2+d^3)$ work and $O(nd+d^2)$ memory. It rebases if the pivot becomes small. For a sufficiently local step it follows the straight simplex direction via log increments. Larger steps follow the log-ratio line. The line search checks actual weight displacement and objective decrease with roundoff slack. It stops on a small reduced residual or a negligible Newton step in both parameterizations. Failure to converge raises an exception. All work arrays are local to the call. A mathematically positive mass can round to zero for highly separated paths. The implementation retains its log offset during optimization. Exact-arithmetic statements above do not certify every floating-point computation.

## Scope of the comparison

The bounds condition on the logits, labels, horizons and prior used in this optimization. Reusing the validation set to stop paths, choose horizons and then estimate a mixture is adaptive. This procedure supplies neither independent out-of-fold evidence nor a guarantee on held-out risk. Rebuilding the paths on more rows and projecting leaf values both change the logit matrix. They can change the relative advantage of the selected mixture. The previous explicit constraint on average individual path losses is also absent from this objective. The 5% uniform component and penalty strength are design choices to evaluate separately.

For fixed fitted paths, weights independent of the explained row, a common reference and a common grouping, Shapley linearity applies to the logit sum. Explanation stability, sparsity, calibration and performance after refitting still need empirical checks.
