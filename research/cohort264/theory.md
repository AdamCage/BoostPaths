# CohortBoost. How much independent information does a threshold carry?

[Algorithm](../../src/boostpaths/cohort_paths/kernel.py) · [Derivation of the shared profile](../weave262/theory.md) · [Related methods](related.md) · [Exhaustive example and simulation](simulation.md)

## 1. A fixed parent and a fixed threshold

A subject $u$ contributes $n_u$ rows to a training sample of $N$ rows and $U$ subjects. Its rows can go to either side of a threshold and can reach different parents. Set $w_i=N/(U n_{u(i)})$ in the main procedure. This gives every subject total mass $m=N/U$ and keeps the mean row weight at one. Both the normalization and the level of aggregation matter.

Fix a parent, a binary test $T_i$, a current logit $f_i$ and a starting logit $f_0$. With $p_i=\sigma(f_i)$ and a nonnegative stabilizer $\delta$, set

$$
g_i=y_i-p_i-\delta(f_i-f_0),\qquad h_i=p_i(1-p_i)+\delta,\qquad
q=\frac{\sum_i w_i h_i T_i}{\sum_i w_i h_i},\quad c_i=T_i-q.
$$

All sums in this section are within the parent. A step $b c_i$ is orthogonal to the intercept in the working curvature metric. Its twice-quadratic reduction before ridge is $2zb-vb^2$, with $z=\sum_i w_i g_i c_i$ and $v=\sum_i w_i h_i c_i^2>0$. We require both children to have positive curvature and enough rows.

For a **working covariance** of the score noise assume
$g_i-\mathbb E g_i=\sqrt{h_i}\,\xi_{u(i)}$ in second moments, with uncorrelated unit-variance shocks across subjects. Then

$$
M=\operatorname{Var}(z)=\sum_u\left(\sum_{i\in u}w_i\sqrt{h_i}c_i\right)^2.
$$

For a common binary label within each subject, independent subjects and a common correctly specified probability within each subject, this identity holds with $\delta=0$ at the fixed logit. With changing probabilities, changing outcomes, fitted scores or positive stabilization, the expression is a proxy. All statements about variances below condition on a preassigned design and use the explicit working assumption.

## 2. A scalar calibration and sharp bounds

Consider positive factors $a\le1$ that leave the unregularized optimum unchanged and require $\operatorname{Var}(a z)\le a v$. Under the working covariance, this is equivalent to $aM\le v$. The **largest** admissible factor is

$$
A=\frac{v}{\max(v,M)}.
$$

Thus $\tilde z=Az,\;\tilde v=Av$ retain as much of the original quadratic as the constraint allows. Equivalently $\tilde v=v^2/\max(v,M)$, the scalar sensitivity-squared over a variability floored at $v$. [The link to prior magnitude adjustments](related.md) is exact for this scalar expression. The application here recalculates both quantities on every candidate in every participating parent.

With ridge $\lambda>0$ the independent jump and score are

$$
b_*=\frac{z}{v+\lambda/A},\qquad
Q_*=\frac{(Az)^2}{Av+\lambda}.
$$

The fitted jump is more strongly regularized for small $A$. For $z\ne0$, differentiating the score with respect to the factor gives $z^2 A(Av+2\lambda)/(Av+\lambda)^2>0$. Even without ridge, the score is multiplied by $A$, which can change the winning threshold. The ordering between two candidates need not agree with the uncorrected ordering.

**Bound.** If the total training weight of each subject is $m$, then $1/m\le A\le 1$ for $m\ge1$. Apply Cauchy–Schwarz within each subject.

$$
\left(\sum_{i\in u}w_i \sqrt{h_i}c_i\right)^2
\le \left(\sum_{i\in u}w_i\right)\left(\sum_{i\in u}w_i h_i c_i^2\right).
$$

The first factor on the right is at most $m$, even when a subject is distributed across parents. Summation gives $M\le m v$. Hence the global control $U/N$ and the uncorrected control 1 bound every local factor. For unit row weights without subject balancing replace $m$ by the maximum subject size. Raw inverse sizes $1/n_u$ would make the local factor identically one.

**Sharpness and replication.** If each participating subject lies entirely in this parent, has a fixed test outcome and has constant curvature within subject, $M=m v$ and $A=1/m$. In contrast, if each subject's signed sum of loads vanishes, then $M=0$ and $A=1$. Both cases can have identical row counts and curvatures on the two sides. With $r$ literal copies of every original row, one original row per subject, unit weights and fixed $g,h,T$, the new $z,v,M$ are $r z_0,r v_0,r^2v_0$. Multiplication by $A=1/r$ restores the original score and jump exactly. The result requires fixed eligibility and design. Bins, row-count minima, initialization, stabilization, the root intercept step, calibration and subsequent adaptive choices can change in a complete refit.

**Limits.** This is an upper bound on the working score variance after scaling, conditional on the specified covariance. With equal row weights and an exchangeable correlation between zero and one inside each subject, common across subjects, the variance is a convex combination of $v$ and $M$. For unequal weights the independent term becomes $\sum_i w_i^2 h_i c_i^2$. The [unequal-size counterexample](related.md) and [two-block enumeration](simulation.md) show how the variance constraint can fail outside the working model.

## 3. Shared thresholds across parents

For each eligible parent $j$, let $d_j=\tilde v_j+\lambda$, $a_j=\tilde z_j/\sqrt{d_j}$, $x_j=b_j\sqrt{d_j}$, $D=\sum_j d_j$ and $e_j=\sqrt{d_j/D}$. Write $P=I-ee^\top$. With a fixed nonnegative proxy $\nu$, field energy $E$ and coefficients $\kappa,\tau\ge0$, maximize

$$
2a^\top x-\|x\|^2-2\kappa\sqrt{\nu}\|Px\|
-2\tau\left(\sqrt{E+\|x\|^2}-\sqrt E\right).
$$

For $R=\|Pa\|^2$ and $\mu=(\sum_j\tilde z_j)/D$, the best direction at fixed length aligns the common and contrast components with the corresponding projections of $a$. Threshold the contrast length at $\kappa\sqrt{\nu}$. This gives the squared effective input

$$
V=D\mu^2+\left(\sqrt{R}-\kappa\sqrt{\nu}\right)_+^2.
$$

The remaining maximum over $r=\|x\|\ge0$ uses $2r\sqrt V-r^2-2\tau(\sqrt{E+r^2}-\sqrt E)$ as in [262](../weave262/theory.md). If $V=0$ the step is zero. Otherwise the factor $s=r/\sqrt V$ multiplies the common and thresholded contrast terms. The committed step satisfies $\sum_j d_j b_j^2=s^2 V$ before learning-rate scaling. The kernel recomputes each selected variance directly after partitioning and checks this identity at every used level.

The implementation takes $\nu=\sum_j \tilde v_j/d_j-\sum_j\tilde v_j/D$. For mutually uncorrelated parent score errors under the working model, this upper-bounds their expected centered contrast noise energy. Indeed, the diagonal entries of the covariance of $a$ are bounded by $\tilde v_j/d_j$ and $P_{jj}=1-d_j/D$. **One subject can span parents.** In that case with covariance $K$ the trace is $\operatorname{tr}K-e^\top K e$. Cross terms can have either sign. While $\operatorname{tr}K\le\sum_j\tilde v_j/d_j$ still holds under the within-parent assumptions, the implementation's subtraction need not give an upper bound. The diagonal proxy is a regularization choice. The deterministic profile still solves the displayed objective. No risk guarantee follows for adaptive selection.

## 4. Threshold sweep

Let $b_i=w_i\sqrt{h_i}$. Keep the total $B_u=\sum_{i\in u} b_i$ in the parent and the prefix $L_u$ of these loads in the left child. Writing $p=1-q$ for the left curvature fraction gives

$$
M=\sum_u L_u^2 - 2p\sum_u L_u B_u +p^2\sum_u B_u^2.
$$

Moving one row of load $b$ into the prefix changes the first two sums by $2bL_u+b^2$ and $bB_u$. The third sum stays fixed throughout the sweep. Rows are linked by bin and only touched unit entries need clearing between parents and features. A parent with $n$ rows and $B$ bins for one column requires $O(n+B)$ work for that column. Across all active columns the sweep uses an additional $O(N+U+B_{\max})$ scratch space beyond the existing histograms and queues. There is no subject-by-cut matrix. The [kernel tests](../../tests/test_cohort264_kernel.py) compare the sweep and selected rule with direct row calculations.

## 5. Prediction

Subject IDs disappear from the fitted split rules. They affect training weights, information, encoding blocks and validation, with explicit split blocks able to link several subjects. The compiled predictor remains a sum of univariate-test trees and small field tables. The same finite-reference Shapley computation applies as in 262. Additivity and a test by enumerating field orders check the implementation. Neither property implies that a user will find a model easy to understand.
