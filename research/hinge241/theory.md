# How much interaction does a moving split force?

## Geometry and explanations

A decision tree tests the same feature twice, once in each branch. How far apart must the two cutpoints be before the other feature necessarily matters for the explanation?

### Abstract

For independent inputs, we give sharp bounds on the fraction of a feature's total variance contribution involving a specified partner. The bounds depend only on the probability of taking each branch and the two cut probabilities. They hold for every choice of leaf values and allow arbitrary dependence on additional context variables. For two balanced branches, a probability gap of one third forces at least one quarter of the second feature's contribution into interactions with the first. We extend the calculation to spaces of branch functions and derive sharp lower bounds on the sensitivity of reference-based Shapley values. These distinguish changing the target from changing both target and reference rows.

We implement a regularized search over paired cutpoints in a binary boosting algorithm. A linear scan over each histogram compares the best common threshold with displaced alternatives. On 6,144 fitted decision tables, 6,328 eligible pairs satisfy the bounds. We explain why the result alone cannot establish predictive superiority or a corresponding bound for an unrestricted sum of trees.

### A six-cell example

Let X be a fair bit, Y uniform on zero, one and two, independently. Return one exactly when Y exceeds X. The change between the two rows is concentrated in the middle category.

| X | Y = 0 | Y = 1 | Y = 2 | Mean |
|---|---:|---:|---:|---:|
| 0 | 0 | 1 | 1 | 2/3 |
| 1 | 0 | 0 | 1 | 1/3 |

The conditional variance over Y averages to 2/9. After removing the two main effects the variance is 1/18. The resulting fraction, 1/4, is the smallest possible for these cutpoints. With four reference rows the corresponding sharp lower bound for the sensitivity of Y's attribution to the target's X is 5/67.

## A sharp two-branch inequality

Take mutually independent X, Y and Z. The variable Z can be a vector with dependent coordinates. Let A be a binary function of X with probability $\pi$ of one strictly between zero and one. For each branch define $S_a=1[Y>t_a]$ with success probability $0<p_a<1$. Consider an arbitrary square-integrable score $F=f(A,S_A,Z)$. Write $E_X$ for integration over X alone. Define

$$
T=\|(I-E_Y)F\|_2^2,\qquad J=\|(I-E_X)(I-E_Y)F\|_2^2.
$$

Under the product law, T sums functional ANOVA variances involving Y. J sums the subset involving X as well. In particular J includes effects involving all three variables. We assume $T>0$. Put $\sigma_a^2=p_a(1-p_a)$.

### Theorem 1. Sharp interaction interval

$$
\rho=\frac{\min(p_0,p_1)-p_0p_1}{\sigma_0\sigma_1},\qquad \ell=\frac{1-\sqrt{1-4\pi(1-\pi)(1-\rho^2)}}{2}.
$$

Then $\ell\leq J/T\leq 1-\ell$. Both endpoints are attainable with constant leaf values in each of the four cells, independent of Z. The lower endpoint is positive exactly when the two success probabilities differ.

### Proof

The standardized indicators $U_a=(S_a-p_a)/\sigma_a$ have correlation $\rho$ by nesting. The centered response on branch a is $c_a(Z)U_a$, where $c_a$ equals the difference between its two leaf scores times $\sigma_a$. Thus T is the expected squared norm of the vector $v=(\sqrt{1-\pi}\,c_0,\sqrt{\pi}\,c_1)$. The variance between two branches gives

$$
J=\pi(1-\pi)\,E[c_0^2+c_1^2-2\rho c_0c_1].
$$

In the v coordinates this quadratic form has diagonal entries $\pi,1-\pi$ and both off-diagonal entries $-\rho\sqrt{\pi(1-\pi)}$. Its trace is one and its determinant is $\pi(1-\pi)(1-\rho^2)$. The extreme eigenvalues give the bounds pointwise in Z and hence after integration. Choosing v equal to a corresponding eigenvector attains each endpoint. Arbitrary branch intercepts cancel.

### Balanced branches

For $d=|p_0-p_1|$ we have $\rho\leq(1-d)/(1+d)$. Indeed, if $p_0\leq p_1$, then $\rho^2=h/(h+d)$ with $h=p_0(1-p_1)\leq(1-d)^2/4$. Thus at $\pi=1/2$ the sharp interval for a fixed gap is $[d/(1+d),1/(1+d)]$. Symmetric probabilities attain both limits with suitable jumps.

## What survives addition of trees?

The relevant restriction is the space of functions available in each branch. This makes it possible to reason about some sums of trees directly. Adding individual lower bounds generally fails.

### A counterexample on the six cells

In the opening example, let $G=1[Y>1-X]$. Its row cutpoints are reversed relative to F. Both trees have $J/T=1/4$, yet their sum has no X dependence. Their difference has conditional mean zero over X at every Y, so $J/T=1$. The numerical bounds on a single table do not add, even with equal positive tree weights in the first case.

### Proposition 2. Two spaces of possible responses

Let the centered Y response on each side, for almost every Z, belong to a nonzero finite-dimensional space of zero-mean functions $H_0,H_1$. Retain the common routing variable A and independent inputs. Theorem 1 holds with $\rho$ replaced by

$$
\rho_*=\max_{u\in H_0,\,v\in H_1,\ \|u\|=\|v\|=1}|\langle u,v\rangle|.
$$

Indeed the diagonal terms in the proof are squared norms. The absolute cross term is bounded by the product of those norms times $\rho_*$. Equality follows by using a maximizing pair with a sign and amplitude on each side chosen by the extreme eigenvector. The result applies to any sum whose branch responses lie in the two spaces. If they share a nonzero function, the lower bound is zero.

### Several thresholds per side

For centered standardized step functions at success probabilities p and q, the inner product is an exponential kernel. This follows directly by substituting the smaller probability in the numerator of Theorem 1. Write $h(p)=\log(p/(1-p))$. Then

$$
K(p,q)=\exp(-|h(p)-h(q)|/2).
$$

Suppose each space spans finitely many such steps and the two sets of log odds are separated by a gap g. In that case $\rho_*=\exp(-g/2)$. To see this, take the nearest two steps, one from each side. The cross inner product of any two basis steps factors into their respective within-side inner products with those nearest steps times the gap factor. Extend by linearity and apply Cauchy-Schwarz. The nearest steps attain equality. For interlaced sets one can use the largest singular value of the cross Gram matrix in orthonormal bases instead.

## Whose input changes the explanation?

We use the exact Shapley value of player Y in the replacement game. For a coalition, evaluate the score with its players taken from the target and all remaining players taken from one reference row. Average the marginal change of Y over every permutation. Let $\Phi$ denote the average of these values for q independent references, with a common independent target drawn from the same law. All players are independent. Z may be one player or any finite list of independent blocks.

Define two fractions of the second moment $E\Phi^2$. For the first, vary only the target's X, holding everything else fixed, including every reference. For the second, vary the target's X and every reference's X together, independently from their common marginal. In each case average the conditional variance over the remaining inputs.

$$
R_0=\frac{E\,\mathrm{Var}_{X^0}(\Phi)}{E\Phi^2},\qquad
R_*=\frac{E\,\mathrm{Var}_{X^0,\ldots,X^q}(\Phi)}{E\Phi^2}.
$$

The reference distribution is integrated out before computing either fraction for $q=\infty$. These ratios measure sensitivity of one feature's explanation to a different feature. They do not measure estimation error relative to a population explanation.

### Theorem 3. Sharp attribution bounds

Under the hypotheses of Theorem 1, set $c_q=(q+3)/(4(q+1))$ for finite q and $c_\infty=1/4$. Both lower bounds are attained simultaneously.

$$
R_0\ \geq\ \frac{\ell}{4(1-\ell+c_q\ell)},\qquad R_*\ \geq\ \frac{c_q\ell}{1-\ell+c_q\ell}.
$$

The result also holds for the two spaces in Proposition 2, using their lower endpoint. For the opening example the exact fractions are

| References | Target X only | All X values |
|---|---:|---:|
| 1 | 1/14 | 1/7 |
| 2 | 3/41 | 5/41 |
| 4 | 5/67 | 7/67 |
| Population | 1/13 | 1/13 |

With more references, the contribution of the reference coordinates to the sensitivity disappears. The target-only fraction in this example increases because its numerator and denominator change at different rates.

## From interactions to attribution moments

### Orthogonal expansion

Decompose F into its functional ANOVA components on the product law. Each nonconstant component has zero mean in every active variable when the others are fixed, almost everywhere. Denote the variance of component S by $V_S$. For integer $m\geq1$ let

$$
D_m=\sum_{k=0}^{m-1}\binom{m-1}{k}^{-1},\qquad b_m=\frac{q-1+2D_m}{qm^2},\qquad b'_m=\frac{q-1+D_m}{qm^2}.
$$

Use the limiting coefficients for the population background. Each component containing Y contributes $b_m V_S$ to the denominator, where m is the number of its active players. For the numerator of $R_*$ retain only components also containing X. For the numerator of $R_0$ retain those same components and replace $b_m$ by $b'_m$.

### Why these coefficients appear

Consider one component and one reference. In a random permutation restricted to its m players, a specified subset of k other players precedes Y with probability $1/(m\binom{m-1}{k})$. This is the magnitude of the coefficient on each of two hybrid evaluations, before and after inserting Y. Distinct hybrids are orthogonal. At least one coordinate of one independent row occurs in just one factor and integrating it out kills the product. This also separates components with different active sets.

Summing the squared coefficients gives $2D_m/m^2$. Between two distinct references only the evaluation using the target for every active player survives, contributing $1/m^2$. Averaging over q references gives $b_m$. Varying all X coordinates removes components without X and retains every hybrid containing X. Varying the target's X alone retains only terms using that coordinate. Within a reference these carry half the squared weight by the symmetry exchanging a predecessor set with its complement. The shared all-target term still survives, giving $b'_m$.

### Conditional decomposition by context

For each subset U of the Z players, project the two centered branch responses onto the ANOVA component U in those variables alone. This projection preserves the allowed Y spaces. Set $a=V_{U\cup\{Y\}}$ and $b=V_{U\cup\{X,Y\}}$. Theorem 1 or Proposition 2 on these projected responses gives $b/(a+b)\geq\ell$ whenever $a+b>0$. The denominator contributed by this pair of components is $b_m a+b_{m+1}b$, now with $m=1+|U|$.

## Proof of the attribution bounds

For each U, both fractions are increasing in the share $b/(a+b)$ when the denominator is nonzero. We may therefore replace that share by $\ell$. To show that the worst remaining case is $m=1$, it suffices to prove

$$
b_{m+1}\geq c_q b_m,\qquad b_m\leq 4b'_{m+1},\qquad b_m+b_{m+1}\leq 4(1+c_q)b'_{m+1}.
$$

The first inequality handles all X coordinates. For the target alone, interpolate the last two inequalities at $\ell=0$ and $\ell=1/2$ to obtain

$$
(1-\ell)b_m+\ell b_{m+1}\leq 4(1-\ell+c_q\ell)b'_{m+1}.
$$

Multiplying each desired bound by its local denominator and summing proves the global bounds. Equality holds in all three coefficient inequalities for $m=1$. The extremal functions from Theorem 1 or Proposition 2 with no Z dependence therefore attain both ratios simultaneously.

### Checking the three inequalities

Write $D=D_m$, $E=D_{m+1}$ and $r=(1+1/m)^2$. Substituting $\binom{m}{k}^{-1}=(m-k)\binom{m-1}{k}^{-1}/m$ for $k<m$ and pairing the symmetric terms gives

$$
E=1+\frac{m+1}{2m}D,\qquad rD\leq 2E.
$$

The inequality follows from $D\leq m$ since $(m+1)D/m^2\leq2$. Also $D_m\leq3$ since each interior binomial coefficient is at least $m-1$ for $m\geq2$.

For the first inequality, at $q=1$ the ratio is $E/(rD)\geq1/2$. At infinity it is $1/r$. At finite q it lies between those values as the ratio of two positive affine functions of $q-1$. For $m\geq2$ and integer $q\geq2$, both endpoints are at least $4/9>c_q$. The case $m=1$ is exact by substitution. The second inequality follows from $r\leq4$ and $rD\leq2E$.

For the last inequality, clear the denominators and put $t=q-1$. It remains to check

$$
(4-r)t^2+(10-2r+3E-2rD)t+8E-4rD\geq0.
$$

The constant and quadratic terms are nonnegative. For $m\geq2$ the linear coefficient is at least $10-2r-E>0$. For $m=1$ it vanishes. Taking the limit covers the population case.

## Regularizing the cutpoints during growth

### A paired step in gradient boosting

We use six trajectories for binary classification. In the modified path, each update builds at most three consecutive pairs of binary tests. All current parents share the next pair of tests. The first is a greedy axis split. For the second, select one field and two thresholds, one for each side of the new axis. This costs one bit regardless of whether the thresholds coincide. When the second field is the first field, force a common threshold. To fit the serving format, the second pair cannot move a field already moved as the second test of the first pair.

For a fixed first axis and candidate second field, let $L_i,R_i$ be the two side scores for cut i, summed across current parents. Each child contributes $G^2/(H+3)$ using its total negative logistic gradient G and working curvature H. We maximize $L_i+R_j-P(|i-j|)$. For B possible cuts the common threshold has zero cost and, when $B>1$, a positive displacement d costs

$$
P(d)=2\log(2\sqrt{B})-2(d-1)\log(1-1/\sqrt{B}).
$$

On an infinite line, relative weights proportional to $\exp(-P(d)/2)$ put half the mass at zero and split the rest equally between signs. Conditional on moving, the displacement is geometric with mean $\sqrt{B}$. The code retains this cost on the finite grid without renormalizing at its boundaries. A gap in bin indices need not imply the same gap in probability.

### Linear search and admissibility

Write $P(d)=a+s(d-1)$ for positive d. For $i<j$, keep a running value initialized to minus infinity and use the recurrence

$$
M_j=\max_{i<j}(L_i-s(j-i-1)),\qquad M_{j+1}=\max(L_j,M_j-s).
$$

Add $R_j-a$ to score that orientation. Reverse the scan to handle $i>j$ and check the diagonal separately. This distance transform [7] costs linear time after the side scores have been computed.

At least one proposed cut must split an occupied parent. If the best pair violates that constraint, repeat once requiring feasibility on the left and once on the right, masking disallowed scores. Their maximum covers the union. The optimality claim conditions on the first axis, the earlier bits and the sampled rows.

### From bits to scores

For the selected dictionary, we integrate local stops, single tests and two-bit transitions as in Study 231, then refine the leaf values as in Study 238. The response has at most 64 values. A pure contrast of the encoded bits need not be a pure interaction of the original fields.

## Measuring interaction on fitted tables

We fixed the diagnostic after launching the predictive study and before opening its summaries. We fit two versions of the modified path for 128 rounds each on 24 outer training sets. These include ten Jannis folds and both splits of seven tasks where a prior model often reached its search limit. All 6,144 tables precede ensemble weighting and final group correction. The fixed length can differ from the selected length. Test labels are unused.

### The distribution being audited

We decode the stored thresholds. A moved pair is eligible when neither of its two columns occurs elsewhere in that table. We take the empirical marginal of each selected column and the joint empirical distribution of all remaining columns as a third block. Multiplying these three laws enforces independence for the audit. It can create inputs outside the observed support. Indicators of a shared original field may be separate encoded columns here.

For each eligible pair, we count the other addresses with the two relevant bits masked out. The two jump sizes at each such address give $E[c_0^2],E[c_1^2],E[c_0c_1]$ by empirical frequency. We evaluate T and J exactly for the finite law up to floating-point rounding. Direct integration on small arrays independently checks this reduction.

| Training group | Rule | Moved | Eligible | Lower | Observed | Upper |
|---|---|---:|---:|---:|---:|---:|
| Jannis | Free | 3,785 | 3,245 | 17.61% | 34.37% | 82.39% |
| Jannis | Charged | 931 | 809 | 19.12% | 34.90% | 80.88% |
| Seven tasks | Free | 4,207 | 2,119 | 14.54% | 33.31% | 85.46% |
| Seven tasks | Charged | 341 | 155 | 13.49% | 35.46% | 86.51% |

The Jannis rows each contain 3,840 pairs and the seven-task rows each contain 5,376 pairs. Observed denotes the ratio of summed J to summed T. The bounds are averages weighted by T over the same eligible pairs. A table with two eligible pairs enters twice. All 6,328 individual bounds held to numerical tolerance in a separate replay.

### What changes with regularization?

On Jannis, charging for the displacement reduced the share of moved pairs from 98.6% to 24.2%. The conditional interaction fraction among the eligible pairs was similar. The selected pairs and later trajectories differ, so this is a descriptive comparison. None of these percentages estimates the interaction fraction of the ensemble. The six-cell example explains why.

## Predictive evaluation on development tasks

We compare eight versions on 108 binary classification tasks. Two splits are averaged within each task, followed by equal weighting of tasks. All sources have been used in development. The prespecified primary endpoint is log loss. Simultaneous comparisons use two-sided paired t intervals across tasks with Bonferroni correction for 13 contrasts at family level 0.05.

### What changes in the comparison?

Axis keeps the original six paths. Lattice refines the fourth path. Replica retains that path in its original form and replaces the second with a separately seeded copy of the refined procedure. Wide expands its feature sample from at most 24 to at most 64. Slow reduces the rate from 0.16 to 0.10. Free permits displacements and Hinge charges for them. Duet also refines the fourth path. Each candidate uses six trajectories of up to 768 rounds. The three library scores use archived trials. Jannis is reported separately. Training budgets are not matched in this study.

| Method | Mean loss | Mean AUC | Jannis loss | Jannis AUC |
|---|---:|---:|---:|---:|
| Axis | 0.434665 | 0.762519 | 0.447936 | 0.870959 |
| Lattice | 0.434883 | 0.762388 | 0.442962 | 0.873572 |
| Replica | 0.435840 | 0.762368 | 0.443798 | 0.872980 |
| Wide | 0.435500 | 0.762515 | 0.442310 | 0.874059 |
| Slow | 0.435185 | 0.762627 | 0.441218 | 0.874864 |
| Free | 0.435044 | 0.762388 | 0.441963 | 0.874274 |
| Hinge | 0.435052 | 0.762532 | 0.441758 | 0.874338 |
| Duet | 0.435253 | 0.762415 | 0.440788 | 0.874976 |
| CatBoost | 0.436876 | 0.762788 | 0.434742 | 0.878614 |
| LightGBM | 0.439647 | 0.757648 | 0.435107 | 0.878072 |
| XGBoost | 0.439830 | 0.755201 | 0.435941 | 0.877454 |

### Conditional thresholds did not establish an advantage

The adjusted interval for Hinge minus Slow was [-0.000618, 0.000354]. Hinge won 23 tasks, lost 49 and tied on 36 at tolerance $10^{-12}$. Removing the largest individual difference in a sensitivity analysis changed the mean from -0.000132 to +0.000013. Compared with Free the mean difference was +0.000008 with interval [-0.000303, 0.000319]. All 13 adjusted intervals covered zero.

On Jannis, Slow beat Hinge on seven of ten folds. Duet reduced the mean loss further but trailed all three libraries. The geometric guarantee concerns how fitted scores use inputs. It does not ensure the resulting interactions improve generalization.

## Scope and related work

### What is specific to the result?

GUIDE [1] and the two-dimensional split search in InterpretML [2] allow the same feature to use distinct thresholds across branches. Variance decompositions for a fitted ensemble can use intersections of projected leaves [3]. Here we optimize over the response values at fixed cut geometry. Our lower endpoint also has a maximal-correlation interpretation [4]. The squared norm of the projection of the centered response onto functions of Y is at most one minus the lower endpoint, relative to its original squared norm. With no Z, this maximum is the squared maximal correlation of the pair (A, S) with Y. Functions of A alone are orthogonal to functions of Y and cannot increase it.

The exponential kernel has a precedent in standardized bridge covariance [5]. The probability-gap inequality is the Bernoulli case of a bound in the Hilbert metric [6]. The search uses the linear distance transform [7]. The attribution argument combines hybrid evaluations [8], operator weights [9] and the population interaction formula [10]. We use these ingredients to bound how much changing the routing field can change another field's attribution. No priority claim is made for the underlying split geometry, variance decomposition or linear scan.

### Limitations

Our attribution bounds require independent replacement blocks, exact averaging over player orders and a fixed score. They are integrated statements and do not hold for every individual target. They give no guarantee of causal meaning or human comprehension. Observed feature dependence and arbitrary reuse of fields in later splits both require additional analysis.

### References

[1. Loh. Improving the precision of classification trees. Procedure A.2.](https://pages.stat.wisc.edu/~loh/treeprogs/guide/aoas260.pdf#page=25)

[2. InterpretML 0.5.1. Two-dimensional boosting partition search, lines 305-487.](https://github.com/interpretml/interpret/blob/v0.5.1/shared/libebm/PartitionTwoDimensionalBoosting.cpp#L305-L487)

[3. Horiguchi, Pratola and Santner. Assessing variable activity for Bayesian regression trees.](https://arxiv.org/pdf/2005.13622#page=11)

[4. Calmon et al. Principal inertia components and applications. Theorem 1.](https://arxiv.org/pdf/1704.00820#page=9)

[5. Chicheportiche and Bouchaud. Weighted Kolmogorov-Smirnov test. Sections II-III.](https://arxiv.org/pdf/1207.7308#page=2)

[6. Cohen and Fausti. Hyperbolic contractivity and the Hilbert metric on probability measures.](https://arxiv.org/pdf/2309.02413#page=24)

[7. Felzenszwalb and Huttenlocher. Distance transforms of sampled functions. Algorithm 2.](https://cs.brown.edu/people/pfelzens/papers/dt-final.pdf#page=9)

[8. Owen. Variance components and generalized Sobol indices. Theorem 2.](https://arxiv.org/pdf/1205.1774#page=7)

[9. Lin, Covert and Lee. On the robustness of removal-based feature attributions. Page 29.](https://arxiv.org/pdf/2306.07462#page=29)

[10. Enouen and Liu. A detailed survey of machine learning interpretability. Equations 54-55.](https://www.jmlr.org/papers/volume27/26-1976/26-1976.pdf#page=34)
