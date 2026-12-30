# CycleBoost. Protecting pair splits under fixed label margins

## 1. When do two thresholds justify a split?

A tree can prefer a pair of threshold bits even when every one-bit label count is fixed. We ask how strongly that decision depends on the remaining freedom in the joint table. The answer gives both a split criterion and a rule for shrinking logit jumps.

### Results on 18 binary TabArena tasks

With one configuration, CycleBoost wins 14, 18 and 17 tasks against CatBoost, LightGBM and XGBoost. Its average natural-log loss is 0.296332. All three directional comparisons pass a within-family Holm correction. With all six configurations averaged, the count against CatBoost is nine of eighteen.

The joint accuracy and interpretation criterion fails. Local field contributions reconstruct logits to numerical precision but can be less stable than a competitor's. The nominal pair learner performs slightly better on average than the protected variant. Much of the gain is already present in an axis-only control.

### Mathematical result

A shared integer budget on label exchanges admits an exact convex solution for committed jumps. We derive a sharp bound on the value of refitting after the exchanges. These statements concern a single fixed Newton comparison. This research draft includes ablation results and a separate return to 78 development tasks.

## 2. A level of a Newton tree

Write $F_j$ for the current logit on training row $j$, $p_j$ for its sigmoid and $F_0$ for the log odds of the training class frequency. At the start of each boosting step we set $\gamma=0.05/\sqrt{n}$ and compute

$$
g_j=y_j-p_j-\gamma(F_j-F_0), \qquad h_j=p_j(1-p_j)+\gamma .
$$

All levels of the tree use those same derivatives. A level shares a rule across its active parents. The split in parent $i$ has a right bit $R$ with Hessian fraction $q_i=H_{iR}/H_i$. Uppercase letters denote sums. The leaf increment before shrinkage is $b_i(R-q_i)$. A child needs at least eight rows.

$$
z_i=G_{iR}-q_iG_i,\qquad d_i=\lambda+H_iq_i(1-q_i),\qquad \lambda>0.
$$

The feature $R-q_i$ is orthogonal in the Hessian inner product to constants on the parent. Thus previous increments, constant within this parent, give no cross term. Its squared norm is $d_i-\lambda$. Twice the regularized Taylor improvement at this node is $2b_i z_i-d_i b_i^2$, with maximum $z_i^2/d_i$. An invalid parent contributes zero and remains terminal under this rule.

### Nomination

Maximize the sum of these maxima over thresholds on individual columns. Call the resulting bit $A$ and score $D$. Conditional on $A$, try each binned threshold $B$ of another column and five masks. The masks isolate any of the four cells or select the two off-diagonal cells. Complementation changes the sign of a jump, so no additional diagonal is needed.

For $p$ columns, charge once per level

$$
P=2\log(5\max(1,p-1)).
$$

Only the highest scoring pair is nominated, and only if its nominal gain exceeds $D+P$. This is a fixed complexity charge inherited from study 249. It is not a calibrated test for scanning thresholds. The new decision follows nomination. A refusal returns to the original axis. Lower levels see the actual children.

## 3. What can change inside a parent?

Within one parent, order the threshold cells as $00,01,10,11$. Let $u_c$ and $v_c$ be the counts of positives and negatives. Keep the instances, their logits, and both one-bit tables with the label fixed. Subtracting the horizontal and vertical sum constraints leaves one degree of freedom in the positive counts.

$$
\delta u=s(1,-1,-1,1),\qquad -\min(u_{00},v_{01},v_{10},u_{11})\leq s\leq\min(v_{00},u_{01},u_{10},v_{11}).
$$

Call these limits $\ell_i,U_i$. Any integer in this interval can be realized by changing four labels per unit, choosing distinct rows. Conversely no such table change can use fewer flips. An empty cell blocks all moves. This is a bounded contingency table with unusually simple geometry [2,3].

### Which statistic detects the change?

Let $k_i$ be the inner product of the mask with $(1,-1,-1,1)$. It is zero for either one-bit rule, $1$ or $-1$ for an isolated corner, and $-2$ for the off-diagonal mask. The parent gradient sum stays fixed. The same holds for all Hessians since logits are frozen. Hence the new centered sum is $z_i+k_i s_i$. This remains true with nonconstant logits inside a cell.

Only valid pair parents need to enter the game. Changes elsewhere cannot help when the adversary may use less than its full budget. For $m$ such parents define

$$
S_K=\{s\in\mathbb{R}^m:\ \ell_i\leq s_i\leq U_i,\ \sum_i |s_i|\leq K\},\qquad Z_K=S_K\cap\mathbb{Z}^m.
$$

The integer $K$ couples the parents. A unit spent in one branch becomes unavailable in every other branch. Preserving the table for $A$ makes the nominated axis a fixed comparator. A different threshold on that same column need not keep its score. Repeating the feature search after each perturbation would be a different problem.

## 4. A single set of jumps for all reallocations

Write $Q(b,s)$ for twice the regularized improvement given the jump vector $b$ and exchange counts $s$. We choose the jumps before the label changes are known. The opponent is allowed an integer action after seeing these jumps.

$$
Q(b,s)=\sum_i \{2 b_i(z_i+k_i s_i)-d_i b_i^2\},\qquad W_K=\max_b\min_{s\in Z_K} Q(b,s).
$$

### Theorem 1. Exact commitment value

Let $s^*$ minimize $L(s)=\sum_i(z_i+k_i s_i)^2/d_i$ over $S_K$. Then $W_K=L(s^*)$ and the unique optimal jumps are

$$
b_i^*=(z_i+k_i s_i^*)/d_i .
$$

In particular, $W_K\leq Q(b^*,0)\leq L(0)$. A sufficient and necessary condition for some jumps to beat the fixed axis plus charge under all allowed moves is $W_K>D+P$.

### Proof

Intersect $S_K$ with any orthant and use magnitudes. This gives a box with integer endpoints and one upper bound on the sum. A vertex cannot have two fractional coordinates, since they could move in opposite directions by equal small amounts. One fractional coordinate would imply slack in the sum bound, so it too could move. Thus $S_K$ is the convex hull of $Z_K$. For fixed $b$, linear minimization has the same value over both sets.

For every $b$ the inner minimum is at most $Q(b,s^*)$, which is at most $L(s^*)$ by completing the square. For $b^*$ the first order condition for the continuous minimum gives

$$
Q(b^*,s)-Q(b^*,s^*)=\nabla L(s^*)^\top(s-s^*)\geq 0\quad(s\in S_K).
$$

This proves equality. Strict concavity at $s^*$ gives uniqueness. The clean bounds follow by taking $s=0$ and maximizing at zero. The saddle uses a continuous adverse point. An individual integer best response to $b^*$ need not be a saddle with it.

## 5. Computing and interpreting the solution

For $k_i\neq 0$, let $r_i=|z_i/k_i|$, $w_i=k_i^2/d_i$ and $C_i$ be the capacity toward zero, equal to $-\ell_i$ if $z_i k_i>0$ and $U_i$ otherwise. A move in the other direction cannot improve the minimization, and consumes budget. At zero take no move. In terms of the magnitudes, Theorem 1 becomes

$$
W_K=\min_{0\leq t_i\leq C_i,\ \sum_i t_i\leq K} \sum_i w_i(t_i-r_i)^2 .
$$

Adding a Lagrange multiplier $2\tau$ to the sum constraint leads to the continuous quadratic knapsack formula [4].

$$
t_i^*=\min(C_i,\max(0,r_i-\tau/w_i)),\qquad s_i^*=-\mathrm{sign}(z_i k_i)t_i^* .
$$

Take $\tau=0$ if the unconstrained sum fits. Otherwise solve for total spend $K$ by bisection between zero and $\max_i w_i r_i$. At an interior allocation the scaled absolute jump $|k_i b_i^*|$ equals $\tau$. A saturated cell can force a larger jump. The implementation uses 56 iterations when the budget is positive and binding. The new work after nomination is one pass over the active rows plus at most 56 scans of the parents. The storage added to the solver is linear in the parent count. It never forms a matrix of row pairs.

### The value of one more unit

The continuous budget extension $W(x)$ is nonincreasing and convex. Indeed, each feasible multiplier gives an affine lower bound of slope $-2\tau$, touching at any budget for which it solves the dual. This follows directly by substituting the clipped minimizer. For two consecutive integer budgets with optimal multipliers,

$$
2\tau_{K+1}\leq W_K-W_{K+1}\leq 2\tau_K.
$$

For fixed jumps an independent check sorts the values $2|k_i b_i|$, each repeated up to the capacity in the direction reducing $Q$. Subtract the largest $K$ available costs from the clean value [5]. At $b^*$ this second computation must recover $W_K$.

## 6. The cost of committing before the move

An alternative observer sees an integer redistribution and can refit the jumps. Its worst gain $I_K$ is the minimum of $L$ on $Z_K$. In the magnitude formulation this amounts to integer $t_i$. The saving from incrementing $t_i$ from $j$ to $j+1$ is $w_i(2r_i-2j-1)$. Choose the largest positive remaining saving at most $K$ times, respecting capacities. Since each sequence decreases, the chosen set can always be taken as prefixes. This proves optimality.

### Theorem 2. A sharp bound for every integer budget

For any positive weights, all integer capacities and all centers, define

$$
B_K(w)=\max_{0\leq f_i\leq 1,\ \sum_i f_i\leq K}\sum_i w_i f_i(1-f_i).
$$

Then $0\leq I_K-W_K\leq B_K(w)$. For every weight vector the upper bound is attained for all $K$ simultaneously when every $r_i=1/2$ and every $C_i\geq 1$.

### Proof

Let $f$ be the vector of fractional parts of the continuous optimum $t^*$. Intersect the unit cube with the integer residual budget $K-\sum_i\lfloor t_i^*\rfloor$ and force $f_i=0$ on integral coordinates. By the same vertex argument as in Theorem 1, $f$ is a convex combination of feasible binary vectors. Draw one with those weights and add the floors. The resulting integer allocation respects the budget and the integer capacities, and has expectation $t^*$ [6].

Expanding the squares cancels the linear terms in expectation. The expected increase equals $\sum_i w_i f_i(1-f_i)$ because every coordinate has rounding variance $f_i(1-f_i)$. At least one integer allocation costs no more. The lower bound is by inclusion.

At half centers each integer optimum costs $\sum_i w_i/4$. The continuous optimum is the weighted squared distance of the half vector to the capped simplex. Its minimizer never exceeds one half. Subtracting this distance from the integer value is exactly the maximum defining $B_K$. This also gives a second use for the same projection routine.

## 7. Sharpness with binary labels

For $m>0$ equal weights $w$, averaging the coordinates of a maximizer can only increase the concave objective. Writing $q=\min(K,m/2)$ gives

$$
B_K=w q(1-q/m).
$$

The gap can be positive with one parent. For two identical parents with positive capacity and a single exchange, refitting still obtains the nominal gain at half centers. Committing in advance forces both jumps to zero. A fractional optimum describes uncertainty over which parent will be changed. It need not describe an actual new dataset.

### A realizable half center

Take a parent with equal cell sizes of at least four, constant logits and one positive in each diagonal cell. Both off-diagonal cells have zero positives. For the XOR mask the right Hessian share is one half. Thus $z=-1$, $k=-2$ and $r=1/2$. Moving one unit in the negative direction is feasible. Replicating this parent produces the equal-weight extremum for a fixed proposed mask. This construction concerns the game. It does not assert that a tree search with a positive charge would nominate these weak rules.

### A refinement on the active face

When $\sum_i t_i^*=K$ and $m$ is odd, $\sum_i f_i$ is integral and differs from $m/2$ by at least one half. Weighted Cauchy-Schwarz then yields

$$
I_K-W_K\leq \frac{1}{4}\sum_i w_i-\frac{1}{4\sum_i 1/w_i}.
$$

At half centers with $K=(m-1)/2$, deficits from one half proportional to $1/w_i$ attain equality. This face refinement cannot be imposed at all budgets. With slack, the half vector itself may be feasible.

## 8. Scope of the guarantee

### Choosing the radius

Let $H_{ic}$ denote the sum of Hessians in cell $c$ of valid parent $i$. Use

$$
K=\left\lceil \sqrt{\sum_i \left(\sum_{c=1}^4 H_{ic}^{-1}\right)^{-1}}\ \right\rceil .
$$

An empty cell contributes zero to the outer sum. One motivation is the local quadratic cost of displacing four counts by the same magnitude in opposite directions. A diagonal inverse-variance approximation gives coefficient $\sum_c 1/H_{ic}$. Its reciprocal is a squared scale for that displacement. We sum these squared scales and round up. The use of a common absolute budget, stabilized Hessians and unit multiplier is heuristic. No coverage level is attached to it.

### Learning rate and exact loss

At learning rate $\eta$ the linear term in $Q$ scales by $\eta$ and the quadratic term by $\eta^2$. The worst linear value at $b^*$ is twice the quadratic cost by Theorem 1. Thus the guaranteed improvement, in the same doubled units, is $\eta(2-\eta) W_K$. The clean optimal axis receives the same factor. The decision corresponds to scaling the price by this factor as well.

Fix both proposed logit vectors. Let $D_y$ denote the summed logistic loss of the axis minus that of the pair, with the same incoming predictions. Only the linear term in the labels can change. Preservation of parent and axis totals implies the exact identity

$$
D_{\tilde y}-D_y=\eta\sum_i b_i k_i s_i .
$$

The sorted costs on page 5 therefore also give the worst drop in this exact difference after rescaling by $\eta/2$. Its sign still depends on the nominal logistic difference. The implemented gate compares regularized quadratic scores. It does not recompute the intercept, select a new anchor after an attack, protect later levels or guarantee future test performance.

## 9. Related methods and scope of novelty

Hornung and Boulesteix [1] already used paired threshold decisions including corners and diagonals. The present family of masks is inherited from SharedBoost. Even a retained pair can exploit a main effect. Our criterion does not establish a pure statistical interaction.

With two binary features and the label, the pairwise marginal constraints of Razaviyayn, Farnia and Tse [2] fix exactly the three tables preserved here. Their objective concerns classification under uncertain distributions. We start from observed integer cell counts, charge distance from them and compare two particular updates in a tree. Bounded contingency table moves have a much wider literature [3]. Study 235 used a one-dimensional fiber to test a conditional hypothesis.

### Where the algorithms meet

For fixed jumps we recover a budgeted linear protection calculation [5]. At one unit of symmetric capacity per parent the penalty sums the largest scaled magnitudes. Larger asymmetric capacities repeat the costs and can make the penalty depend on sign. After convexifying the adversary we get a continuous quadratic knapsack [4]. The rounding used in Theorem 2 is a special case of dependent rounding [6]. Pessimistic improvement over a comparator has precedents such as Kouw and Loog [7].

The proposed contribution is the combination of a level-wide exchange game, a fixed axis comparator and a tree update using the same protected jumps, together with a sharp budget-dependent comparison of the two orders of play. The derivations are constructive and use known mathematical tools. We make no priority claim for the primitives or the general theory of quadratic rounding.

### Falsifiable distinction

A higher constant price can also reduce the number of pair splits. It cannot change the relative jump sizes within a level while keeping its rule. A decision-only variant and a jump-only variant isolate the interventions, subject to all downstream changes they cause. We measure both separately.

## 10. Design and data

We took all 18 binary classification tasks in OpenML study 457 [8,9] with 2,000 to 50,000 rows and 4 to 100 input fields. Task definitions and file hashes are catalogued in arena.md. We used the three official outer folds of repeat zero. Each row serves once as a test case. Scores here are for a custom protocol on part of TabArena. They cannot be compared directly to its leaderboard.

### Role separation

We removed exact input matches with the test fold from its training complement before making an internal validation split of roughly one fifth by profile. We fitted numerical encodings on inner training data and checked again for overlapping profiles after conversion to binary32. The test set had priority over validation, then training. Removing overlaps uses test inputs. Neither selection nor encoding uses test labels.

Across 54 splits we removed 8,885 raw matches and 1,046 additional encoded matches. The resulting role counts are 371,712 training, 91,879 validation and 236,761 test observations, counting repeated use across folds. Categorical fields with three to nine observed levels use indicator columns. High-cardinality fields use a rank by training frequency. Unknown levels receive zero. We supply the same matrices to all learners. Native categorical processing could give different results.

### Prior exposure

At least 13 underlying sources appeared in earlier work. Tasks include business records with unclear observation times and datasets with possible dependence between rows. These experiments concern prediction under fixed splits. A task may have little operational validity. The official indices and full size filter limit some discretion but cannot create independent replication.

Separately, 78 exposed tasks from studies 249 to 251 motivated the search for more reliable pair decisions. We revisited them with a single setting. Each of those tasks has one fixed test set and three internal splits. They have no votes in the main comparison.

## 11. Selection and joint criterion

The first CycleBoost configuration has depth 8, learning rate 0.05, jump ridge 6 and at most 128 bins. We use the six configurations in study 249 for the new learner and the ordered proposals there for the other three. All models stop after 50 rounds without a strict validation log loss improvement, with a ceiling of 1,536 rounds. We retain the best prefix and never refit on the validation rows.

### Four required comparisons

First uses the initial configuration on both sides. Mean averages logits of completed proposals under a CPU ceiling on both sides. Direct compares that same CycleBoost average to the single validation winner of each library within the ceiling. Avgfull averages all six logits per side regardless of time. Averages are unweighted.

Each split has a common ceiling equal to the largest cost of completing the first two trials among the four learners. We charge each prefix the maximum cumulative process time of two warmed single-thread passes. All trials were run before applying the ceiling, so these are retrospective allocations. Search includes validation and extraction of validation predictions. It excludes data preparation, compilation, logit pooling, test prediction and attribution. A fixed number of trials does not imply equal computational cost.

### What constitutes success?

Average natural-log losses over test observations, then equally over three splits, then equally over 18 sources. Subtract the rival. Each source casts one vote, with absolute differences up to $10^{-12}$ treated as ties. The two-sided exact sign test removes ties and assumes independent fair signs under the null. It tests direction, not the size of the mean.

All twelve comparisons require a negative mean, at least ten wins, Holm-adjusted $p\leq 0.05$ within their respective triples, no larger mean field fraction and no lower mean fixed-baseline signed retention. The latter two descriptive endpoints are defined on page 18. We also show Holm across all twelve. The local protocol and decision hashes precede selection and external evaluation respectively. They lack independent timestamps.

## 12. Performance against the three libraries

Differences are CycleBoost minus the comparator. W, T and L count wins, ties and losses. Each row gives the source mean and median paired log loss differences. Holm adjusts within each three-rival family.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.002795 | -0.001605 | 14 | 0 | 4 | 0.03088 |
| LightGBM | first | -0.005726 | -0.003391 | 18 | 0 | 0 | 0.00002 |
| XGBoost | first | -0.006802 | -0.004484 | 17 | 0 | 1 | 0.00029 |
| CatBoost | mean | -0.003676 | -0.002141 | 14 | 0 | 4 | 0.09265 |
| LightGBM | mean | -0.002996 | -0.001737 | 13 | 0 | 5 | 0.09625 |
| XGBoost | mean | -0.003423 | -0.002242 | 14 | 0 | 4 | 0.09265 |
| CatBoost | direct | -0.003652 | -0.002722 | 14 | 0 | 4 | 0.06177 |
| LightGBM | direct | -0.002914 | -0.001010 | 13 | 0 | 5 | 0.09625 |
| XGBoost | direct | -0.003124 | -0.002752 | 15 | 0 | 3 | 0.02261 |
| CatBoost | avgfull | -0.000668 | +0.000008 | 9 | 0 | 9 | 1.00000 |
| LightGBM | avgfull | -0.002939 | -0.001900 | 12 | 0 | 6 | 0.47577 |
| XGBoost | avgfull | -0.003366 | -0.001613 | 14 | 0 | 4 | 0.09265 |

### Where the advantage persists

The mean is favorable in all twelve comparisons. Under a single configuration all three comparisons meet the predeclared loss requirements. Under the common CPU ceiling, the average wins 13 or 14 sources against the corresponding averages. None of those three adjusted tests passes at 0.05. Against single validation winners, only XGBoost passes.

The smallest average advantage is 0.000668 against the full CatBoost average. Here the median difference is slightly positive. Nine sources favor each method. The average over six proposals brings CatBoost closer even though its search costs more CPU time on this machine.

### Joint assessment

Four of twelve comparisons pass the directional, mean and within-family testing criteria together. None passes both explanation conditions as well. Insufficient evidence of a difference cannot establish equivalence. A positive joint conclusion would require every comparison to pass.

## 13. Predictive scores and training time

The table gives source means of log loss, area under the ROC curve, Brier score, number of trees deployed and charged search CPU seconds per split. Cycle denotes CycleBoost. Best selects one validation winner under the same ceiling as Mean.

| Model | Rule | Log loss | AUC | Brier | Trees | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle | first | 0.296332 | 0.842513 | 0.091300 | 319.8 | 2.635 |
| CatBoost | first | 0.299127 | 0.841354 | 0.092168 | 211.0 | 6.640 |
| LightGBM | first | 0.302058 | 0.836755 | 0.092791 | 145.7 | 0.359 |
| XGBoost | first | 0.303134 | 0.835761 | 0.093297 | 152.6 | 0.661 |
| Cycle | mean | 0.295435 | 0.842688 | 0.091022 | 1053.8 | 6.203 |
| CatBoost | mean | 0.299112 | 0.841012 | 0.092141 | 444.5 | 10.654 |
| LightGBM | mean | 0.298432 | 0.840169 | 0.091871 | 810.5 | 1.374 |
| XGBoost | mean | 0.298858 | 0.839866 | 0.092024 | 813.4 | 2.157 |
| Cycle | best | 0.295982 | 0.841756 | 0.091147 | 230.5 | 6.203 |
| CatBoost | best | 0.299087 | 0.841355 | 0.092095 | 189.0 | 10.654 |
| LightGBM | best | 0.298350 | 0.839193 | 0.091972 | 142.7 | 1.374 |
| XGBoost | best | 0.298559 | 0.838908 | 0.091887 | 159.0 | 2.157 |
| Cycle | avgfull | 0.295492 | 0.842778 | 0.091074 | 1510.3 | 8.821 |
| CatBoost | avgfull | 0.296160 | 0.843124 | 0.091289 | 1087.1 | 15.371 |
| LightGBM | avgfull | 0.298432 | 0.840169 | 0.091871 | 810.5 | 1.374 |
| XGBoost | avgfull | 0.298858 | 0.839866 | 0.092024 | 813.4 | 2.157 |

The CPU-limited CycleBoost average has the lowest mean log loss among these rows. Its mean AUC is 0.842688. The full CatBoost average reaches 0.843124, showing that the ranking depends on the metric. No rule was chosen by these external results.

### Deployment costs

Across the first configurations, scoring an entire test fold takes about 60 ms of process time for CycleBoost versus 3, 41 and 14 ms for CatBoost, LightGBM and XGBoost. Computing grouped contributions for 32 queries and eight references takes about 35, 95, 197 and 56 ms respectively. These measurements include different prediction and explanation implementations. They exclude mixture assembly, and short intervals can fall below timer resolution.

## 14. How the tasks differ

First and Mean give CycleBoost losses. The three differences compare Mean to each library's single validation winner under the common ceiling. A negative value favors CycleBoost. Names refer to the OpenML identifiers in arena.md.

| Source | First | Mean | v Cat | v Light | v XGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| amazon | 0.19407 | 0.19514 | +0.00454 | +0.00096 | -0.00412 |
| bankchurn | 0.33174 | 0.33010 | -0.00355 | -0.00085 | -0.00180 |
| bankmarketing | 0.30198 | 0.30198 | -0.00061 | +0.00002 | -0.00037 |
| campaign | 0.27024 | 0.26816 | -0.01140 | -0.00698 | -0.00473 |
| churn | 0.16391 | 0.16027 | +0.00020 | -0.00070 | -0.00167 |
| coil | 0.20446 | 0.20470 | +0.00011 | +0.00280 | +0.00112 |
| coupon | 0.50785 | 0.50580 | +0.00117 | -0.01177 | -0.00879 |
| credit | 0.42729 | 0.42669 | -0.00158 | -0.00108 | -0.00311 |
| hazelnut | 0.22054 | 0.21553 | -0.02583 | -0.01607 | -0.01649 |
| heloc | 0.55407 | 0.55317 | -0.00339 | -0.00553 | +0.00180 |
| jm1 | 0.43904 | 0.43833 | -0.00340 | -0.00215 | -0.00239 |
| jobchange | 0.43536 | 0.43544 | -0.00316 | +0.00083 | -0.00106 |
| naticus | 0.14949 | 0.14849 | -0.00004 | -0.00782 | -0.00451 |
| polish | 0.10535 | 0.10543 | -0.00736 | -0.00116 | -0.00353 |
| seismic | 0.21115 | 0.21113 | -0.00246 | -0.00094 | -0.00472 |
| shipping | 0.50530 | 0.50486 | -0.00276 | +0.00166 | +0.00156 |
| shoppers | 0.22740 | 0.22702 | -0.00354 | -0.00007 | -0.00010 |
| taiwan | 0.08474 | 0.08563 | -0.00269 | -0.00362 | -0.00333 |

### Influence of one source

The largest first-configuration improvements against all three libraries occur on hazelnut. Against CatBoost the improvement there is 0.020814. Against LightGBM and XGBoost it is 0.024071 and 0.027636. The first-configuration loss is higher than CatBoost on amazon, churn, coupon and naticus. Only churn favors XGBoost in this comparison.

The direct comparison differs. On coil the CPU-limited average loses to every single validation winner. On coupon it beats LightGBM and XGBoost while losing to CatBoost. A mean across heterogeneous tasks is a limited guide to which learner will win on a specific new table.

## 15. Sensitivity to sources and clocks

Low and High bracket all mean differences after omitting any one or any two sources. The final column adjusts the twelve original sign tests together.

| Rival | Rule | Low 1 | High 1 | Low 2 | High 2 | Holm 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.003163 | -0.001735 | -0.003562 | -0.001074 | 0.27795 |
| LightGBM | first | -0.006046 | -0.004647 | -0.006377 | -0.004163 | 0.00009 |
| XGBoost | first | -0.007281 | -0.005576 | -0.007662 | -0.004491 | 0.00159 |
| CatBoost | mean | -0.004068 | -0.002397 | -0.004418 | -0.001573 | 0.27795 |
| LightGBM | mean | -0.003255 | -0.002046 | -0.003532 | -0.001727 | 0.38501 |
| XGBoost | mean | -0.003765 | -0.002409 | -0.004069 | -0.001766 | 0.27795 |
| CatBoost | direct | -0.004134 | -0.002347 | -0.004465 | -0.001781 | 0.27795 |
| LightGBM | direct | -0.003250 | -0.002140 | -0.003557 | -0.001538 | 0.38501 |
| XGBoost | direct | -0.003414 | -0.002338 | -0.003725 | -0.001935 | 0.07538 |
| CatBoost | avgfull | -0.001139 | +0.000263 | -0.001374 | +0.000643 | 1.00000 |
| LightGBM | avgfull | -0.003192 | -0.001986 | -0.003456 | -0.001663 | 0.47577 |
| XGBoost | avgfull | -0.003704 | -0.002349 | -0.004008 | -0.001702 | 0.27795 |

Only the full average against CatBoost can reverse its mean sign after either deletion exercise. With a single Holm correction across all twelve, only the first comparisons against LightGBM and XGBoost pass.

### Reallocating using one timing pass

| Rival | Rule | First CPU | W | Second CPU | W |
| --- | ---: | ---: | ---: | ---: | ---: |
| CatBoost | mean | -0.003658 | 14 | -0.003691 | 14 |
| LightGBM | mean | -0.002989 | 13 | -0.003013 | 13 |
| XGBoost | mean | -0.003415 | 14 | -0.003439 | 14 |
| CatBoost | direct | -0.003602 | 14 | -0.003668 | 14 |
| LightGBM | direct | -0.002907 | 13 | -0.002931 | 13 |
| XGBoost | direct | -0.003117 | 15 | -0.003141 | 15 |
| CatBoost | standard | -0.003113 | 13 | -0.003142 | 13 |
| LightGBM | standard | -0.002418 | 10 | -0.002405 | 9 |
| XGBoost | standard | -0.002628 | 14 | -0.002615 | 14 |

Each CPU column gives the resulting mean loss difference. W counts sources won. The two passes give identical win counts in Mean and Direct. Standard, the comparison of two validation winners, goes from ten to nine wins against LightGBM. The two timings do not cover changes of hardware or thread count.

## 16. Selection and trial counts

Standard compares validation winners under the ceiling. Three and Full choose among three or six trials. Avgthree averages three. Each table of tests has a separate Holm correction.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | standard | -0.003105 | -0.002040 | 13 | 0 | 5 | 0.19250 |
| LightGBM | standard | -0.002367 | -0.000201 | 9 | 0 | 9 | 1.00000 |
| XGBoost | standard | -0.002577 | -0.001520 | 14 | 0 | 4 | 0.09265 |

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | three | -0.002049 | -0.000959 | 12 | 0 | 6 | 0.71365 |
| LightGBM | three | -0.006134 | -0.005345 | 16 | 0 | 2 | 0.00787 |
| XGBoost | three | -0.006872 | -0.004422 | 18 | 0 | 0 | 0.00007 |
| CatBoost | full | -0.001621 | -0.000300 | 11 | 0 | 7 | 0.96136 |
| LightGBM | full | -0.002582 | -0.000211 | 10 | 0 | 8 | 0.96136 |
| XGBoost | full | -0.002792 | -0.001541 | 15 | 0 | 3 | 0.03769 |
| CatBoost | avgthree | -0.002111 | -0.001566 | 13 | 0 | 5 | 0.38501 |
| LightGBM | avgthree | -0.006230 | -0.004948 | 17 | 0 | 1 | 0.00116 |
| XGBoost | avgthree | -0.006731 | -0.003980 | 17 | 0 | 1 | 0.00116 |

### Averaging versus choosing

For each learner, subtract its validation winner's test loss from its own logit average's test loss under the same CPU ceiling.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle | best | -0.000547 | -0.000903 | 15 | 0 | 3 | 0.03015 |
| CatBoost | best | +0.000025 | -0.000406 | 12 | 0 | 6 | 0.71365 |
| LightGBM | best | +0.000082 | +0.000026 | 9 | 0 | 9 | 1.00000 |
| XGBoost | best | +0.000299 | -0.000152 | 10 | 0 | 8 | 1.00000 |

Averaging wins on 15 sources for CycleBoost. Its mean reduction of 0.000547 passes the four-way adjustment.

| Model | Rule | Trials | Six | Cap | Flip | CPU | Left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle | mean | 4.37 | 23 | 11 | 6 | 6.203 | 4.754 |
| CatBoost | mean | 2.31 | 3 | 43 | 3 | 10.654 | 0.303 |
| LightGBM | mean | 6.00 | 54 | 0 | 0 | 1.374 | 9.582 |
| XGBoost | mean | 6.00 | 54 | 0 | 0 | 2.157 | 8.800 |

Trials is the mean prefix length. Six, Cap and Flip count splits with all trials affordable, the cost-setting learner and a different prefix between timings. CPU and Left give mean charged and unused seconds.

## 17. What does the game change?

All variants here use one configuration. Common allows a nominal pair, Axis forbids pairs, Veto changes only adoption and Clip only jumps. One sets $K=1$. Double uses a doubled price and no protection. Mass is the fraction of fields needed to carry 90 percent of attribution mass. Fixed and Free measure signed top-three retention.

| Model | Log loss | CPU | Mass | Fixed | Free |
| --- | ---: | ---: | ---: | ---: | ---: |
| cycle | 0.296332 | 2.635 | 0.4219 | 0.4653 | 0.3038 |
| common | 0.296214 | 2.661 | 0.4238 | 0.4705 | 0.3015 |
| axis | 0.296789 | 1.074 | 0.4216 | 0.4716 | 0.3177 |
| veto | 0.296467 | 2.656 | 0.4207 | 0.4855 | 0.3183 |
| one | 0.296362 | 2.723 | 0.4245 | 0.4676 | 0.3102 |
| clip | 0.296109 | 2.644 | 0.4227 | 0.4659 | 0.2986 |
| double | 0.296520 | 2.738 | 0.4230 | 0.4745 | 0.3154 |

### Paired tests against the protected update

The differences below subtract each control from CycleBoost. The six sign tests form one secondary family.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| common | ablation | +0.000118 | +0.000065 | 8 | 0 | 10 | 1.00000 |
| axis | ablation | -0.000457 | -0.000106 | 11 | 1 | 6 | 1.00000 |
| veto | ablation | -0.000135 | -0.000048 | 9 | 1 | 8 | 1.00000 |
| one | ablation | -0.000030 | -0.000013 | 9 | 0 | 9 | 1.00000 |
| clip | ablation | +0.000223 | +0.000154 | 8 | 0 | 10 | 1.00000 |
| double | ablation | -0.000187 | -0.000081 | 10 | 1 | 7 | 1.00000 |

Clip has the lowest mean loss on this table. It wins ten sources against CycleBoost, as does Common. None of the six comparisons separates the methods statistically. A post hoc diagnostic gives the axis control alone 13, 15 and 16 wins over the three library first configurations. The reduction from Axis to CycleBoost is only 0.000457 compared with 0.002795 from CatBoost to CycleBoost.

The results do not isolate an accuracy benefit of robust adoption. Selecting Clip by this table would turn an ablation into a new hypothesis requiring an independent test.

## 18. Field contributions and stability

For each of 32 test queries per split, replace whole fields by their reference values. The game is the resulting logit as a function of the retained fields. Shapley values average marginal effects over field orders. A field that appears twice enters only once. We average over four training references and use four others for sensitivity. Logit mixtures use the same weights for contributions. No causal interpretation follows.

| Model | Rule | Mass | Share | Signed | Fixed | Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle | first | 0.4219 | 0.5872 | 0.5733 | 0.4653 | 0.3038 |
| CatBoost | first | 0.4785 | 0.5752 | 0.5602 | 0.4711 | 0.3113 |
| LightGBM | first | 0.4173 | 0.5899 | 0.5712 | 0.4497 | 0.2847 |
| XGBoost | first | 0.4201 | 0.5910 | 0.5721 | 0.4647 | 0.3061 |
| Cycle | mean | 0.4274 | 0.5856 | 0.5706 | 0.4520 | 0.3125 |
| CatBoost | mean | 0.4753 | 0.5745 | 0.5594 | 0.4774 | 0.3229 |
| LightGBM | mean | 0.4199 | 0.6144 | 0.5957 | 0.4959 | 0.3466 |
| XGBoost | mean | 0.4200 | 0.6157 | 0.5986 | 0.4942 | 0.3414 |
| Cycle | best | 0.4270 | 0.5797 | 0.5675 | 0.4624 | 0.3166 |
| CatBoost | best | 0.4784 | 0.5772 | 0.5629 | 0.4543 | 0.3044 |
| LightGBM | best | 0.4072 | 0.6046 | 0.5889 | 0.4711 | 0.3299 |
| XGBoost | best | 0.4107 | 0.6092 | 0.5926 | 0.4740 | 0.3235 |
| Cycle | avgfull | 0.4252 | 0.5926 | 0.5754 | 0.4578 | 0.3090 |
| CatBoost | avgfull | 0.4633 | 0.5910 | 0.5793 | 0.5104 | 0.3397 |
| LightGBM | avgfull | 0.4199 | 0.6144 | 0.5957 | 0.4959 | 0.3466 |
| XGBoost | avgfull | 0.4200 | 0.6157 | 0.5986 | 0.4942 | 0.3414 |

Mass measures the smallest field fraction covering 90 percent of absolute contributions, using all fields at zero mass. Share and Signed measure top-three overlap with the reserve set, ignoring and requiring signs. Fixed and Free require the signed set to persist under every transfer of up to 10 percent of the weight to the reserve, with each weight in $[0,1/4]$. Fixed preserves the model's own baseline logit. Free drops that constraint.

For First, CycleBoost needs fewer fields than CatBoost but more than LightGBM or XGBoost. Its Fixed score falls below CatBoost. For Mean, all three libraries retain more triples. Across the seven CycleBoost policies, the largest logit reconstruction discrepancy is below $4.3\cdot 10^{-14}$. Exact computation alone does not ensure a stable explanation.

## 19. What grew inside the trees?

We count all deployed internal nodes across 54 fits per first configuration. Grow counts pair nodes with at least one internal child. Levels counts levels that use a pair. Multi counts levels using that pair at two or more parents.

| Model | Nodes | Pairs | XOR | Grow | Levels | Multi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cycle | 941667 | 27768 | 7619 | 20122 | 4361 | 3193 |
| common | 937487 | 89531 | 47763 | 51116 | 8303 | 6745 |
| axis | 872700 | 0 | 0 | 0 | 0 | 0 |
| veto | 921638 | 27489 | 8553 | 19462 | 4188 | 3055 |
| one | 939555 | 61751 | 27094 | 38099 | 6689 | 5288 |
| clip | 940822 | 98037 | 54096 | 56048 | 8994 | 7338 |
| double | 958254 | 15654 | 5306 | 11375 | 2793 | 1898 |

Of 27,768 pair nodes in CycleBoost, 20,122 have a subsequent split and 7,619 use XOR. A pair directs later growth, rather than adding a term at the end of a tree. The split is shared by all eligible parents of the level. This constraint can prevent different branches from expressing distinct local interactions.

### Proposals and protected updates

| Model | Proposals | Veto | Budget | Jumps | Used | Margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cycle | 10491 | 6130 | 47523 | 4957 | 46022.5 | 101116.99 |
| common | 8303 | 0 | 38199 | 0 | 36836.3 | 77445.35 |
| axis | 0 | 0 | 0 | 0 | 0.0 | 0.00 |
| veto | 10236 | 6048 | 46328 | 0 | 44851.0 | 99532.24 |
| one | 9230 | 2541 | 9230 | 6819 | 8503.2 | 123635.28 |
| clip | 8994 | 0 | 41845 | 16560 | 40470.2 | 76823.87 |
| double | 2793 | 0 | 13297 | 0 | 12452.4 | 69888.63 |

Budget and Used sum integer budgets and continuous spending over proposals. Jumps counts changed jumps actually deployed. Margin sums protected gain minus the price and the anchor score for accepted rules, even for controls that ignore this test. Each trajectory makes its own nominations.

CycleBoost rejects 6,130 of 10,491 nominees and alters 4,957 individual jumps on retained levels. Double uses fewer pair nodes, while Clip uses more than Common. These totals reflect feedback from routed observations, updated logits and different stopping points. They do not measure a causal effect holding all subsequent trees fixed.

## 20. Does the numerical protection hold?

An independent traversal rebuilds the threshold tables in the first tree of every first-configuration CycleBoost fit. At the initial logit the centered sum is the right positive count minus its proportional share of parent positives. The audit obtains curvature from counts, sweeps projection breakpoints instead of bisecting, and compares jumps with the differences of stored child values divided by the learning rate.

### Observed decisions

There are 263 nominated levels, including 41 XOR proposals. A total of 197 levels pass the gate. Across all proposals the largest difference between the saddle value and the independently sorted integer response to committed jumps is below $4.6\cdot 10^{-13}$. The largest discrepancy on a deployed protected jump is below $1.2\cdot10^{-11}$. The largest absolute difference between a reconstructed gain or spend and the corresponding log entry is below $1.5\cdot10^{-8}$.

The refitting gap exceeds $10^{-8}$ in 66 cases. Its mean across all 263 is 0.007550. No decision reverses if the refitted value replaces the commitment value in this audit. The largest gap occurs on credit, third fold, depth index seven. A 73-parent XOR with budget ten scores 42.363 under commitment and 42.621 under refitting, both below the required 54.443. The theorem distinguishes two genuinely different scores, but their decision impact here is limited.

### Exhaustive checks

We enumerated 1,296 labeled tables with cell sizes up to two, including empty cells. For 144 seeded random games with up to five parents and five budgets each, enumeration covered 15,431 feasible integer moves counting repeated appearances under different budgets. The tests check both orders of play and the rounding bound, including equality cases. Small grouped Shapley games are also checked directly against all coalitions.

The 1,620 validation trajectories were computed twice. External evaluation refits every proposal and verifies the validation hashes before loading the test partition for that job. A separate replay checks all recorded fields except time.

## 21. Revisiting the development panel

The earlier 78 tasks helped generate the hypothesis. In these records, the relative improvement over the best axis was more informative about test differences than the frequency of pair splits. Study 252 recovered both historic controls for all 234 internal splits, matching the validation trajectory, retained length, tree digest and validation and test logits by digest. It fitted CycleBoost separately at the first setting.

### Development results

The table gives CycleBoost minus each comparator, averaged over three internal splits and then over tasks. Shared denotes the original axis-only model. A smaller Mass and larger Fixed or Free are preferable.

| Rival | Mean | W | T | L | Mass | Fixed | Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | -0.001417 | 45 | 5 | 28 | +0.0082 | +0.0013 | +0.0013 |
| common | -0.000080 | 32 | 1 | 45 | -0.0049 | -0.0009 | -0.0032 |
| CatBoost | -0.001794 | 47 | 0 | 31 | -0.0558 | +0.0200 | +0.0280 |
| LightGBM | -0.007250 | 58 | 0 | 20 | -0.0081 | +0.0304 | +0.0251 |
| XGBoost | -0.008739 | 59 | 0 | 19 | -0.0224 | +0.0314 | +0.0202 |

The overall mean log loss is 0.457010. Against Common the mean change is only -0.000080 and 45 tasks favor Common. Differences by series are -0.000110, -0.000304 and +0.000121 in chronological order. In combination with the main panel there is no consistent evidence for an added benefit of the robust gate.

### Limits of transfer

The library differences in mean loss all favor CycleBoost. It wins 47 of 78 tasks against CatBoost, giving an unadjusted two-sided sign test of 0.0888. Comparisons against LightGBM and XGBoost give 58 and 59 wins. The average field fraction and both signed stability summaries favor CycleBoost over all three on these development records. That pattern does not persist in the 18-task study.

Each of the three older splits shares its test rows with the other two. They do not triple the number of tasks. We neither pool these results with the newer panel nor assign a confirmatory interpretation to them.

## 22. Conclusions and open problems

### A predictive result with qualifications

The one-configuration result warrants follow-up. Against each of the three libraries it has lower mean log loss and more wins under its prespecified three-way correction. Two comparisons remain significant under twelve-way correction. This is a result for the specified proposal lists, data transformations and binary tasks. Speed differs substantially. The six-trial comparison with CatBoost is evenly split by task. Neither general superiority nor interpretation parity follows.

### A limit of greedy nomination

On independent fair bits consider the disjunction of two disjoint XOR terms. Individual bits all have zero root signal. A tie can select the first bit and recover the first parity. In its negative child only the second parity matters. A shared zero-score tie can again select the first bit, missing the remaining pair. The regression test records this failure. A separate example recovers an XOR followed by an imbalanced third bit that reverses its meaning. Efficient nomination of a second, disjoint pair is a different issue from protecting a given proposal.

### What the mathematics supports

Protection against fixed-margin exchanges has an exact rule, a sharp comparison with refitting, and verifiable limits. No accuracy gain over nominal pair growth has been established. A useful next test would compare more than one anchor with a fixed search budget, then separate two explanations for the predictive result. One is the centered, regularized axis update already shared by the controls. The other is conditional routing by multiple bits. The observed performance of Clip motivates a jump-only arm.

Independent sources, wider tuning budgets, native categorical baselines, larger samples and user studies of interpretation would materially change the evidence. The two orders of the local game and the empirical performance question should remain separate claims.

## 23. Sources and reproduction

### Prior work

[1. Hornung and Boulesteix. Interaction Forests, section 3.2.4 and Figure 1 (2021).](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=9)

[2. Razaviyayn, Farnia and Tse. Discrete Renyi Classifiers, equation (1) (2015).](https://papers.nips.cc/paper_files/paper/2015/file/f4a4da9aa7eadfd23c7bdb7cf57b3112-Paper.pdf#page=3)

[3. Rapallo and Yoshida. Markov bases and subbases for bounded contingency tables, Theorem 3 (2010).](https://arxiv.org/pdf/0905.4841#page=15)

[4. Kiwiel. Breakpoint Searching Algorithms for the Continuous Quadratic Knapsack Problem (2002).](https://rcin.org.pl/Content/139441/PDF/RB-2002-77.pdf#page=4)

[5. Bertsimas and Sim. The Price of Robustness, Proposition 1 (2004).](https://web.mit.edu/~dbertsim/www/papers/melvyn/The-Price-Of-Robustness-OR52.pdf#page=3)

[6. Gandhi et al. Dependent Rounding and its Applications to Approximation Algorithms, P1 and P2 (2006).](https://www.cs.umd.edu/~srin/PDF/2006/depround-jou.pdf#page=1)

[7. Kouw and Loog. Target contrastive pessimistic risk for robust domain adaptation (2017).](https://arxiv.org/pdf/1706.08082#page=8)

### Benchmark and artifacts

[8. TabArena. Benchmark design and outer folds, NeurIPS Datasets and Benchmarks (2025).](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf#page=6)

[9. OpenML. Study 457, task and dataset identifiers.](https://www.openml.org/api/v1/json/study/457)

[BoostPaths. Study 252 code, reports, interactive examples and results archive.](https://github.com/AdamCage/BoostPaths/releases/tag/v0.83.0)

[Data provenance, task cards and exclusions by fold.](https://github.com/AdamCage/BoostPaths/blob/v0.83.0/research/gate252/arena.md)

[Reproduction commands for the package and full training runs.](https://github.com/AdamCage/BoostPaths/blob/v0.83.0/research/gate252/reproduce.md)

The offline verifier recomputes summaries and checks file hashes. It does not fit models. Full training needs the source data. The release includes aggregate results and digests, with no row-level predictions.
