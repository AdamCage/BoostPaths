# What can a binary split hide? Sharp bounds for regularized tree nodes

## A four-cell question

Two threshold tests make four cells. A decision tree often has room for only two children. How much of the variation in these cells must the best binary split recover?

### Abstract

We bound the dispersion of cell means in terms of regularized Newton scores. For a known mean and ordered masses we find the largest dispersion under a common score cap. For an unknown mean and masses above a given floor we determine the sharp ratio of dispersion to an adjusted score. The latter problem has a linear-time solution. With positive ridge its worst case can occur when the best split ties the parent. Conversely, for at least three cells, a centered profile maximizes dispersion at a fixed absolute cap.

The construction uses increments of a concave function. The mass constraint forces a sequence of gaps at the boundary. All other gaps are equal in a transformed coordinate. Without regularization, if each of four cells has at least one tenth of the mass, the best split explains at least half the dispersion. Equality is possible.

### A consequence for boosting

We implement the competition between a threshold, four corners and a diagonal inside every node of a single sequence of trees. Each test can be followed by different tests in each child. On three new numerical tasks we compare the method with its axis-only control and three tuned libraries. The bound concerns a single training step. Generalization and the stability of explanations require separate measurements.

### Scope

The split shapes already appear in Interaction Forests [1]. The unregularized fixed-mass calculation has a close antecedent in Klusowski [2]. We focus on the joint effect of an unknown node mean, per-leaf regularization and a minimum cell mass, and on how to test the resulting bounds in actual trees.

## A split and a constant pay different penalties

### Setup

Consider $k\geq 2$ cells with positive Hessian sums $H_i$ and negative gradient sums $G_i$. Write $H=\sum_i H_i$. Leaf contributions are scored as in second-order tree boosting [3]. We divide twice the quadratic improvement over zero by $H$. Write

$$
p_i=H_i/H,\quad y_i=G_i/H_i,\quad \rho=\lambda/H,\quad \mu=\sum_i p_i y_i.
$$

The symbol $y_i$ denotes a cell mean, which can be any real number in the optimization below. It need not be a label. A subset of mass $t$ and normalized gradient sum $s$ gives the split score $Q$. The constant response receives score $P$.

$$
Q=\frac{s^2}{t+\rho}+\frac{(\mu-s)^2}{1-t+\rho},\qquad P=\frac{\mu^2}{1+\rho}.
$$

Write $U$ for an upper bound on $P$ and on every nontrivial subset score. The smallest such bound is the larger of the parent score and the best split score. We ask how large the dispersion $E$ can be.

$$
D=1+2\rho,\qquad M=U-\mu^2/D,\qquad E=\sum_i p_i(y_i-\mu)^2.
$$

When $\rho=0$, the smallest $M$ is the best between-group variance. At positive ridge, $M$ exceeds $U-P$ by $\mu^2\rho/((1+\rho)D)$. Confusing these denominators would imply that tied splits force equal means. Section 4 shows why this fails.

### A restriction on every subset

Completing the square gives an equivalent condition for $Q\leq U$.

$$
\left|s-\frac{\mu(t+\rho)}{D}\right|\leq\sqrt{M}\, f(t),\qquad
f(t)=\sqrt{\frac{(t+\rho)(1+\rho-t)}{D}} .
$$

Since $U\geq P$, we have $M\geq0$. If $M=0$, the singleton inequalities imply $y_i=\mu$ for all cells. For the ratio $E/M$ we assume $M>0$. The optimization here is over real aggregates. Binary labels on a finite sample may restrict the attainable values further.

## The exact bound for ordered cell masses

Order the cells so that $y_1\leq\cdots\leq y_k$. Let $t_j$ be the cumulative mass through cell $j$, including $t_0=0$ and $t_k=1$. Define

$$
b(t)=\sqrt{M} f(t)+\frac{\mu\rho}{D}(2t-1)\quad (0<t<1),\qquad b(0)=b(1)=0.
$$

### Theorem 1. Fixed masses, order and mean

The largest dispersion compatible with the bound $U$ is

$$
B=\sum_{i=1}^{k}\frac{(b(t_i)-b(t_{i-1}))^2}{p_i}.
$$

Every prefix split attains $U$ at the maximizing profile. For unordered fixed masses one may maximize this expression over their orders.

### Proof

Applying the subset bound to prefixes gives

$$
d_j=\sum_{i\leq j}p_i(\mu-y_i)\leq b(t_j).
$$

Equality holds at the endpoints. Write $\Delta b_i=b(t_i)-b(t_{i-1})$. Summation by parts, monotonicity and Cauchy-Schwarz give

$$
E=\sum_{j<k}d_j(y_{j+1}-y_j)\leq\sum_i\Delta b_i(\mu-y_i)\leq\sqrt{BE}.
$$

Concavity of $f$ follows by differentiation. Both one-sided endpoint limits of the interior expression for $b$ are nonnegative since $\sqrt{M}f(0)\geq|\mu|\rho/D$. Lowering these limits to zero preserves concavity. Thus $y_i=\mu-\Delta b_i/p_i$ is nondecreasing. Its weighted mean is $\mu$, its energy is $B$ and its prefix deficits are exactly $b(t_j)$.

For any subset of mass $t$, its deficit is at most that of the fractional prefix of mass $t$. This follows by assigning mass first to the largest values of $\mu-y_i$. The fractional prefix deficit interpolates the adjacent knot values linearly, so concavity bounds it by $b(t)$. Applying the same argument to the complement gives the other side of the absolute-value bound. All subsets are feasible. Each proper prefix saturates the lower endpoint for $s$, giving score $U$. This proves the claim.

The proof also works if only ordered prefix constraints are imposed. The extremizer automatically satisfies all other constraints. At zero ridge it recovers the finite sum in [2, Appendix A] after normalization.

## An unknown mean and a sharp stopping case

### Theorem 2. Maximizing over the mean

Fix $M>0$ and $\rho>0$. Over the possible means, the largest $B/M$ for any given ordered masses occurs at one of two endpoints. At either endpoint $U=P$. If reversing the masses is allowed, it is enough to use the positive endpoint.

### Proof

Put $c=f(0)^2=\rho(1+\rho)/D$ and introduce the signed parameter

$$
\theta=\frac{\mu\rho}{D\sqrt{Mc}},\qquad -1\leq\theta\leq1 .
$$

This interval is equivalent to $M+\mu^2/D\geq P$. At every interior knot, the normalized height $b/\sqrt{M}$ is $f(t)+\theta\sqrt{c}(2t-1)$. Both endpoint heights stay zero. Consequently $B/M$ is a sum of squares of affine functions of $\theta$ with positive weights. Convexity reduces the maximum to either endpoint. Exchanging the endpoints corresponds to reversing the masses, since $f(1-t)=f(t)$.

For $\theta=1$, the mean is $\sqrt{M(1+\rho)D/\rho}$. Substitution gives $P=U$. The profile in Theorem 1 has positive dispersion, yet no binary split strictly improves on the constant. The same argument applies for fixed $U>0$ when maximizing the ratio, by homogeneity. At $\rho=0$ the dependence on the mean vanishes.

If the goal were instead to maximize absolute dispersion at fixed $U$, the denominator would change. For a fixed order write $B/M=A+2b_1\theta+c_1\theta^2$ and $q=(1+\rho)/\rho$. Divide this polynomial by $1+q\theta^2$ to obtain $B/U$. Test both endpoints and the interior zeros of $b_1+(c_1-qA)\theta-qb_1\theta^2$ unless this derivative numerator vanishes identically.

### A numerical example

Take four equally weighted cells, $\rho=0.1$ and $M=1$. The extremal mean is $\sqrt{13.2}$. The cap and parent scores are both 12. The attainable dispersion is about 2.36985. All three sorted prefix splits tie the constant. The other four scores are at most 12.

This is a property of the cost of fitting two penalized leaves. A zero gain alone cannot bound dispersion by a finite multiple of the gain. Scores are computed before damping, clipping or learning-rate adjustments. The theorem does not impose a lower bound on the loss decrease achieved by the deployed tree.


## The effect of a minimum cell mass

Now assume only $p_i\geq\alpha$ with $0<\alpha\leq1/k$. We optimize over the masses as well. Define $z(t)$ and the positive gap $d_i$ between neighboring transformed knots by

$$
z(t)=\log\frac{t+\rho}{1-t+\rho},\qquad d_i=z(t_i)-z(t_{i-1}),\qquad g(d)=\tanh(d/4).
$$

For zero ridge only interior gaps will be needed. The key identity for $0\leq a<b\leq1$ is

$$
\frac{(f(b)-f(a))^2}{b-a}+\frac{b-a}{D}=g(z(b)-z(a)).
$$

Indeed the left side reduces to $(u-v)/(u+v)$ with $u=\sqrt{(b+\rho)(1-a+\rho)}$ and $v=\sqrt{(a+\rho)(1-b+\rho)}$. Replacing the difference of the two heights by their sum gives the reciprocal. Use limits at zero ridge.

### Centered case or zero ridge

If $\mu=0$ or $\rho=0$, both outer heights are set to zero. Write $C=B/M$. The two outer intervals contribute $f(p)^2/p$ for their respective lengths $p$. Adding the interior identities yields

$$
C=\frac{1+\rho(1+\rho)(1/p_1+1/p_k)}{D}+\sum_{i=2}^{k-1}g(d_i).
$$

For $k\geq3$, choose $p_1=p_k=\alpha$. Decreasing either exterior mass and transferring its excess to the adjacent interval increases the corresponding transformed gap and cannot reduce the boundary term. For $k=2$ choose $\alpha,1-\alpha$ by convexity.

### Unrestricted mean at positive ridge

Use $\theta=1$. The first height of $f$ is unchanged. Replace the last by $-\sqrt{c}$ and add the affine function $\sqrt{c}(2t-1)$ throughout. On summing squared slopes the affine term and the cross term together contribute $-4c$. The final interval now uses the reciprocal identity. Since $1/D+4c=D$,

$$
C=\sum_{i=1}^{k-1}g(d_i)+\frac{1}{g(d_k)}-D.
$$

Moving the penultimate knot right increases both affected terms. Thus $p_k=\alpha$ attains the maximum. At positive ridge it need not be optimal to fix the first mass too.

## A linear-time solution for the remaining knots

### Theorem 3. Constrained grid

For either boundary choice in Section 5 the remaining objective is a sum of $g$ over consecutive transformed gaps. The following construction maximizes this sum. It uses $O(k)$ scalar operations and produces an attainable bound by Theorem 1.

Start with $[a,b]=[\alpha,1-\alpha]$ and $n=k-2$ intervals in the centered case for $k\geq3$. In the unrestricted positive-ridge case start with $[0,1-\alpha]$ and $n=k-1$. A single interval needs no further work. Otherwise compute

$$
w(t)=z(t+\alpha)-z(t),\qquad \delta=(z(b)-z(a))/n .
$$

If $\max(w(a),w(b-\alpha))\leq\delta$, place the remaining knots at equal increments of $\delta$ in $z$ and stop. Otherwise take an interval of mass $\alpha$ from the side with the larger value of $w$, breaking ties to the left. Retain its outer endpoint, shorten the interval, decrease $n$ by one and repeat.

### Proof of feasibility

The function $w$ is convex because $z'''(t)=2/(t+\rho)^3+2/(1-t+\rho)^3>0$. Its maximum on $[a,b-\alpha]$ occurs at an endpoint. Removing one interval preserves $b-a\geq n\alpha$ for the updated variables. When filling the remaining grid uniformly in $z$, the penultimate point is at most $b-\alpha$ by the stopping condition. Every interval therefore starts at a point $u$ with $w(u)\leq\delta$, so its mass is at least $\alpha$.

### Proof of optimality

The successive removed gaps are nonincreasing because the intervals on which $w$ is maximized are nested. Each removed gap exceeds the old average, hence the new average is smaller. Reading from left to right, the chosen gaps decrease weakly on the left, are constant in the interior, then increase weakly on the right.

Let starred coordinates denote this grid. Concavity bounds any increase by the sum of the tangent terms. Collecting coefficients at free interior knots gives

$$
\sum_i (g'(d_i^*)-g'(d_{i+1}^*))(z_i-z_i^*).
$$

Here $z_i=z(t_i)$. A negative coefficient occurs only where the masses to the left are pinned at their minimum, so $z_i\geq z_i^*$. A positive coefficient gives the reverse inequality. Every term is nonpositive. This proves optimality even with the weaker constraints on individual cumulative masses.

## A different extremizer at a fixed score cap

### Theorem 4. Absolute dispersion

Fix $U>0$ independently of $\mu$. For $k\geq3$, over all means and all ordered masses at least $\alpha$, the maximum of $E/U$ equals the optimal centered constant $C_*$ from Sections 5 and 6. Thus a centered profile is sufficient at fixed score cap, even though a tied split gives an extremizer for the adjusted ratio $E/M$.

### Proof

The result at zero ridge follows immediately from $M\leq U$ and the centered construction. Let $\rho>0$. Write $a=1/p_1$, $b=1/p_k$, $S=a+b$, $T=|a-b|$, $c=\rho(1+\rho)/D$ and $q=(1+\rho)/\rho$. Denote the centered coefficient for these masses by $C_0$. With $L(v)=\sqrt{cv^2+(v-1)/D}$, expansion of the squares in Theorem 1 gives

$$
\frac{B}{U}=\frac{C_0+2\theta\sqrt{c}(L(b)-L(a))+c\theta^2(S-4)}{1+q\theta^2}.
$$

Indeed the perturbation of normalized height is affine at interior knots. Its increments are $2\theta\sqrt{c}\,p_i$ less $\theta\sqrt{c}$ at each outside interval, so only the first and last slopes of the centered profile enter the cross term.

Since $k\geq3$, both outer masses can be reduced to $\alpha$ without shrinking any interior transformed gap. Thus $C_*-C_0\geq c(2/\alpha-S)\geq cT$. The centered formula also gives $C_*\geq c(S+T)+1/D$. Use the reverse triangle inequality on vectors with coordinates $\sqrt{c}v$ and $\sqrt{(v-1)/D}$ to obtain

$$
(L(b)-L(a))^2\leq cT^2+T/D .
$$

Write $F=qC_*-c(S-4)\geq cT+1/D$. It follows that

$$
c(L(b)-L(a))^2\leq (C_*-C_0)F.
$$

Hence $(C_*-C_0)-2\theta\sqrt{c}(L(b)-L(a))+F\theta^2$ is nonnegative. This proves $E\leq B\leq UC_*$. Taking $\mu=0$ on the optimal centered grid attains equality. For two unequal cells and positive ridge the two exterior masses cannot both be minimized. In fact the nonzero linear term at an asymmetric centered optimum allows an improvement by moving the mean away from zero.

## What four cells can hide

### A closed form without regularization

For $k=4$ and $\rho=0$, the middle knot is $1/2$. Only the smallest permitted mass is needed to evaluate the worst ratio.

$$
C=1+2\tanh\left(\frac{1}{4}\log\frac{1-\alpha}{\alpha}\right).
$$

The best split thus recovers at least $1/C$ of the variance. For four equal masses the constant is $5-2\sqrt{3}$. For a lower mass of 0.1 it is exactly 2. With no positive lower bound the constant approaches 3. For general $k$ at zero ridge the corresponding supremum is $k-1$, since each interior term is below one and all transformed gaps can tend to infinity.

### Regularization changes the guarantee

| Minimum mass | Ridge | Centered C | Unknown mean C |
|---|---:|---:|---:|
| 0.25 | 0 | 1.53590 | 1.53590 |
| 0.25 | 0.10 | 2.00318 | 2.36985 |
| 0.10 | 0 | 2.00000 | 2.00000 |
| 0.10 | 0.01 | 2.14650 | 2.30493 |
| 0.10 | 0.10 | 3.43060 | 4.90492 |
| 0.01 | 0.10 | 20.20232 | 38.22375 |

All constants multiply $M$, which for the smallest cap equals the nonnegative gain over the parent only without ridge or with a centered response. At positive ridge both formulas in Section 5 can diverge as the minimum mass goes to zero. The order is $1/\alpha$ for fixed positive ridge and fixed $k$.

### Numerical verification

We evaluated the formulas independently of the training library. The check covers 216 combinations of cell count, ridge, centering and minimum mass, with 4,320 binary partitions of the resulting witnesses up to complement. At minimum mass 0.05 it checks an additional 525,540 ordered mass grids in increments of 0.05. These numerical comparisons supplement the proof. They do not address roundoff for arbitrarily small masses.

## A local contest inside each node

### From seven partitions to a feasible search

Thresholds $A$ and $B$ of two fields make four cells. Up to exchanging the two children there are exactly seven binary partitions of the four addresses. Two are the original axes. Four isolate one corner. The last separates the two diagonals, giving XOR [1]. Some of these rules can coincide on observed rows if cells are empty.

CanopyBoost finds the best eligible axis $A$ even if its score falls below the constant score. It then tries every available threshold $B$ of every other field and evaluates the five two-field predicates. All compete against $A$ and stopping. We use up to 128 bins fitted to training features. The two outputs require at least 16 rows each. Both children can continue the search independently. Leaf logits are $G/(H+2)$ clipped to $[-5,5]$ before applying the learning rate. The initial logit is the log odds of the training frequency.

### A sufficient condition for selecting a pair

Write $Q_A$ for the axis score. With $d$ fields the charge for using a pair is $\tau=2\log(5\max(1,d-1))/H$ in normalized units. This is a fixed heuristic. Suppose all seven partitions on one of the proposed grids are admissible. Set

$$
U_0=\max(P,Q_A)+\tau .
$$

If the observed dispersion on the grid is larger than Theorem 1 permits at this cap, some split must exceed the cap. Neither axis can do so. Hence a pair must beat both stopping and the best axis after the charge. It may be a pair from another grid. The weaker check using only the number of cells, minimum mass and ridge is

$$
E>C_{\max}\cdot(U_0-\mu^2/D).
$$

Both conditions refer to exact arithmetic. We measure their coverage after training. The implementation scores the masks directly.

### A limitation of the first threshold

Take three independent fair bits with response equal to the XOR of bits two and three. If the first bit wins the complete marginal tie, neither remaining bit paired with the first carries signal. The correct pair is absent from the contest. Our fixed-grid guarantees cannot exclude this failure.

## Histogram updates and exact explanations

### Updating a changed partition

Build the histogram of the smaller side of $A$ and obtain the other side by subtraction from the parent [4]. Prefix sums on both sides supply the four gradient sums, Hessian sums and counts for every $B$. The threshold scan takes time linear in the sum of column bin counts after the two histograms are available.

For a new gate $R$ let $n_{ar}$ count rows with anchor outcome $a$ and gate outcome $r$. Initialize the histogram for $R=1$ with any union of the two anchor sides. Including side $a$ requires $n_{a0}$ subtractions. Omitting it requires $n_{a1}$ additions. Choosing the majority separately in each side is optimal among these four initializations. The number of corrections satisfies

$$
N_{\mathrm{edit}}=\sum_a\min(n_{a0},n_{a1})\leq\min\left(\sum_a n_{a0},\sum_a n_{a1}\right).
$$

The row scans for partitioning still occur. The sum of the initial and correction histogram updates is at most the node size. This count excludes array operations and does not guarantee a wall-clock advantage.

### Exact grouped Shapley values

Fix an observation and a reference. A coalition takes its member groups from the observation and other groups from the reference. Expand the gate only when a free group can change its outcome. Reuse earlier assignments to the same group. Even if both endpoints agree, a mixed assignment may give the opposite outcome.

Each terminal assignment fixes $r$ groups, of which $j$ must be present. Its leaf value $v$ contributes the following amounts to each required and excluded group, respectively, when the corresponding set is nonempty [5,6].

$$
\phi_+=\frac{v}{r \binom{r-1}{j-1}},\qquad \phi_-=\frac{-v}{r \binom{r-1}{j}} .
$$

The fractions follow by counting permutations in which a player creates or breaks the assignment. Free groups have zero marginal effect in that term. Sum over terminal assignments and trees. With no fixed groups only the baseline changes. A tree of depth $h$ can require $4^h$ assignments in the worst case. The decomposition is exact on the logit scale for the specified reference game.

## Coverage in fitted trees

### A diagnostic after the initial results

We replayed the first six trees of each of the 16 primary refits described in Section 12. We reconstructed the cell gradients and Hessians on rows entering the node. We retained only paired nodes where all four cells had at least 16 rows and curvature above the numerical floor of $10^{-10}$. For each retained grid we verified that its chosen predicate attained the highest uncharged score among the seven partitions.

| Source | Pairs | Eligible | Fixed order | Mass only |
|---|---:|---:|---:|---:|
| Year | 2706 | 2512 | 626 | 86 |
| SGEMM | 690 | 636 | 406 | 292 |
| Cook | 468 | 378 | 134 | 8 |
| Jannis | 4139 | 3329 | 518 | 47 |
| Total | 8003 | 6855 | 1684 | 433 |

The last two columns count cases in which the corresponding sufficient condition from Section 9 passes by more than $10^{-9}$ in normalized energy units. The first uses the actual masses ordered by the cell responses, the second the minimum mass alone with unrestricted mean. In both cases the calculation uses the actual mean for the score offset.

### Distance to the upper bound

Taking $U$ equal to the best binary score, the median $E/M$ was 1.066. The median bound $B/M$ for a fixed order was 1.652. With only the minimum mass and number of cells, the median bound was 2.314. No violations were observed. The largest observed ratio $E/B$ was 0.967.

The counts describe selected nodes conditional on support. They cannot estimate how often a candidate pair wins in an unselected population. For each of the three new tasks both fits repeated the same six-tree prefix. A failed sufficient condition is inconclusive.

### Histogram accounting

In all trees from the six primary refits on the new tasks, corrections used 180.0 million row updates. Rebuilding the smaller final side at these paired nodes would require 340.1 million. Both counts exclude the common anchor histograms. Wall time for that counterfactual was not measured.

## Comparing single boosting trajectories

### Tasks and estimand

We fixed the training protocol before fitting on three numerical tables that we found no record of using earlier in this project. For each task we kept one external test set and two internal selection splits. The two resulting test losses are averaged, then the three tasks receive equal weight. The additional ten folds of Jannis use an earlier development task and are reported separately.

| Source | Training | Test | Fields | Positive outcome |
|---|---:|---:|---:|---|
| Year | 463715 | 51630 | 90 | Year from 2000 |
| SGEMM | 193280 | 48320 | 14 | At most 100 ms |
| Cook | 183413 | 44827 | 9 | Garage present |

Year uses the prescribed artist split of YearPredictionMSD [7]. Repeated training profiles stay together at internal validation. SGEMM uses the median of four timings on the same machine [8]. No timing enters the features. Cook County neighborhoods stay intact at both levels [9]. We retain a random representative of each distinct profile before splitting and omit building area, which can reflect the presence of a garage. Two tasks are thresholded versions of continuous targets.

### Training and resource allocation

The primary model uses the paired charge from Section 9. Axis disables paired gates. Free removes the charge. Corner keeps the charge and removes XOR. Each chooses between depths 6 and 8 with respective learning rates 0.12 and 0.09. Each model has its own internal selection and full refit. The maximum is 384 rounds with patience 50 and ties favoring the first minimum.

CatBoost, LightGBM and XGBoost start with the same rates, with depths 6 and 8 or 31 and 127 leaves for LightGBM. Each has a minimum of two trials and can try up to 32. Search CPU plus the retained refit must reach the primary model's CPU on the same split. Trials run to completion. The program can refit the current winner to measure the cost and continue if necessary. Only the last retained refit counts toward the target.

All 48 library searches reached their target. Times use single-threaded fits after warm-up, with independent jobs running concurrently. This sets a spending floor. The actual costs can differ substantially.

## Test loss and sensitivity to task choice

### Primary results

| Method | Year | SGEMM | Cook | Mean |
|---|---:|---:|---:|---:|
| Canopy | 0.491508 | 0.005789 | 0.164743 | 0.220680 |
| Axis | 0.493423 | 0.006169 | 0.165539 | 0.221710 |
| Corner | 0.491730 | 0.005864 | 0.165072 | 0.220889 |
| Free | 0.493733 | 0.004713 | 0.164591 | 0.221013 |
| CatBoost | 0.497480 | 0.008206 | 0.165655 | 0.223780 |
| LightGBM | 0.493098 | 0.005529 | 0.164813 | 0.221147 |
| XGBoost | 0.493443 | 0.005824 | 0.165150 | 0.221472 |

Canopy improved on Axis on each task and on both internal splits. It won eight of nine task comparisons with the libraries. LightGBM won on SGEMM. The protocol required a lower mean and at least two wins out of three against each comparator, with all library CPU floors met. This screening criterion was satisfied. It is not a significance test.

The uncharged rule obtained the lowest loss on Cook and SGEMM, but had the highest on Year among the four variants. Canopy had the best mean AUC (0.89351) and Brier score (0.06888) among the seven methods. In the six Canopy refits, 36,146 of 36,624 paired gates were below the root. A total of 24,581 paired gates had at least one further split.

### Three limits on this comparison

Removing Year raises the mean loss of Canopy to 0.085266 relative to 0.085171 for LightGBM on the other two tasks. This reverses their ordering. On Jannis the primary method ranked last, with 0.442561 compared with 0.441561 for Axis and 0.438815 for CatBoost.

All twelve selected library configurations on Year and SGEMM used 384 rounds. Their validation losses were lower at round 384 than at 320. More trials cannot eliminate this limit on length. A larger cap could change the ordering.

CPU totals across the six new-task runs were 792.6 seconds for Canopy, 889.3 for CatBoost, 816.9 for LightGBM and 878.1 for XGBoost. These exclude test inference. The respective implementations differ in binning, language, layout and system overhead. The result is specific to these budgets and tasks.

## How much depends on the test rows?

### An exploratory analysis after the primary comparison

We reconstructed the 30 retained fits for Canopy, Axis and the three libraries on the new tasks, reusing three identical fits. All prediction digests agreed. For each task and comparator we averaged paired loss differences across the two selections within each test row. Let $d_i$ be that average with Canopy first, $\bar d$ the mean across $n$ rows and $J$ the number of clusters. We used the conditional standard error

$$
\mathrm{SE}=\frac{1}{n}\sqrt{\frac{J}{J-1}\sum_{j=1}^{J}\left(\sum_{i\in j}(d_i-\bar d)\right)^2}.
$$

We used 55 held-out neighborhoods for Cook, 51,609 distinct feature profiles for Year and 48,320 configurations for SGEMM. The intervals use Student quantiles with $J-1$ degrees of freedom and a Bonferroni correction across the twelve contrasts at family level 0.05.

### Interpreting the intervals

Four intervals were entirely below zero. They compared Canopy to CatBoost on Year and SGEMM, and to Axis on SGEMM and Cook. Removing one Cook neighborhood at a time moved the difference against LightGBM between -0.000167 and +0.000030. Only this contrast could reverse sign by dropping one cluster.

The calculation conditions on the fitted models and assumes independent clusters. It cannot capture uncertainty from retraining, selection of tasks or future domain shifts. Artist identifiers are unavailable for Year. Distinct feature vectors can share an artist. All SGEMM measurements are from the same machine and from a fixed grid. Treat the intervals as a sensitivity check under these assumptions.

## What the explanations establish

### Comparing all methods with the same estimator

We used the same 32 test examples and four training references for each model on each split. The common estimator averages 32 paths per example, including reversed permutations. Size is the fraction of features covering 90 percent of absolute attribution mass. Half measures the overlap of the top three features in two halves of the permutation set with references held fixed.

For the replacement check we contrast the absolute logit change after replacing the three leading features with that from 16 random triples. Replacements use four other training references. Ties receive half credit. Higher values indicate a larger effect of replacing the selected triple. Coalitions and replacements can combine incompatible feature values.

| Model | Size | Half | Replacement | Repeat |
|---|---:|---:|---:|---:|
| Canopy | 0.4482 | 0.8976 | 0.7385 | 0.9826 |
| Axis | 0.4473 | 0.9080 | 0.7559 | 0.9688 |
| CatBoost | 0.4196 | 0.9271 | 0.7166 | 0.9340 |
| LightGBM | 0.4413 | 0.8802 | 0.7539 | 0.9375 |
| XGBoost | 0.4498 | 0.9149 | 0.7639 | 0.9688 |

Repeat is the mean fraction of the top three features shared between the two selections on each external test. This score is particularly easy to overinterpret. Canopy reselected the same configuration and length on Year and SGEMM, so both full refits were identical on those tasks. On Cook, its overlap was 0.9479. The outer training population stayed fixed throughout.

### Exactness and practical interpretation

For each primary fit we independently computed the exact grouped values in Section 10. Adding them to the reference score reconstructed the logit to within $1.2\times10^{-13}$ on the audited cases. This verifies additivity. Additional tests compare individual contributions to exhaustive coalition calculations on small trees. Against CatBoost the primary model needed more features for the same coverage. Against LightGBM and XGBoost it scored lower on the replacement check. No human comprehension study was performed. These results do not establish parity on interpretability.

## Prior results and reproducibility

### Position of the bound

At zero ridge the fixed-order expression in Theorem 1 is the reciprocal of the normalized quantity in equations A.20 to A.22 of [2]. The equal-mass example also occurs in [10]. The transformed sum of hyperbolic tangents has a precedent in information criteria under exponential correlation [11]. Equally spaced unconstrained designs in the transformed coordinate are therefore expected.

Our results concern per-leaf ridge, optimization over the mean and the restriction on minimum mass in the original coordinate. This restriction makes the lower bound on each transformed gap depend on its position. We give an explicit optimizer and test sufficient conditions for selecting a pair. This account of related work is not a priority claim.

### Sources and data

[1. Hornung and Boulesteix. Interaction Forests, Figure 1 and Section 3.2.5.](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=10)

[2. Klusowski. Sparse Learning with CART, supplementary material, Appendix A.](https://proceedings.neurips.cc/paper/2020/file/85fc37b18c57097425b52fc7afbb6969-Supplemental.pdf#page=6)

[3. Chen and Guestrin. XGBoost, equations 6 and 7.](https://arxiv.org/pdf/1603.02754#page=3)

[4. LightGBM. Histogram construction and subtraction.](https://lightgbm.readthedocs.io/en/stable/Features.html#optimization-in-speed-and-memory-usage)

[5. Ieong and Shoham. Marginal contribution nets, Section 4.](https://cs.uwaterloo.ca/~klarson/teaching/W06-886/papers/IeongShohamEC05.pdf#page=5)

[6. Laberge and Pequignot. Path expansions and grouped Shapley values.](https://arxiv.org/pdf/2209.15123#page=24)

[7. Bertin-Mahieux. YearPredictionMSD. UCI Machine Learning Repository.](https://doi.org/10.24432/C50K61)

[8. Paredes and Ballester-Ripoll. SGEMM GPU kernel performance. UCI.](https://doi.org/10.24432/C5MK70)

[9. Cook County Assessor's Office. Archived residential property characteristics.](https://datacatalog.cookcountyil.gov/d/bcnq-qi2z)

[10. Klusowski and Tian. Nonparametric Variable Screening with Optimal Decision Stumps.](https://arxiv.org/pdf/2011.02683v2#page=12)

[11. Baran and Stehlik. Theorem 1 and information for an exponential correlation model.](https://dea.lib.unideb.hu/bitstream/2437/203295/1/postfile_up_BSouSPLrev2.pdf#page=6)

### Reproducibility

The companion archive contains prediction digests, validation curves, local node aggregates, numerical witnesses, the single-threaded comparison protocol and the estimator. Original records remain with their providers. Cook County neither endorses nor guarantees these derived results.

[BoostPaths. Study 243, code, sources and verification commands.](https://github.com/AdamCage/BoostPaths/tree/v0.74.0/research/canopy243)
