# Can the leading features change at a fixed Shapley baseline?

## Can the leading features change at a fixed Shapley baseline?

A model gives the same prediction. Its reference group still has the same average score. Can the most important feature in the explanation change?

### Abstract

Yes, even in a two-variable additive model. We study exact single-reference Shapley values averaged over a finite pool. The initial weights are uniform on a subset. Each reference has a weight cap equal to one original mass. We ask how little total variation is needed to lose the signs or strict separation of the leading features, subject to a fixed mean reference logit.

We give an exact rational procedure for a single contrast using an expected $O(n\log^2 n)$ arithmetic operations and linear storage for $n$ reference rows. It returns an attaining mixture and a multiplier that verifies its cost, or a multiplier proving infeasibility. A separate geometric procedure shares the same feasible set across all features and inputs of one model.

### A second question

How much can a given contrast move if the original panel can also vary? The answer is twice a uniform approximation error times the mass budget, up to sharp limits on panel size and turnover. We characterize those limits by the minimal linear dependencies of the calibration constraints. Both the coefficient in the ranking guarantee and the effect of conserving the sum of contributions are sharp for additive models.

We apply the audit to local two-feature boosting and three established libraries. All use the same test inputs and reference rows. A separate comparison raises the limit from 384 to 1,536 rounds for 293 validation runs. The experiments measure sensitivity on four known tasks. They do not measure human comprehension. Raising the cap reversed Canopy's average lead over all three libraries, although joint splits beat the single-field version on all three main tasks. With a fixed reference mean, 47.4 percent of Canopy's signed triples survived a ten percent mass transfer.

## A finite reference game

### One row supplies all absent features

Fix an input $x$, a score function $f$ and $n$ reference rows $z_i$. Features may be disjoint groups of columns. For a coalition $S$ of the $d$ groups, the hybrid input takes fields in $S$ from $x$ and all others from the same $z_i$. Let $A_{ij}$ be the Shapley value of field $j$ in this game, and let $b_i=f(z_i)$. For weights $q$ the game averages these coalition values. Linearity and efficiency give [1]

$$
\phi(q)=A^\top q,\qquad \sum_j\phi_j(q)=f(x)-b^\top q.
$$

This is a substitution game. A hybrid can be an impossible record. Score means a raw logit throughout. Holding its reference mean fixed need not preserve mean probability.

### Weights and admissible turnover

Let $D$ be an initial subset of $m$ rows and $R$ its nonempty complement. Write $p_i=1/m$ on $D$ and zero elsewhere. Require unit total weight, $0\leq q_i\leq 1/m$, and $b^\top q=b^\top p$. The last equation is called calibration here. The cap makes total variation linear on the admissible set.

$$
T(q)=\frac{1}{2}\sum_i|q_i-p_i|=\sum_{i\in R}q_i.
$$

### Signed membership

Choose the $k$ largest absolute values of $\phi(p)$, with $1\leq k<d$. Let $K$ denote their indices and $s_j$ their signs. Internal permutations are allowed. For every $j$ inside, $\ell$ outside, and $\eta$ equal to $1$ or $-1$, form a column

$$
h=s_j A_j-\eta A_\ell-\epsilon \mathbf{1}.
$$

Here $A_j$ denotes column $j$ and $\epsilon\geq0$ is a fixed separation tolerance. A loss of the guarantee means $q^\top h\leq0$ for at least one such column. Requiring both signs forces every selected sign as well. The radius is the minimum of the $2k(d-k)$ single-contrast radii. It is zero at an initial failure and infinite if none is feasible.

## A tie that no discrete swap can produce

Consider the additive score $f(x)=x_1+x_2$ at $x=(5,5)$. Two different reference indices occupy the same point. The initial panel consists of rows 1 and 2. Each row has capacity $1/2$. For this model each single-reference contribution is the difference of the corresponding coordinates.

| Row | Reference | Score | Field 1 | Field 2 | Gap |
|---|---:|---:|---:|---:|---:|
| 1 | (-0.5, 0.5) | 0 | 5.5 | 4.5 | 1 |
| 2 | (-0.5, 0.5) | 0 | 5.5 | 4.5 | 1 |
| 3 | (1, -2) | -1 | 4 | 7 | -3 |
| 4 | (2.5, -0.5) | 2 | 2.5 | 5.5 | -3 |

### The calibration equation determines the two reserve weights

Let $t=q_3+q_4$. The reference score remains zero precisely when $q_3=2t/3$ and $q_4=t/3$. The full feasible range is $0\leq t\leq3/4$. The contributions stay positive, so their magnitude gap is

$$
\phi_1(q)-\phi_2(q)=1-4t.
$$

With zero separation tolerance the first tie occurs at $t=1/4$. A witness is $(1/2,1/4,1/6,1/12)$. Three entries lie strictly between zero and capacity. Every witness at the first tie has at least three such entries. Both reserve weights are interior and at least one of the original weights must also be interior.

### Why the winner changes

Calibration fixes the sum of the two contributions at ten. Consequently their individual values are $5.5-2t$ and $4.5+2t$. At $t=1/2$ the second field leads by one. The prediction, baseline and total absolute contribution are identical to the starting values.

### The discrete comparison gives a different answer

Only the original pair among the six equally weighted pairs has mean score zero. Hence the continuous failure is invisible to a search over calibrated two-row subsets. The weights represent an empirical distribution with bounded atoms. Whole-row replacement is a different constraint, even when both problems have the same baseline.

## Transfer up to one row's mass

### Theorem 1. Two envelopes and a three-row direction

For a fixed contrast $h$, draw the points $(b_i,h_i)$. Take the upper boundary $U_D$ of the convex hull of donor points and the lower boundary $L_R$ of the reserve hull. Let $I$ be the intersection of their horizontal projections. Define

$$
g=\max\left(0,\max_{u\in I}\{U_D(u)-L_R(u)\}\right)
$$

with value zero when $I$ is empty. For a budget $0\leq t\leq 1/m$, the greatest possible decrease in the contrast under calibration and $T(q)\leq t$ is $tg$. If positive, it is attained by transferring mass between at most three rows.

### Proof

For any positive transfer $v$, divide the mass lost on $D$ and gained on $R$ by $v$. The resulting two probability measures have the same mean $u$ of $b$. Their difference in mean contrast is bounded above by $U_D(u)-L_R(u)$. Conversely any such pair of measures is feasible for every $v\leq1/m$, since no individual change exceeds its capacity. Keeping the original weights realizes zero.

The difference of the envelopes is piecewise affine. Its maximum occurs at a knot of at least one boundary, including the endpoints of the overlap. At that horizontal coordinate one side needs a single point and the other needs at most two. Equal baseline values only require retaining the best contrast on each side. Sorting and constructing the two chains takes $O(n\log n)$ arithmetic operations including evaluation at the knots.

### Immediate consequences

For $a=p^\top h>0$, any amount of turnover can decrease the contrast by at most $T(q)g$, by the same normalization. Thus $g=0$ certifies infeasibility. When $g>0$ the radius is at least $a/g$, with equality whenever this ratio is at most $1/m$. Beyond one original mass the maximizing direction may hit a capacity. Further transfers then require a new calculation.

## Sparse witnesses at every distance

### Proposition 2. An optimal fractional panel

Suppose $a>0$ and some admissible $q$ satisfies $q^\top h\leq0$. The smallest turnover is attained by a mixture of at most three uniform panels. Any two of these panels differ by just one swap. The mixture preserves the original mean score, even when its components do not.

### Proof

The feasible set is compact and turnover is linear. At any first hit the contrast is zero. Otherwise the line segment back to $p$ would give a cheaper hit. Take a minimizing vertex with the three equalities for total mass, baseline and margin. If more than three entries were interior, a nonzero null vector supported on them would allow perturbations in both directions. The vertex argument is classical [2].

After multiplication by $m$, the remaining fractional coordinates have integer sum. With two fractions the sum must be one. With three it is one or two. For sum one, mix the choices of a single index with probabilities equal to the fractions. For sum two, omit a single index with probabilities equal to the complementary fractions. All other coordinates are fixed. This is the triangle structure of two-dimensional hypersimplex faces [3]. The example in Section 3 attains the three-fraction limit.

### A small-panel algorithm

Enumerate the uniform panels. Retain the calibrated ones and the intersections of the baseline hyperplane with straddling single-swap edges. These are all vertices of the calibrated section, by the same null-vector argument with two equalities. Within a face of at most three free slots the section is a point, a segment or the entire face. Intersecting it with the margin equation gives an optimum at a section vertex or along a segment joining two such vertices.

We can therefore reuse this graph for all inputs and all contrasts sharing the model and the baseline scores. A segment with equal turnover at both ends need not be scanned. Whenever it contains a failure, one of its endpoints is already a failure of the same cost. Enumeration is intended for small pools.

## Reducing calibration to one multiplier

### Proposition 3. A finite dual certificate

Set $c=b-(p^\top b)\mathbf{1}$. At a real multiplier $\lambda$, let $r(\lambda)$ be the minimum turnover to make the shifted contrast $w=h+\lambda c$ nonpositive in expectation, dropping the calibration equation. An empty feasible set gives infinity. The calibrated radius satisfies

$$
r_*=\max_{\lambda\in\Lambda}r(\lambda),\qquad
\Lambda=\{0\}\cup\left\{\frac{h_i-h_j}{b_j-b_i}: b_i\neq b_j\right\}.
$$

### Proof

Fix a turnover budget $t$. Write $F(t,\lambda)$ for the minimum of $q^\top w$ over the capped simplex with $T(q)\leq t$. Linear programming duality for the single equality $q^\top c=0$ gives the calibrated minimum as $\max_\lambda F(t,\lambda)$. This primal is always feasible because it contains $p$.

Sort donors by decreasing $w$ and reserves by increasing $w$. Match the two lists by rank. Removing the largest values and adding the smallest is optimal by exchange. Transfer $1/m$ per pair, using a fractional last pair if necessary. Stop when the budget is spent or the next difference is nonpositive. This is an ordered mass transfer with capacities [4].

Between consecutive crossings the full order is fixed, including the signs of the paired differences. All transfer amounts can be fixed independently of $\lambda$ there. Thus $F$ is affine on each interval and continuous at its endpoints. On the two outer rays it is bounded above by $a$ because $p$ is feasible. A maximum occurs at a crossing, or at zero if the order never changes.

Consequently a calibrated hit at budget $t$ exists exactly when every candidate has $F(t,\lambda)\leq0$. Equivalently $t$ must be at least every $r(\lambda)$. This proves the formula including infeasibility. Crossings between a donor and a receiver matter for that case, even with one row in each group.

### An infeasible swap

Let $m=1$, $b=(0,1)$ and $h=(1,-1)$. Without calibration, moving half the mass reaches zero. With calibration, only the initial row can have positive weight. At the crossing $\lambda=2$ both shifted values equal one, so even the uncalibrated problem at this multiplier is infeasible.

## An exact search without listing the slopes

### Theorem 4. A witness and a matching lower bound

For one contrast the calibrated radius, an attaining measure if finite, and a multiplier certifying the answer can be found with expected $O(n\log^2 n)$ arithmetic operations and $O(n)$ storage. The expectation concerns the pivots. It gives no bound on bit complexity.

### A direction test

Assume $a>0$. Begin at zero. At each multiplier compute $r=r(\lambda)$ by the preceding transfer rule. An infinite result proves infeasibility. Otherwise $F(r,\lambda)=0$ and every minimizer spends exactly $r$. The last transferred part has a strictly positive gain. Compute the least and greatest $q^\top c$ over the minimizers by breaking ties on the two sorted lists in opposite orders of $b$. Indeed the optimal donors and receivers are independently determined except within the equal-score blocks at the cutoffs. The extreme tie choices minimize and maximize the residual on these blocks.

If the resulting interval contains zero, interpolate the two measures. This gives a calibrated witness of cost $r$, which matches the lower bound. If the entire interval is positive, a current minimizer makes every smaller multiplier feasible at cost at most $r$. At a sufficiently small increase in the multiplier, $F(r,\lambda)$ becomes positive. To see this, take the finitely many vertices of the budget polytope. All currently minimizing lines have positive slope and every other line has positive slack. Search strictly to the right. A negative interval gives the reverse decision.

### An open interval of candidates

The direction test leaves an open interval containing a maximizer. By Proposition 3, after testing zero, this interval must contain a line crossing unless the procedure has returned. The search uses the orders immediately inside its two endpoints. At a finite endpoint, break score ties by the slope in the inward direction. At either infinity sort by signed slope, then by intercept and finally by index. Identical lines retain a common index order.

## Sampling crossings and checking the answer

### Completion of the proof

Two lines cross in the open interval precisely when their orders invert. Choose an inverted pair uniformly, probe its crossing and apply the direction test. All pairs with that crossing leave the active interval together. This primitive is related to randomized slope selection [5].

For completeness, write the left order in ranks of the right order. During merge sort, whenever a right element precedes the remaining left run, it creates one inversion with each remaining left element. Select one inversion from that block with probability equal to the block size divided by the cumulative number seen. Conditional on selection choose its partner uniformly. Keeping the previous sample otherwise gives a uniform inversion by induction. This costs $O(n\log n)$ per pivot without storing all inversions.

With $N$ remaining pairs, give equal crossings arbitrary consecutive ranks. A uniform rank $j$ leaves at most $\max(j-1,N-j)$ pairs. The expected count is at most $3N/4$. Hence the probability that a further pivot is needed after $s$ steps is at most

$$
\min\left(1,\frac{n(n-1)}{2}(3/4)^s\right).
$$

Summing the tail gives $O(\log n)$ expected probes. All operations can be performed on rational inputs using exact comparisons. The feasible witness returned by interpolation need not be a vertex. The sparse witness of Proposition 2 is a separate existence result.

### What the certificate verifies

Check the weights, cap, mean score and contrast. Next repeat the uncalibrated greedy calculation for the reported multiplier. Equality of costs verifies a finite optimum. An unattainable shifted constraint verifies infinity. No reproduction of the random choices is necessary. More general box programs with a fixed number of coupling constraints have stronger asymptotic results [6]. Our objective is an explicit procedure and a short verifiable certificate.

### Checking a whole ranking

For a signed field column $v$, subtract any multiple of $b$. On this residual, the largest donor value minus the smallest reserve value bounds the drop per unit mass. Take the smaller bound from zero slope and the secant through the extreme baseline rows, using zero if they coincide. Add the two bounds for the signed columns in a contrast and truncate below at zero. If its initial gap exceeds this rate times the current best radius, skip the contrast. Before any hit use $\min(m,n-m)/m$. The saved multipliers plus these inequalities certify the lower bound for all competitors.

## What if the initial subset is unknown?

### Theorem 5. A sharp bound over all initial panels

Let $B$ be an $n$ by $r$ matrix of rank $r$ whose column span contains the constant vector. Require $B^\top q=B^\top p_D$, where $p_D$ is uniform on a size-$m$ subset $D$. For any fixed column $h$, set

$$
e(h)=\min_u\|h-Bu\|_\infty,\qquad
W_t(h)=\max_{D,q}\ (p_D-q)^\top h.
$$

The maximum uses the same cap and a turnover budget $T(q)\leq t$ relative to each panel. For every $t$ we have $W_t(h)\leq 2t e(h)$. Equality holds for every $h$ if $m$ and $n-m$ are each at least $r$ and $0\leq t\leq1/m$.

### Proof

Subtract $Bu$ from $h$ without changing its weighted difference. The upper bound follows by the definition of total variation. Uniform approximation has the standard linear programming dual [7]

$$
e(h)=\max\{z^\top h:B^\top z=0,\ \|z\|_1\leq1\}.
$$

If $e(h)=0$ keep the original measure. Otherwise split $z$ into positive and negative parts and take a basic optimum of the dual. The norm is one and there is no cancellation. At most $r+1$ entries are nonzero by the $r$ equations and the norm equality. Each sign carries mass one half because constants are balanced. Hence each sign uses at most $r$ rows.

Choose $D$ to include all positive rows and exclude all negative ones. The size assumptions allow this. Set $q=p_D-2tz$. No coordinate changes by more than $t$, and the direction respects the cap at every row. The measure is feasible and attains the upper bound. This proves equality.

### Scalar calibration

For $B$ consisting of a constant and $b$, the two envelopes in Theorem 1 can both use the whole pool when optimizing over panels of size at least two with at least two reserves. A positive maximum gap uses disjoint supports. A shared point would allow cancellation and rescaling to a larger gap. Its two sides therefore fit in a suitable panel and reserve. The vertical width at its widest point is $2e(h)$.

## When is the bound sharp for every contrast?

### Theorem 6. The capacity thresholds

Assume $n>r$. Consider all nonzero dependencies $B^\top z=0$ with inclusion-minimal support, normalized to $\|z\|_1=1$. Include both orientations. Call these vectors circuits and write

$$
s=\max_z|\{i:z_i>0\}|,\qquad \kappa=\max_z\|z\|_\infty.
$$

For a fixed matrix and $t>0$, equality $W_t(h)=2t e(h)$ holds for every contrast if and only if

$$
\min(m,n-m)\geq s,\qquad 2mt\kappa\leq 1.
$$

### Sufficiency

A nonzero extreme point of the dual feasible set in Section 9 is a circuit. Indeed, its norm must be one. If the null space on its support had dimension at least two, a nonzero direction in it orthogonal to the current sign vector would preserve the norm for small steps in both directions. Conversely, a minimal dependency spans the null space on its support. An independent dependency there would allow elimination of a coordinate. Thus for positive approximation error an optimum may be taken among the circuits. The proposed conditions allow the construction of Section 9 for this optimum, including the entrywise capacity bound.

### Necessity

For each circuit take $h$ to be its signs on the support and zero elsewhere. The approximation error is one by the dual witness and the zero approximant. Equality forces $(p_D-q)/(2t)$ to have unit norm, support contained in that of the circuit and matching signs. Minimality and normalization force this vector to equal the circuit itself. Its positive and negative entries must fit on opposite sides and each change must be at most $1/m$. Taking both orientations and all circuits proves necessity.

### A larger sharp range

For the four vertices of a square in cyclic order, balance a constant and both coordinates. The unique circuit up to sign is $(1,-1,1,-1)/4$. With $m=2$, equality holds up to $t=1$. Here $s=2$ although $r=3$.

## What conservation implies for signed gaps

### Corollary 7. Sharp constants for signed gaps

Assume the conditions for equality in Section 10, with $b$ in the span of $B$. For $d\geq2$ let

$$
M=\max_j e(A_j),\qquad G=\max_{j<\ell,\ \eta=\pm1}e(A_j+\eta A_\ell).
$$

For $v=A^\top(p_D-q)$ let $|v|_{(1)}$ and $|v|_{(2)}$ denote the two largest magnitudes. Taking maxima over all admissible panels and perturbations gives $2tM$ for the largest magnitude and $2tG$ for their sum. Indeed the latter is the maximum absolute signed pair contrast. Any finite maximum over contrasts commutes with the maximum over panels. Efficiency makes the coordinates of $v$ sum to zero. Consequently

$$
\frac{d}{d-1}M\leq G\leq2M.
$$

The largest magnitude is bounded by the sum of the others. This proves the lower inequality, and the upper follows by comparing both terms to the largest. Take a column $u$ with positive error. Use columns proportional to $u$ with coefficients $(1,-1/(d-1),\ldots,-1/(d-1))$ for the lower bound and $(1,-1,0,\ldots,0)$ for the upper. Add $(f(x)\mathbf{1}-b)/d$ to every column. These tables are realized by the sum of input coordinates with reference entries $x_j-A_{ij}$. Both constants are attained.

### A guarantee for the actual display

Even outside the sharp range, every initial signed gap with $p_D^\top h>2t e(h)$ is protected. The inequality must be strict. Set $\epsilon=0$ and $t>0$. Take an attaining contrast and panel in the sharp range with $e(h)>0$, and shift $h$ by a constant so its original mean is exactly $2t e(h)$. Use two columns $(F\mathbf{1}-b\pm h)/2$ for a sufficiently large $F$. Both stay positive. Their original gap vanishes at the witness, and reducing the initial gap slightly produces a reversal. Larger constant fields can be added to make this a top-$k$ boundary.

The all-panel bound is sharp for a fixed contrast. A particular panel may have a larger radius, and its selected signs can depend on that panel.

## Numerical checks of the algorithms

### Exact calculations

The scalar implementation treats each represented input as a rational number. We tested all $3^6$ pairs of three-row vectors $h,b$ with entries in $\{-1,0,1\}$, for both allowable panel sizes. This includes coincident lines, simultaneous crossings, an initial failure and unattainable constraints. Each of the 1,458 certificates passed separate feasibility and lower-bound checks.

For larger cases take $m=n/2$ and draw integer baseline entries from $[-100000,100000]$. Let $u_i$ be independent integer perturbations in $[-15000,15000]$, $s_i=1$ on donors and $s_i=-1$ on reserves. We form

$$
h_i=4m(b_i-p^\top b)+m(u_i+25000s_i).
$$

The baseline component creates a strong ordering that can be removed by calibration. The donor mean is positive. We record the number of multiplier probes including zero, using four fixed seeds per size.

| Rows | Minimum | Maximum | Cases with three fractions |
|---|---:|---:|---:|
| 8 | 6 | 7 | 4 / 4 |
| 32 | 6 | 15 | 4 / 4 |
| 128 | 13 | 19 | 4 / 4 |
| 512 | 22 | 27 | 4 / 4 |
| 2,048 | 19 | 28 | 4 / 4 |

### Independent comparisons

The test suite compares the small-panel geometric procedure to linear programs for all challenger signs. It checks the two-envelope formula against a direct constrained problem and the all-panel rate against both uniform approximation and exhaustive panel selection. Seven small calibration designs test both sides of Theorem 6.

The rational solver is used for individual contrasts. The full empirical scan uses double precision for the small calibrated graphs. Subset positions relative to the calibration hyperplane are computed by lifting binary scores to a common integer scale. For a finite positive numerical radius we independently solve the selected boundary problem using the rational procedure. This checks that contrast. The global comparison in the original scan remains numerical. Section 16 reports a separate rational check of the entire ranking.

## Comparing boosting trajectories

### A fixed set of candidates

Study 243 used one CPU thread per fit. Its library CPU floor covered validation fits plus the final winning refit. All twelve selected library configurations on two of the three main tasks reached the 384-round limit. Study 244 keeps the exact 293 configurations from those searches and changes the limit to 1,536 rounds. Each trial stops after 50 rounds without a strict decrease in validation log loss. The first minimum determines its length. Within a method the first best trial is refitted on all training data. The test data do not determine the new lengths.

CanopyBoost builds one tree per round. Where a single-field split is feasible, the best such threshold anchors a scan of thresholds on a second field. Four corners and a diagonal compete against the anchor split and the unsplit node. Each joint rule pays $2\log(5(d-1))$ on the unhalved Newton score scale. Axis disables pairs, Corner disables the diagonal, and Free removes the charge. Depth and learning rate are either 6 and 0.12 or 8 and 0.09. Each child can split again. Related split shapes appear in Interaction Forests [8].

### Data and scope

| Task | Train | Test | Fields | Outer partition |
|---|---:|---:|---:|---|
| Year | 463,715 | 51,630 | 90 | UCI boundary |
| SGEMM | 193,280 | 48,320 | 14 | Configurations |
| Cook | 183,413 | 44,827 | 9 | Neighborhoods |

Year uses timbre to predict release in 2000 or later [9]. SGEMM uses launch settings to predict a median runtime of at most 100 ms [10]. Cook uses unique profiles to predict a garage entry in the assessor's records [11]. Two validation partitions share one test per task. Average losses within each task first and then equally across tasks. Ten earlier Jannis splits are a separate development check. Every source was already known.

### A secondary selector

Select uses the best validation result over both Canopy and Free, preferring Canopy on ties. It pays for all four validation fits and one final fit. Its results are reported separately. The primary method remains Canopy both before and after the increase.

## Longer paths and test loss

All 293 validation curves matched the short paths exactly up to the earlier stopping times. The higher limit permitted 131 trials to run longer. The winning length exceeded 384 for 36 of the 112 comparisons. Five changed their winning configuration. The first four loss columns below use the longer limit. Short gives the three-task mean at 384. Lower is better.

| Method | Year | SGEMM | Cook | Mean | Short |
|---|---:|---:|---:|---:|---:|
| Canopy | 0.492679 | 0.005203 | 0.164743 | 0.220875 | 0.220680 |
| Axis | 0.494843 | 0.005435 | 0.165539 | 0.221939 | 0.221710 |
| Corner | 0.493653 | 0.005199 | 0.165072 | 0.221308 | 0.220889 |
| Free | 0.494715 | 0.004625 | 0.164591 | 0.221310 | 0.221013 |
| CatBoost | 0.488753 | 0.007288 | 0.165655 | 0.220565 | 0.223780 |
| LightGBM | 0.489998 | 0.005073 | 0.164813 | 0.219961 | 0.221147 |
| XGBoost | 0.489558 | 0.005317 | 0.165150 | 0.220008 | 0.221472 |
| Select | 0.492679 | 0.004625 | 0.164743 | 0.220682 | 0.220322 |

### Where the advantage changed hands

Canopy beat Axis on all three tasks. It beat CatBoost and XGBoost twice and LightGBM once. All three libraries finished ahead of Canopy in mean loss. On Year, CatBoost went from last to first, lowering loss from 0.497480 to 0.488753. Canopy's mean validation minimum on Year improved from 0.475185 to 0.472701, yet its test loss rose from 0.491508 to 0.492679. Artist identifiers were unavailable for matching the outer partition within training [9].

Select chose Free on SGEMM and Canopy on the other two. It led the libraries on two tasks but lost on average. Canopy ranked last on Jannis with 0.442561, compared with 0.438977 for CatBoost.

### Scope of the comparison

Paired test differences use clusters of identical profiles, configurations or neighborhoods, averaging tuning runs first. With Bonferroni correction across twelve contrasts, conditional 95 percent family intervals exclude zero against Canopy for all libraries on Year. They favor Canopy over Axis on SGEMM and Cook, and over CatBoost on SGEMM. The intervals condition on the fits and assume independent clusters.

The longer cap changed the cost comparison. Six of eighteen library fits cost less CPU than Canopy including validation. On the main tasks Canopy averaged 380 CPU seconds, Select 575 and LightGBM 626. The list of candidates was fixed before measuring time.

## Exact explanations on common inputs

### Computation

For each of 32 test examples and eight training references we traverse the extracted trees. Each reachable leaf corresponds to one or more partial assignments of features to the example or the reference. Reusing the same feature binds it consistently. In a partial assignment with $r$ required fields from the example and $s$ from the reference, other fields are dummies. A required field contributes its leaf value multiplied by

$$
\frac{(r-1)!s!}{(r+s)!}.
$$

An excluded field receives the factor $-r!(s-1)!/(r+s)!$. These are the probabilities, with signs, that the field completes or destroys the assignment in a random permutation. Summing assignments and trees gives the exact game in real arithmetic.

### What is measured

The first four references define the initial explanation. Size is the fraction of features covering 90 percent of the absolute contributions. Half is the overlap of the two top-three sets from disjoint pairs of these references. Reserve compares the original four to four others. Mask compares the absolute logit change after replacing the leading triple with the changes for 16 random triples. Replacements use the reserves. Ties count as one half.

| Method | Size | Half | Reserve | Mask | Approx. |
|---|---:|---:|---:|---:|---:|
| Canopy | 0.450 | 0.602 | 0.564 | 0.733 | 0.948 |
| Axis | 0.452 | 0.620 | 0.590 | 0.754 | 0.948 |
| Corner | 0.453 | 0.623 | 0.587 | 0.738 | 0.953 |
| Free | 0.456 | 0.615 | 0.585 | 0.733 | 0.943 |
| CatBoost | 0.445 | 0.587 | 0.578 | 0.688 | 0.957 |
| LightGBM | 0.438 | 0.620 | 0.597 | 0.753 | 0.967 |
| XGBoost | 0.454 | 0.611 | 0.595 | 0.748 | 0.951 |
| Select | 0.450 | 0.606 | 0.578 | 0.735 | 0.943 |

Approx. gives overlap with the estimate from 32 permutations on the same four references. Each overlap is intersection size divided by three. Against the native logit the largest discrepancy was $3.91\cdot10^{-5}$ for XGBoost and below $7\cdot10^{-13}$ for every other method. We used the represented tree values without redistributing the rounding residual.

On common test inputs, overlap between the two fitted Canopy models was 0.986. Changing all four references instead gave 0.564. LightGBM scored 0.962 and 0.597 respectively. Keeping a similar triple across tuning runs does not guarantee robustness to the choice of background.

## Sensitivity to the reference weights

For each input, transfer mass to the four reserves, keeping the cap of one quarter. We test signed triples with tolerance $10^{-10}$. We count a display as stable when its computed radius exceeds the budget by more than $10^{-12}$. Only the first fraction allows the baseline to vary. Area averages the fixed radius capped at one.

| Method | Vary 5% | Fixed 5% | Fixed 10% | Fixed 25% | Area |
|---|---:|---:|---:|---:|---:|
| Canopy | 0.651 | 0.708 | 0.474 | 0.099 | 0.128 |
| Axis | 0.651 | 0.729 | 0.469 | 0.073 | 0.131 |
| Corner | 0.667 | 0.724 | 0.500 | 0.089 | 0.142 |
| Free | 0.620 | 0.724 | 0.448 | 0.115 | 0.143 |
| CatBoost | 0.599 | 0.677 | 0.464 | 0.115 | 0.141 |
| LightGBM | 0.672 | 0.745 | 0.516 | 0.104 | 0.154 |
| XGBoost | 0.609 | 0.661 | 0.464 | 0.104 | 0.137 |
| Select | 0.615 | 0.719 | 0.417 | 0.099 | 0.129 |

### Effect of the mean constraint

At five percent, calibration raised Canopy's stable fraction from 0.651 to 0.708. At ten percent the fixed result fell to 0.474. LightGBM led at both budgets. At 25 percent on SGEMM neither Canopy fit retained any strict guarantee.

These are 192 model-input pairs per method across the main tasks, with repeated inputs. Different inputs can require different witnesses. Each calibrated set there had 144 to 181 vertices. On Jannis 13 of 70 sets consisted of the starting point alone. In that case stability can be automatic.

### Independent check

The registered single-contrast checks covered 6,644 positive finite boundaries. Their greatest disagreement with the numerical scan was below $1.6\cdot10^{-15}$.

A separate rational check treated all contribution entries and reference logits as exact binary fractions. Of 1,929,984 signed comparisons, 107,388 needed explicit multipliers. The rest were screened as in Section 8. All 50,176 stability decisions agreed across 7,168 rankings and seven budgets.

### From leaves to a checkable failure

On the exported 601-tree SGEMM Select ensemble, we also compute every substitution contribution as a rational number directly from stored leaves. For one constructed input and four constructed references, start with the first two, set $k=3$ and use zero tolerance. At turnover 0.174538872, VWN and VWM tie at 1.215801311. The input logit remains $-9.134446481$ and the reference mean $-2.135935933$. The archive gives exact fractions. A single multiplier and 65 screened comparisons suffice.

## Relation to earlier work

### Reference uncertainty

The single-reference decomposition follows Merrick and Taly [1]. Laberge and Pequignot [12] give path formulas for trees, including grouped games. Laberge and coauthors [13] change background sampling for a global fairness audit and penalize discrepancies between the distributions of model outputs. Hentschel [14] constructs prediction-neutral backgrounds. Here we retain the mean score of an existing panel, restrict each atom and ask for the first local loss of signed separation.

Cifuentes and coauthors [15] study uncertain binary product distributions and questions including sign ambiguity and dominance. In that setting products of unknown marginals enter the game. Our admissible distributions mix complete rows. The resulting contrast is linear in their weights.

Goldwasser and Hooker [16] study statistical ranking guarantees under random estimation. Hwang and coauthors [17] measure disagreement across runs. Zhu and coauthors [18] give intervals under uncertainty in tree leaves. Our certificates concern one fixed ensemble and a finite change of the reference measure. They have no sampling coverage level.

### Geometry and scope of the contribution

The vertex argument follows standard results on balanced sampling [2] and hypersimplex geometry [3]. Extremal expectations under a variation constraint and the inverse problem have substantial precedents [4]. The inversion step follows a slope-selection technique [5]. Box-constrained optimization with fixed rank has general algorithms [6]. Uniform approximation duality under moment matching is classical [7].

The useful combination here is an auditable first-failure procedure for signed membership, its connection to turnover of capped empirical panels, and sharp conditions for transferring a uniform approximation bound to those panels. The conditions concern every linear contrast. They can be conservative for a specific display. We make no general priority claim for the component algorithms.

### Reproducibility

The companion archive contains both training registrations, complete validation histories, executable checks and three browser demonstrations. It excludes original data and individual test predictions. The empirical comparison uses only binary targets and finite numerical fields. Cook County does not endorse or warrant the derived results.

## References and software

### Mathematical and algorithmic sources

[1. Merrick and Taly. The Explanation Game. Proposition 1.](https://arxiv.org/pdf/1909.08128#page=8)

[2. Deville and Tillé. Efficient balanced sampling. Proposition 1.](https://doc.rero.ch/record/296198/files/914893.pdf#page=5)

[3. Edelsbrunner et al. Hypersimplex faces, p. 3.](https://arxiv.org/pdf/2212.11380#page=3)

[4. Charalambous et al. Extremum problems with total variation. Section IV-B.](https://arxiv.org/pdf/1301.4763#page=18)

[5. Dillencourt, Mount and Netanyahu. Randomized slope selection. Sections 2 and 3.](https://cccg.ca/proceedings/1991/paper33.pdf#page=2)

[6. Novoselnik, Spudić and Baotić. Hyperplane search. Equation 11 and Proposition 2.](https://arxiv.org/pdf/1804.01377#page=5)

[7. Wu and Yang. Minimax rates of entropy estimation. Appendix E.](https://arxiv.org/pdf/1407.0381)

### Models and data

[8. Hornung and Boulesteix. Interaction Forests. Figure 1.](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=10)

[9. Bertin-Mahieux. YearPredictionMSD. UCI Machine Learning Repository.](https://doi.org/10.24432/C50K61)

[10. Paredes and Ballester-Ripoll. SGEMM GPU kernel performance. UCI.](https://doi.org/10.24432/C5MK70)

[11. Cook County Assessor's Office. Archived residential property characteristics.](https://datacatalog.cookcountyil.gov/d/bcnq-qi2z)

[Supplementary data. Jannis, OpenML 43977.](https://www.openml.org/d/43977)

### Explanations and uncertainty

[12. Laberge and Pequignot. Understanding Interventional TreeSHAP.](https://arxiv.org/pdf/2209.15123#page=9)

[13. Laberge et al. Fool SHAP with Stealthily Biased Sampling. Section 4.](https://arxiv.org/pdf/2205.15419#page=5)

[14. Hentschel. Prediction-neutral backgrounds and the CBaseline implementation.](https://ludgerhentschel.github.io/cbaseline/concepts.html)

[15. Cifuentes et al. The Distributional Uncertainty of the SHAP Score.](https://arxiv.org/pdf/2401.12731#page=4)

[16. Goldwasser and Hooker. Statistical Significance of Feature Importance Rankings.](https://proceedings.mlr.press/v286/goldwasser25a.html)

[17. Hwang et al. Explanation Multiplicity in SHAP.](https://arxiv.org/pdf/2601.12654)

[18. Zhu et al. Interval-valued SHAP in Tree-Based Models.](https://arxiv.org/pdf/2610.11953)

### Study materials

[BoostPaths. Study 244. Implementation, training protocol and verification.](https://github.com/AdamCage/BoostPaths/tree/v0.75.0/research/horizon244)
