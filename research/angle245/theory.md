# When should a threshold give way to a two-feature split?

## When should a threshold give way to a two-feature split?

A new split moves two rows in a thousand. Can such a small change justify paying almost nothing for searching another field?

### Abstract

We compare thresholds and two-field Boolean gates at a node of a boosted tree. Shrinking child differences makes each incremental gain a squared projection with a scalar weight. Two sharp upper bounds for replacing a threshold lead to different prices. The first charges for the angle between partitions. The second protects against an arbitrarily strong signal along the original split. Their ratio is unbounded, even for balanced children.

Under independent Bernoulli outcomes with a genuine one-field signal, we construct a design on which the angular rule selects a spurious pair with probability tending to one. In a finite example the rule passes its threshold by a factor above two. Nearly every assignment of the labels with the same two class counts does as well.

### From a score to a test

For a binary anchor at a root we count label assignments that preserve its selection against every threshold of a second field. A second counter tracks whether any of five gates crosses a common level. This gives an exact conditional tail for one field and sharp bounds from marginal event counts for several. The test is a separate small-sample diagnostic.

On three development tasks AngleBoost meets the planned log-loss criterion against CatBoost, LightGBM and XGBoost. A constant fee gives a lower mean loss. On two new tasks the primary model trails two libraries on average. Under a ten percent mass transfer preserving the reference logit, its signed leading triples are less stable than LightGBM's on the development panel.

## A tree of centered jumps

Consider one Newton step for binary log loss. Write $p_i$ for the current probability, $g_i=y_i-p_i$, $h_i=p_i(1-p_i)>0$ and denote the node totals of $g_i$ and $h_i$ by $G$ and $H$. All weights stay fixed throughout this tree. For a nonconstant bit $B$ let $H_B$ and $G_B$ be sums on its right child. Define

$$
q_B=H_B/H,\quad V_B=Hq_B(1-q_B),\quad T_B=G_B-q_B G.
$$

Use a constant at the root and a column $b_B=B-q_B$ on each internal node, set to zero elsewhere. The fitted step $f$ sums the constant $a$ and the path terms $\delta_B b_B$. Each coefficient is a right-minus-left jump of the fitted Hessian-weighted child means. Fix $\lambda>0$.

### Proposition 1. One objective for a fixed tree

The penalized quadratic sum below is maximized by $a=G_{\rm root}/(H_{\rm root}+\lambda)$ and $\delta_B=T_B/(V_B+\lambda)$. Adding a split to a terminal node increases the optimized objective by $S_B=T_B^2/(V_B+\lambda)$, before any fee.

$$
2\sum_i g_i f_i-\sum_i h_i f_i^2-\lambda\left(a^2+\sum_B\delta_B^2\right).
$$

Proof. A descendant column has weighted sum zero on its support. An ancestor column is constant there. Other columns have disjoint support, so every cross term vanishes. The squared norm of $b_B$ is $V_B$, its linear coefficient is $2T_B$, and each scalar quadratic has a unique maximum. Descendant terms average to zero on either child, proving the jump interpretation.

### Why leaf shrinkage can rank the cuts differently

Take a parent with zero gradient and equal child masses $H/2$. Let the right gradient be $t$. Independent child scores with the same leaf precision give $2t^2/(H/2+\lambda)$, while the jump score is $t^2/(H/4+\lambda)$. The jump pays twice the effective precision in the balanced case. For unequal masses the two denominators no longer differ by one fixed rescaling across candidates.

A fee depending only on the proposed partition and the axis can be subtracted locally. We keep the full step for construction and shrink the fitted tree by a learning rate afterward. These identities concern one working quadratic. They give no guarantee of optimal topology or optimal logistic risk after repeated fitting.

## The geometry of replacing an axis

At one node let $A$ be the best eligible one-field partition. Orient both bits arbitrarily. In Euclidean coordinates define

$$
z_i=g_i/\sqrt{h_i},\quad u_{Bi}=\sqrt{h_i}(B_i-q_B)/\sqrt{V_B},\quad c_B=V_B/(V_B+\lambda).
$$

Write $u=u_A$, $v=u_B$, $\rho=u^\top v$ and $s^2=1-\rho^2$. The vectors are unit length. The gain of the new split is $c_B(v^\top z)^2$. Replacing $A$ by $B$ improves the uncharged score by

$$
D_B=S_B-S_A=z^\top(c_Bvv^\top-c_Auu^\top)z.
$$

### Proposition 2. A sharp bound on total energy

For two fixed noncollinear directions, the smallest coefficient in $D_B\leq L_B\Vert z\Vert^2$ valid for every $z$ is

$$
L_B=\frac{c_B-c_A+\sqrt{(c_B-c_A)^2+4c_Ac_Bs^2}}{2}.
$$

Proof. Restrict the operator to the span of $u,v$. Its trace is $c_B-c_A$ and its determinant is $-c_Ac_Bs^2$. The larger root is positive and achieved on its eigenvector. The operator vanishes outside that span, so one can also replace total energy by energy projected onto the span. For collinear binary splits the two partitions agree up to complementation. Then both the gain difference and the coefficient are zero.

The price in AngleBoost is $\tau L_B$ with $\tau=2\log(5(d-1))$ for $d>1$ fields. The multiplier is at most $c_B$ and is unchanged by swapping children on either split. For equal shrinkage $c_A=c_B=c$ it is $cs$. It discounts gates close to the anchor in the assignments of training rows, even if the two raw fields have low correlation.

### Two checks on scale

For equal shrinkage and balanced bits, let $f$ be the weighted fraction of observations that switch children after the better of the two orientations. Then $\rho=1-2f$ in that orientation, since the standardized bits take values of opposite sign with equal magnitude after division by $\sqrt{h_i}$. It follows that

$$
L_B/c=2\sqrt{f(1-f)},\qquad 0\leq f\leq1/2.
$$

Exchanging one percent of total mass gives a multiplier about 0.199 times the common shrinkage. Exchanging half gives the full factor. For unequal shrinkage the determinant term also depends on the marginal masses. The replacement comparison is then directional.

## A bound that removes the axis signal

Suppose $s>0$. Put $X=u^\top z$, $w=(v-\rho u)/s$, $Y=w^\top z$, and let $p_a$ be the weighted fraction with $B=1$ on side $A=a$ at this node. Use $H_a$ for that side's mass. The slope $\beta=p_1-p_0$ lies in $[-1,1]$. Weighted projection onto the intercept and $A$ gives

$$
\rho=\beta\sqrt{V_A/V_B},\qquad R=\sum_{a=0}^1 H_a p_a(1-p_a)=V_Bs^2.
$$

### Proposition 3. Sharp residual bound

For a fixed pair the smallest uniform multiplier of $Y^2$ is

$$
K_B=\frac{c_Ac_Bs^2}{c_A-c_B\rho^2}=\frac{R}{R+\lambda(1-\beta^2)}.
$$

Indeed $a=c_A-c_B\rho^2$ is strictly positive. Substituting $\rho$ gives $a=V_A[R+\lambda(1-\beta^2)]/[(V_A+\lambda)(V_B+\lambda)]$. Completing the square yields

$$
D_B=-a\left(X-\frac{c_B\rho s}{a}Y\right)^2+K_B Y^2.
$$

Equality is attainable by choosing $X$ to cancel the square for any $Y$. Thus $L_B\leq K_B\leq1$. For identical or opposite bits set both prices to zero, since there is no possible improvement.

### A large difference near agreement

If both bits are balanced, then $K_B=c$ for every noncollinear pair. In contrast $L_B=cs$. At a fixed positive mass a tiny exchange can make their ratio arbitrarily large. This is the cost of allowing an arbitrary signal parallel to the anchor. With $E[g_i]/h_i$ constant on each of its sides, $E[Y]=0$ for fixed weights and bits, while $E[X]$ need not vanish.

## Five shapes share two new directions

Fix two binary cuts $A,C$. Consider the four indicators of individual cells and the off-diagonal $A\oplus C$. Within side $a$ of $A$ form the centered column of $C$, weight by $\sqrt{h_i}$ and normalize to unit norm. Denote the pre-normalization squared norm by $W_a$ and the inner product of the unit vector with $z$ by $Z_a$. Set $Z_a=0$ on a constant side.

For a corner on side $a$ the residual coordinate $Y$ is $\pm Z_a$ whenever defined. For the diagonal, the residual of $C$ enters with opposite signs in the two groups. Hence

$$
Y=\frac{\sqrt{W_0} Z_0-\sqrt{W_1}Z_1}{\sqrt{W_0+W_1}}.
$$

Taking maxima over the five nontrivial alternatives gives simultaneous inequalities. Ratios with zero denominator and zero improvement are omitted.

$$
\max_B D_B/K_B\leq Z_0^2+Z_1^2,\quad
\max_B D_B/L_B\leq X^2+Z_0^2+Z_1^2.
$$

### A reference distribution under fixed directions

Suppose $z$ is Gaussian with identity covariance and mean in the span of the weighted intercept and anchor. The first right-hand side has a chi-square law with at most two degrees of freedom. For $M$ preselected second cuts, the probability of any $D_B>K_B\,2\log(M/\alpha)$ is at most $\alpha$, by the two-degree tail and the union bound. There is no factor five. With zero mean, the spectral bound for a single fixed gate also gives a one-degree tail by dropping the negative eigenvalue.

For independent Bernoulli labels with true working probabilities, a fixed projected coordinate $e^\top z$ for a unit vector $e$ has variance one. Use the largest value of $|e_i|\max(p_i,1-p_i)/\sqrt{h_i}$ across rows as a uniform bound $B$ on its summands. Bernstein's two-sided inequality [14] bounds the probability of exceeding the following magnitude by $2\exp(-x)$.

$$
Bx/3+\sqrt{2x+(Bx/3)^2}.
$$

Apply this to a fixed positive eigenvector of the difference operator. A large influence from one rare row can require a substantially larger price than the Gaussian approximation.

The implemented price counts fields and shapes, omitting the search over thresholds. The assumptions above exclude a selected anchor, reused responses from earlier trees and general logistic noise. The next sections address selection at a single root under a different, finite model.

## Selection can change the attainable bound

The inequalities hold pointwise even when the axis was selected. The witnesses for sharpness, however, may make another axis win. Consider two independent bits with equal Hessian mass one in each cell. Let $B=A C$ indicate the top right cell and use $\lambda=2$. Then

$$
c_A=c_C=1/3,\quad c_B=3/11,\quad u_A^\top u_C=0,\quad
u_A^\top u_B=u_C^\top u_B=1/\sqrt{3}.
$$

In the two-dimensional span take $z=Xu_A+w$ so $Y=1$. Maximizing over $X$ requires $X=3\sqrt{2}/8$. But $u_C^\top z=1/\sqrt{2}$, so $C$ beats $A$. The bound using only the squared coordinate $Y^2$ still permits attaining equality by adding a component outside that span. Bounding by all off-axis energy removes this freedom. The spectral optimum has no such freedom.

### Proposition 4. Selection can strictly lower the spectral optimum

In this example every spectral maximizer of unit norm lies in the same span. Choose its sign to have $Y>0$. The eigenvector equation yields

$$
X/Y=c_B\rho s/(a+L_B)<3\sqrt{2}/8<1/\sqrt{2}.
$$

The competitor has projection $Y/\sqrt{2}$. The maximizing line is excluded by the necessary condition $|u_A^\top z|\geq|u_C^\top z|$. On the compact subset of the unit sphere satisfying this condition the maximum is strictly smaller. This proves the claim without relying on unattainable label configurations.

### Numerical size of the restriction

Let $x,y,v$ denote the orthonormal directions of the two axes and their centered product, with signs chosen to favor the corner. Then the scaled anchor vector is $x/\sqrt{3}$ and the scaled gate is $(x+y+v)/\sqrt{11}$. Restricting to either boundary makes the two axis projections equal up to sign. Projecting the scaled vectors onto those hyperplanes gives a larger positive eigenvalue of $(7+\sqrt{313})/132$ on the same-sign boundary and $1/11$ on the other. The unrestricted value was $(\sqrt{67}-1)/33$.

The example separates two reasons to condition. Restricting the allowable gradient vectors changes a deterministic maximum. Restricting the sampled labels changes a tail probability. For the latter we will keep the actual comparison with competing axes throughout the calculation.

## A sharp certificate after axis selection

Write $a=\sqrt{c_A}u$, $b=\sqrt{c_B}v$ and let $r_j$ be the scaled competing axes. By symmetry we may restrict to the closed cone $C$ where $a^\top z\geq0$ and $|r_j^\top z|\leq a^\top z$ for all $j$. For $P=I$ or $P=I-uu^\top$ seek the least $t\geq0$ bounding $D_B$ by $t\Vert Pz\Vert^2$ on $C$. The second choice uses all off-axis energy. Write $C^\circ$ for vectors with nonpositive inner product with all of $C$.

### Theorem 5. A certificate for any number of competing axes

Define $F(q)$ as the least $t\geq0$ such that $qq^\top\preceq aa^\top+tP$, with infinity if none exists. Include the degenerate case $F(a)=0$. Then

$$
t_{\rm sel}=\max_{\sigma\in\{-1,1\}}\ \min_{w\in C^\circ} F(\sigma b-w).
$$

Proof. At fixed $t$ let $E$ be the image of the closed unit ball under the positive square root of $aa^\top+tP$. Its support function at $z$ is the square root of $(a^\top z)^2+t\Vert Pz\Vert^2$. Membership $q\in E$ is equivalent to the matrix inequality by separation. The sum $E+C^\circ$ is closed because $E$ is compact. Its support is the same on $C$ and infinite outside by the bipolar theorem.

For each sign the required linear inequality is precisely membership of $\sigma b$ in that sum. This proves the formula including attainment at the least feasible $t$. Finiteness follows from Propositions 2 and 3. After removing duplicate binary cuts, $u$ lies strictly inside every nontrivial constraint by the positive curvature in Proposition 3. Adding a vanishing multiple of $u$ gives the same supremum for strict victories.

### Recovering a multiplier from a maximizing direction

Let $t>0$ be attained by $z$ with $\Vert Pz\Vert=1$. Choose the sign so that $g=\sigma b$ has $g^\top z>0$. The derivative of the gap in any feasible direction $z+\epsilon y$, $y\in C$, cannot be positive. Dividing by $2g^\top z$ gives the polar vector

$$
w=g-\frac{a(a^\top z)+tPz}{g^\top z}.
$$

Cauchy-Schwarz for the positive matrix $aa^\top+tP$ verifies $F(g-w)\leq t$. The other sign may use a different direction and multiplier.

### Checking the value

A feasible gradient attains the lower bound. For each sign, a nonnegative combination of $-a$ and $\pm r_j-a$ and the matrix inequality prove the upper bound. Our small solver enumerates active faces, including the space where all axis projections vanish. It verifies both witnesses numerically. On the preceding example the total bound falls from 0.21774 to 0.18706. The bound per unit of total off-axis energy $\Vert(I-uu^\top)z\Vert^2$ falls from 0.25000 to 0.24493.

## When the angular rule almost surely fails

Take $N$ pairs, one row from each side of a binary anchor $A$. Outcomes are independent with probabilities $p$ on side zero and $1-p$ on side one, where $0<p<1/2$. Add $N$ binary columns. Column $C_j$ flags only the two rows of pair $j$. Choose a minimum child count between 3 and $N-1$. Each marker alone is ineligible. All $N$ diagonals $A\oplus C_j$ remain balanced and eligible. The response law depends only on the anchor.

### Proposition 6. The angular price can vanish too fast

Use a constant working probability with Hessian $h$, including the empirical intercept whenever both labels occur. Write $k_a$ for successes on side $a$, $J=k_1-k_0$, $V=Nh/2$ and $c=V/(V+\lambda)$. A reversed pair has labels $(1,0)$. Toggling it increases the signed count gap by two.

$$
D_B=\frac{(J+2)^2-J^2}{4(V+\lambda)}
=\frac{2c(J+1)}{Nh},\quad L_B=c\sqrt{1-(1-2/N)^2}.
$$

With probability $1-(1-p^2)^N$ a reversed pair exists. Also $J/N$ converges in probability to $1-2p>0$. Since $h\leq1/4$, the improvement divided by $c$ stays bounded away from zero with probability tending to one. The angular fee divided by $c$ is $O(\log N/\sqrt{N})$. Hence with probability tending to one a pair replaces the correct axis. This conclusion needs only the availability of the diagonal. The chosen rule may be a corner.

For $N=512$ and $p=0.3$, the sufficient event is at least one reversal and $J\geq88$. Because $J+N$ is binomial with 1,024 trials and probability 0.7, a union bound gives probability above 0.9999. The example uses a growing number of sparse marker fields. It is an obstruction to a uniform guarantee, without estimating how frequently the issue arises in practice.

### What changes in the population?

Replace labels by their expectations and use the working probability one half. The centered signal then lies along $u$. Its projection on a diagonal is reduced by the factor $1-2/N$. At equal shrinkage the change in gain is strictly negative. Finding a reversal in the sample amounts to selecting a favorable noise realization.

A reversal remains eligible only because the algorithm tests the child counts of the combined rule itself. Requiring both constituent cuts to meet the standalone minimum would remove these markers. It would also remove some viable joint partitions, and it would change the candidate set of the benchmark.

## Conditioning on the winning axis

Fix the rows, one binary anchor $A$, and $m$ other ordered fields with predetermined bin boundaries. Assume independent labels whose probabilities under the null are constant within each side of $A$. The two probabilities may differ. Condition on the numbers $k_0,k_1$ of positive responses among $n_0,n_1$ rows. Each label assignment satisfying these two counts has the same probability. Their number is

$$
F=\binom{n_0}{k_0}\binom{n_1}{k_1}.
$$

Assume $0<k_0+k_1<n_0+n_1$. Use an interior working probability fixed given the counts, so $h>0$. This includes the empirical intercept. Compare all eligible axis cuts, with $A$ first on exact ties. Let $E_j$ mean that no threshold of field $j$ strictly beats $A$. The anchor selection event is $E=\cap_j E_j$. The observed assignment must belong to $E$.

### A statistic that includes threshold search

For each eligible alternative gate form its positive improvement divided by the chosen multiplier, either $L_B$, $K_B$ or 1. Treat a null improvement as zero. For field $j$, let $T_j$ be the maximum over its thresholds and five shapes, taking an empty maximum as zero. With $T=\max_j T_j$, the inclusive tail for an observed value $t$ is

$$
P(T\geq t\mid E,k_0,k_1)=\frac{|\{y\in E:T(y)\geq t\}|}{|E|}.
$$

This is super-uniform under the conditional null. Sort assignments in $E$ by decreasing statistic and give each tied block its last rank divided by the number of assignments. At most an $\alpha$ fraction can receive a value at most $\alpha$. Every valid upper bound on this tail also yields a conservative test.

The calculation prespecifies the anchor hypothesis and the statistic. A comparison selected after examining several multipliers needs its own adjustment. Additional thresholds of the anchor itself and adaptive ancestor selection are outside this model.

### Which null is tested?

A rejection means that the second-field scan is surprising under exchangeability of labels within each side. It can detect a main effect missed by the axis as well as an interaction. The interpretation is conditional on both margins. If either side is homogeneous there is no label variation on that side. When the two counts fix every label, the tail is one.

## Counting two paths through a sorted field

### Theorem 7. Exact single-field tail

For one second field sort rows by bin. At each prefix keep two integer counters at state $(u_0,u_1)$, the successes seen on each side. The first counts prefixes surviving the axis comparison. The second counts those that also stay strictly below the observed level. Initialize both counters to one at $(0,0)$ and all others to zero for a positive level.

Append one row on side $a$. Copy both counters to the two possible successor states, adding counts that meet. Discard states that cannot reach the prescribed totals. At the end of each distinct bin except the last, apply two filters.

### Filter 1. Could the anchor still win?

Let $i_a$ count rows of side $a$ seen so far. The competing unary prefix contains $i_0+i_1$ rows and $u_0+u_1$ positives. For $r$ rows with $v$ positives the score under common weights is

$$
S(r,v)=\frac{(v-r(k_0+k_1)/n)^2}{hr(1-r/n)+\lambda},\qquad n=n_0+n_1.
$$

If the unary cut is eligible and strictly beats the anchor, delete both counters at this state.

### Filter 2. Has a gate already hit the level?

The four cells have counts $(i_a,u_a)$ or $(n_a-i_a,k_a-u_a)$. A diagonal combines opposite cells. All five scores and all multipliers are functions of this state. If any eligible gate reaches the level, zero only the second counter. Always check joint eligibility separately from unary eligibility.

Proof. Each prefix labels its last row uniquely, and all future filters use only the two counts and the fixed prefix sizes. The recurrence therefore counts every permissible path exactly once. At the terminal state $(k_0,k_1)$, the first counter is the denominator and their difference is the numerator. At level zero return one.

Tied rows may be processed in any fixed order inside a bin. For a block with $u$ rows of side zero and $v$ rows of side one, the number of increments by $(a,b)$ in the two counts is $\binom{u}{a}\binom{v}{b}$. This follows by choosing the positive positions separately on each side. Filtering inside a tie would introduce thresholds that do not exist. The implementation therefore advances individual rows but applies both filters only at the end of the block.

## Several fields with unknown dependence

For each field compute $e_j=|E_j|$ and $b_j=|\{y\in E_j:T_j(y)\geq t\}|$ by the same recursion at the common observed threshold. The events share the same $F$ assignments. Put

$$
M=\max\left(1,F-\sum_j(F-e_j)\right),\quad U=\min_j e_j.
$$

### Theorem 8. Sharp interval from marginal counts

Assume only a nonempty selection event and the supplied field counts. The joint conditional tail lies in

$$
\left[\max\left(0,1-\frac{\min_j(e_j-b_j)}{M}\right),
\quad\min\left(1,\frac{\sum_j b_j}{M}\right)\right].
$$

Proof. Write $q=|E|$. The union bound on selection failures gives $M\leq q\leq U$. Inside $E$ the number of hits cannot exceed the sum of the individual hit counts. Every miss must belong to all field miss sets, so their smallest size bounds the number of misses. Substituting the smallest admissible denominator in each expression gives the bounds.

### Why these marginal bounds are sharp

Arrange selection failures to cover exactly $F-M$ positions. Each failure set has size at most $F-M$, and together they have sufficient size. This can be done by laying consecutive sets along a circle of $F-M$ positions, omitting the construction when there are no failures. Exactly $M$ positions survive all fields.

For the upper endpoint place $\min(b_j,M)$ hits of each field inside the survivors, spreading them to maximize their union. For the lower endpoint nest $\min(e_j-b_j,M)$ misses there. Fill the remaining eligible positions outside the common intersection to reach the given counts. Both arrangements work with integer masses.

Sharpness refers to arbitrary couplings with these counts. A known row ordering can constrain them, as can knowing which fields hit together at the observed labels. In particular a zero lower bound may hold even when we already know one assignment hits.

### When the bound is informative

If many competing axes can individually displace the anchor, the lower bound on surviving assignments can fall to one. The upper endpoint can then be one for every observed hit. Conversely, when the anchor defeats almost all univariate alternatives across the conditional assignments, the correction for selection is small. A narrow interval is a property of the counts, independent of how fast the recursion runs.

## Exact comparisons and a worked example

For a fixed field the number of states per prefix is at most $(1+\min(k_0,n_0-k_0))(1+\min(k_1,n_1-k_1))$. Two successive layers suffice. After sorting, arithmetic work is linear in row count times this bound. The integers can use a linear number of bits. This is a small-root calculation with at most cubic arithmetic work per field.

For rational inputs the angular level for $D_B>0$ has the form below with $b=c_B-c_A$ and $r=c_Ac_Bs^2>0$.

$$
D_B/L_B=\frac{D_B}{2r}\left(\sqrt{b^2+4r}-b\right).
$$

To compare two such levels reduce the question to the sign of $x+\sqrt{a}-\sqrt{b'}$ with rational arguments. First check whether $x+\sqrt{a}$ is negative. Otherwise square both sides of the comparison. The remaining sign involves just one square root and can be evaluated by sign checks and a rational square. This keeps ties exact.

### Fourteen rows, two ordered fields

Each digit below denotes one row. The columns separate the two sides. Use $\lambda=2$, the mean response as working probability, minimum child count two and the angular multiplier. We constructed this example to illustrate a small tail.

| Quantity | First seven | Last seven |
|---|---:|---:|
| Anchor | 0000000 | 1111111 |
| Labels | 0111111 | 0101010 |
| First field | 3321201 | 1020202 |
| Second field | 3321022 | 1123202 |

There are $7\cdot35=245$ assignments. At the observed level 9.01078 the two marginal counts are $(199,7)$ and $(232,2)$. The first field alone gives $7/199$. With both fields $M=186$ and the upper bound is $9/186$. Exhaustive enumeration gives $9/188$. The implementation checks coverage at every selected assignment, including ties.

### A check at the five percent level

Among the 199 assignments where the anchor beats the first field, seven have an upper endpoint at most 0.05. Requiring the anchor to beat both fields leaves 188 assignments and nine rejections. These are counts from the exact null distribution of a small constructed design. They are not estimates from independent data.

## A closed form for the matched markers

### Corollary 9. Exact tail for all five shapes

Take the paired design with $0\leq k_0\leq k_1\leq N$, both classes present, $h>0$ and a minimum child count from 3 to $N-1$. The anchor always wins. The two small corners of each marker contain one row apiece and are ineligible. Each remaining corner removes a single row from an anchor side. The maximum over all these corners is fixed by the two success totals, since every row can be removed.

With no reversed pair, a diagonal leaves the gap $J$ unchanged or decreases it by two. The latter requires $J\geq1$ and cannot increase its square. Every reversal instead raises $J$ by two. All diagonal multipliers agree. The observed inclusive tail is therefore one unless a reversal occurs and its level strictly exceeds the best corner. In that case the tail is

$$
1-\frac{\binom{k_1}{k_0}}{\binom{N}{k_0}}.
$$

Indeed, no reversal means the first side's successful indices form a subset of the second side's. Given that second set, the first is uniform among all subsets of its prescribed size. The computation is exact even when brute-force enumeration would be prohibitive.

### How large is a misleading improvement?

With $N=512$, counts 154 and 358, $\lambda=3$ and at least one reversal, the angular level is 36.27 against a nominal price of 15.70. The conditional tail is one minus approximately $2.06\times10^{-30}$. The flat and residual levels are only 3.06 and 3.20. Both decline the replacement at this price. Neither rule has a general selective guarantee.

## From a local contrast to a classifier

### Search and fitting

We encode finite numeric inputs by up to 128 bins using the training portion of a fit. At each node we scan the occupied thresholds of all fields for the best eligible axis. With this first cut fixed, we scan every second field and occupied threshold for the four corners and the diagonal. Children may continue to split after any of these gates. A pure axis remains available. The comparison uses the unhalved gain scale throughout.

We require at least 16 rows per child. Tiny Hessian masses are excluded. The floating-point implementation requires improvements above $10^{-10}$. Exact ties keep the earlier rule. No gate using two new thresholds can enter a node with no eligible axis. Joint search is therefore incomplete. In particular a pure parity with many noise fields may fail if the wrong anchor wins.

### Reusing work

For the selected axis we build histograms on the smaller side and subtract from the parent to obtain the other side. The two sets of prefix sums give every four-cell table for a second cut in constant time per threshold. Within each anchor side, reconstruct the winning gate by changing only the smaller set of rows whose membership must flip from an all-in or all-out assignment. Subtraction gives the other child. The number of changed rows cannot exceed the smaller child size.

With $n$ rows, $d$ fields, $b$ bins and depth $D$, the histogram pass at each level costs at most order $nd$. Scanning bins costs order $bd$ per offered node. The extra histogram stack has order $Dbd$ entries. Input storage, row buffers and the stored tree are separate. A depth-limited array may have unused slots.

### Two distinct uses of the same statistic

The classifier uses the price directly. The root test is a companion calculation with exact arithmetic, supplied bins and a binary anchor. It does not modify the benchmark fits, recalibrate later nodes, or validate the selection of an entire tree.

## A comparison designed before test scoring

The primary procedure, AngleBoost, chooses one of three paths by validation log loss. The matched jump controls allow axes only (Jump), free replacement (Open), or a fixed price (Flat). The leaf-regularized controls are Axis, Free and Canopy, the last with a fixed price. Residual is diagnostic and uses only E. No method is selected across this list.

| Path | Depth | Rate | L2 | Role |
|---|---:|---:|---:|---|
| A | 6 | 0.12 | 2 | Primary |
| B | 8 | 0.09 | 2 | Primary and factorial |
| C | 8 | 0.09 | 6 | Factorial only |
| D | 8 | 0.05 | 2 | Factorial only |
| E | 8 | 0.05 | 6 | Primary and factorial |

Each validation run stops after 50 rounds without a strict improvement or 1,536 rounds. We keep the earliest minimum and refit on all training rows. On known tasks we reuse the complete library searches of study 244. On two new sources we run five fixed proposals per library. CPU totals charge all validation trials and the single refit, including archived costs. The budgets differ. Timing is single-thread process time with concurrent jobs.

### What counts as a win?

The development panel combines three sources equally. Year asks whether a recording dates from 2000 onward with the published split by artist. SGEMM thresholds median runtime at 100 ms on a fixed grid. Cook predicts the recorded presence of a garage in held-out neighborhoods. Training sizes are 463,715, 193,280 and 183,413. Two validation splits share each test.

We require lower mean loss and wins on at least two of three tasks for each of Jump, Flat, Canopy and the three libraries. The tolerance is $10^{-12}$. Ten Jannis splits are a separate diagnostic. New data remain separate too. We measure AUC and Brier score secondarily.

### Separation of decisions and test measurements

Before evaluating any new outer model we record the digests of the search code, data definitions, validation curves and chosen lengths. The 655 validation trajectories include 261 from study 244. The 198 primary or diagnostic choices and 60 named fixed-setting evaluations share 232 unique jobs. Of these, 66 reuse a previous result and 166 require fitting. A second run checks new curves, refits and explanation summaries, excluding clocks.

A supplementary analysis reconstructs 42 selected fits and averages contrasts per row before grouping by test profile for Year, by row for SGEMM or by neighborhood for Cook. The paired intervals condition on fitted models. We use a separate family of 18 comparisons for each panel and a Bonferroni adjustment within each.

## How to read the explanations

For a fixed input and reference row, a coalition keeps the input on its included fields and substitutes the reference elsewhere. The value is a logit. We compute Shapley values of original fields. Repeated appearances of one field in a path use the same coalition bit. No extra player represents a corner or diagonal.

### Exact sums for a gate

A gate with two fields has a truth table on at most two coalition bits for a fixed input-reference pair. Expand a path as a sum of mutually exclusive constraints. For each allowed assignment extend the current set of forced input and reference fields. Drop inconsistent assignments and keep each repeated assignment only once. A leaf score contributes for every compatible assignment leading to it.

For a term forcing $a$ fields in and $b$ out, a required field is pivotal when the other required fields precede it in random order and every excluded field follows it. An excluded field has the opposite effect when it comes after all required fields and before the other excluded ones. Ignoring unconstrained positions gives the weights below whenever the corresponding type exists.

$$
\phi_{\rm in}=\frac{(a-1)!\,b!}{(a+b)!},\qquad
\phi_{\rm out}=-\frac{a!\,(b-1)!}{(a+b)!}.
$$

Linearity across assignments, leaves, trees and references finishes the calculation. The expansion can grow exponentially with path length. A compact split need not produce a sparse explanation.

### Stress test of the leading three

For the same 32 test rows per split we average over four training references. Four reserves start at zero weight. Cap each weight at one quarter and preserve the mean reference logit. Find the smallest mass transfer that loses a leading sign or strict top-three separation. We use the numerical audit of study 244, checking the active contrast by rational duality when it has a positive finite boundary. Changing the background is a sensitivity test. It does not establish a causal or human interpretation.

We compare the extracted scores with the native logit and each reference prediction. The tolerance is 0.0005 for XGBoost, whose extracted splits are evaluated on single-precision inputs. For the other methods the tolerance is one hundred-millionth. We never redistribute a reconstruction residual across features.

## Prediction on the development panel

Entries are test log losses, averaged over validation splits inside each source. CPU is mean seconds of process time for search and refit. The library comparison reuses the full registered paths of study 244.

| Model | Year | SGEMM | Cook | Mean | CPU (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Axis | 0.489598 | 0.005435 | 0.165381 | 0.220138 | 620.2 |
| Canopy | 0.489318 | 0.005203 | 0.164801 | 0.219774 | 703.2 |
| Free | 0.491051 | 0.004625 | 0.164591 | 0.220089 | 752.2 |
| Jump | 0.489569 | 0.005084 | 0.165264 | 0.219973 | 645.0 |
| Open | 0.489711 | 0.004726 | 0.165199 | 0.219879 | 859.3 |
| Flat | 0.487880 | 0.005063 | 0.165020 | 0.219321 | 784.3 |
| Angle | 0.489236 | 0.005042 | 0.164822 | 0.219700 | 819.6 |
| Residual | 0.488763 | 0.005344 | 0.164869 | 0.219659 | 543.8 |
| CatBoost | 0.488753 | 0.007288 | 0.165655 | 0.220565 | 993.7 |
| LightGBM | 0.489998 | 0.005073 | 0.164813 | 0.219961 | 625.8 |
| XGBoost | 0.489558 | 0.005317 | 0.165150 | 0.220008 | 762.0 |

### The predeclared comparison

Angle wins two tasks against CatBoost, two against LightGBM and three against XGBoost. Its mean improvements are 0.000865, 0.000261 and 0.000308 respectively. It also satisfies the criterion against Jump and Canopy. It wins two tasks against Flat but loses on the mean. Flat, a prespecified control, has the best mean log loss of the eleven. These results do not authorize replacing the primary method.

Mean AUC is 0.894912 for Angle, 0.894590 for Flat and 0.893865 for LightGBM. Mean Brier scores are 0.068400, 0.068262 and 0.068567 respectively. Angle uses about 31 percent more CPU than LightGBM and 18 percent less than CatBoost by this accounting.

### Sensitivity to the sampled test rows

Only SGEMM against CatBoost has a paired interval excluding zero after adjustment for 18 comparisons. Angle reduces log loss by 0.002246, with an adjusted interval of [0.001208, 0.003283] for the reduction. Against LightGBM on SGEMM the reduction is 0.000031. Removing a single test configuration can reverse its sign. The success criterion is descriptive.

## Price and coefficient ablations

### Which change mattered on Year?

The factorial comparison holds depth at eight. Columns B and C use rate 0.09, D and E use 0.05. Within each pair, the first column uses precision two and the second six. These are outer scores of settings fixed before the comparison.

| Model | B | C | D | E |
| --- | ---: | ---: | ---: | ---: |
| Axis | 0.494843 | 0.492365 | 0.490564 | 0.489598 |
| Canopy | 0.492679 | 0.492439 | 0.489190 | 0.489318 |

Slowing the rate helped both methods at both precisions. Increasing the precision helped Axis. It slightly hurt Canopy at the slower rate. The mean loss of Canopy fell from 0.492679 to 0.489318 by adding E to its validation choices. Much of the gain over study 244 is therefore already available to the leaf fit.

### Comparing the prices directly

The following rows fix E on all three tasks. Pairs gives the fraction of internal nodes using two fields, averaged equally over fits. All rows use the same jump rule.

| At E | Year | SGEMM | Cook | Mean | Pairs (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jump | 0.489569 | 0.005480 | 0.165252 | 0.220100 | 0.0 |
| Flat | 0.487880 | 0.005315 | 0.164968 | 0.219388 | 5.4 |
| Angle | 0.489236 | 0.005329 | 0.164990 | 0.219852 | 22.8 |
| Open | 0.489711 | 0.004658 | 0.165160 | 0.219843 | 97.7 |
| Residual | 0.488763 | 0.005344 | 0.164869 | 0.219659 | 7.8 |

At matched E, Flat improves on Angle on all three tasks. Their ordering on SGEMM and Cook reverses under independent validation choices. Open uses pairs at almost every split, with the best SGEMM score in this group and the worst Year score.

In the two primary Year fits, Angle used 216,217 joint splits. In 121,891 cases at least one child split again. Flat used only 46,939 joint splits. The aggregate count differs by more than a factor of four. Both methods have a similar attribution size on Year. Comparing the jump family with old leaf fits also changes clipping and Hessian evaluation.

## Two held-out sources

Each new problem has a single test. For Pacific buoys, use other simultaneous readings to recover the sign of the zonal wind component. The test begins in 1997 after a one-month gap, with 122,034 training and 27,417 test rows. For video metadata, predict the Music category from encoding properties. Linked video IDs and identical profiles stay together, yielding 104,622 training and 27,158 test rows. Jannis is a separate, previously used diagnostic.

| Model | Buoys | Video | New mean | Jannis |
| --- | ---: | ---: | ---: | ---: |
| Axis | 0.487501 | 0.373394 | 0.430448 | 0.439638 |
| Canopy | 0.488470 | 0.373354 | 0.430912 | 0.439172 |
| Free | 0.506030 | 0.372939 | 0.439485 | 0.438633 |
| Jump | 0.498221 | 0.372838 | 0.435530 | 0.438416 |
| Open | 0.488055 | 0.373425 | 0.430740 | 0.438619 |
| Flat | 0.491327 | 0.373295 | 0.432311 | 0.437426 |
| Angle | 0.494097 | 0.372890 | 0.433493 | 0.436746 |
| Residual | 0.494023 | 0.374445 | 0.434234 | 0.436499 |
| CatBoost | 0.520035 | 0.370754 | 0.445395 | 0.438977 |
| LightGBM | 0.491759 | 0.373316 | 0.432537 | 0.440421 |
| XGBoost | 0.490368 | 0.372800 | 0.431584 | 0.441080 |

### New tasks disagree with the development ranking

The best loss for the buoys is from Axis. For video it is from CatBoost. On their mean Angle beats CatBoost, whose loss is high under the temporal shift, and trails LightGBM and XGBoost. The difference from XGBoost on video is only 0.000090. Its sign changes under deletion of a single connected component.

For buoys we group all stations by month and separately by quarter. For video we use 3,634 connected components. All 18 adjusted intervals include zero. The six-quarter analysis is particularly fragile to serial dependence. No replication across temporal splits is available.

On Jannis, Angle beats LightGBM and XGBoost on all ten splits, and CatBoost on six. Residual gives the smallest mean loss. These repeated splits are not ten independent datasets.

## Stability of explanations

Each entry is a percentage on the three development tasks. Size is the fraction of fields needed to collect 90 percent of the absolute attribution mass. Halves compares unordered leading triples between two pairs of references. Reserve replaces the four original references with four others. Agreement is the fraction of three fields shared, ignoring sign.

| Model | Size | Halves | Reserve | At 5% | At 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jump | 45.5 | 60.9 | 56.9 | 70.3 | 49.5 |
| Canopy | 45.5 | 59.9 | 56.9 | 66.1 | 50.5 |
| Flat | 45.7 | 60.4 | 57.8 | 72.4 | 46.4 |
| Angle | 45.9 | 62.0 | 58.9 | 68.2 | 43.8 |
| CatBoost | 44.5 | 58.7 | 57.8 | 67.7 | 46.4 |
| LightGBM | 43.8 | 62.0 | 59.7 | 74.5 | 51.6 |
| XGBoost | 45.4 | 61.1 | 59.5 | 66.1 | 46.4 |

### Two different questions about the reference group

The last two columns report the fraction of inputs whose signed leading triple stays strictly separated for every permitted transfer up to that size. The mean reference logit is fixed. Each input has its own worst transfer. The method checks the whole feasible set of weights within a fixed panel of eight references.

At ten percent Angle retains the triple in 43.75 percent of cases. The three libraries range from 46.35 to 51.56 percent. With no mean constraint the Angle result is 35.42 percent. At five percent it exceeds two libraries but trails LightGBM. A correct additive sum gives little assurance that the same fields will lead after a change of reference weights.

On the two new tasks the ten-percent fractions are 48.44 percent for Angle, 42.19 for CatBoost, 48.44 for LightGBM and 51.56 for XGBoost. The two validation runs of a development task use the same test observations, so the denominators are small and dependent.

### Numerical check

Across selected fits, the largest logit discrepancy for Angle is below $5\times10^{-13}$. For XGBoost it is below $4\times10^{-5}$. These checks support exact coalition accounting for the represented trees within numerical precision. They do not measure ease of use or comprehension.

## Position relative to earlier methods

The split shapes appear in Interaction Forests [1]. The local anchor search, reusable histograms and exact paired explanations build on the BoostPaths implementation [2]. The scope of the present comparison is the cost of replacing that axis.

Orthogonal stumps decompose tree scores [3]. Hierarchical shrinkage connects tree features with ridge regression [4]. Newton boosting supplies the working weighted least-squares problem [5]. Penalizing the jump during stump selection has precedents in additive forests [6]. Our contrast objective differs from the independent terminal penalties used in XGBoost [7]. The equal-weight projector norm is classical [8]. Work on optimism in boosted trees explicitly accounts for searching over split points [9].

### Conditioning and maximization

The CART literature has expressed split selection by quadratic inequalities [10]. Conditional inference trees [11] and maximally selected statistics [12] address search over predictors and threshold locations. Nakamura [13] conditions on selection by binary Gini CART and studies a conditional distribution of labels with a prespecified total, including Monte Carlo inference.

Exact calculations for splitting predate most of this literature. Martin [15] used hypergeometric probabilities to address attribute selection. Work on umbrella orderings [16] counts the distribution of a maximized association over two cuts on one ordered predictor, including ties. Thus neither counting paths nor adjusting for an optimal cutpoint alone establishes novelty.

Our target is an additional two-field improvement when a selected root axis already permits two distinct success probabilities. The calculation conditions on both group totals. Two path counters keep track of the anchor-selection constraints and the maximum over correlated gate shapes. The marginal interval treats unknown dependence between field scans. These contributions require a direct comparison with earlier exact scan procedures before any claim of priority.

### Limits

Two new binary tasks give little information about performance across domains. The experiments use numerical fields, restricted depths and fixed searches. They leave multiclass learning, regression, native categoricals and equal-time evaluation open. The conditional calculation is exact in its stated model only. Calibrating later boosting steps would require additional control over fitted probabilities, reused labels and selection of the current node.

## Literature and reproducibility

[1. Hornung and Boulesteix. Interaction Forests. Technical report 237, Section 3.2.4.](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=10)

[2. BoostPaths 243. CanopyBoost, code and study materials.](https://github.com/AdamCage/BoostPaths/tree/v0.74.0/research/canopy243)

[3. Cattaneo, Chandak and Klusowski. Convergence Rates of Oblique Regression Trees. Lemma 2.1.](https://mdcattaneo.github.io/papers/Cattaneo-Chandak-Klusowski_2024_AOS.pdf)

[4. Agarwal et al. Hierarchical Shrinkage. Section 3. ICML, 2022.](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=4)

[5. Sigrist. Gradient and Newton Boosting for Classification and Regression. Equation 9.](https://arxiv.org/abs/1808.03064)

[6. Gabidolla and Carreira-Perpinan. Direct Optimization of Regularized Decision Stump Forests. ICML, 2025.](https://faculty.ucmerced.edu/mcarreira-perpinan/papers/icml25.pdf#page=5)

[7. Chen and Guestrin. XGBoost. Equations 6 and 7. KDD, 2016.](https://arxiv.org/abs/1603.02754)

[8. Knyazev and Argentati. Majorization for Changes in Angles Between Subspaces. Theorem 2.9.](https://arxiv.org/abs/math/0508591)

[9. Lunde, Kleppe and Skaug. An Information Criterion for Automatic Gradient Tree Boosting.](https://arxiv.org/abs/2008.05926)

[10. Neufeld et al. Tree-Values. Selective Inference for Regression Trees. JMLR, 2022.](https://www.jmlr.org/papers/volume23/21-0722/21-0722.pdf)

[11. Hothorn, Hornik and Zeileis. Unbiased Recursive Partitioning. JCGS, 2006.](https://www.zeileis.org/papers/Hothorn%2BHornik%2BZeileis-2006.pdf)

[12. Hothorn and Zeileis. Generalized Maximally Selected Statistics. Biometrics, 2008.](https://www.zeileis.org/papers/Hothorn%2BZeileis-2008.pdf)

[13. Nakamura. Selective Inference for CART with Binary Outcomes. Preprint, 2026.](https://arxiv.org/abs/2609.24949)

[14. Tropp. Probability in High Dimensions. Bernstein inequality, Caltech ACM 217.](https://tropp.caltech.edu/notes/Tro21-Probability-High-LN-corr.pdf#page=46)

[15. Martin. An Exact Probability Metric for Decision Tree Splitting and Stopping. AISTATS, 1995.](https://proceedings.mlr.press/r0/martin95b.html)

[16. Maximally Selected Chi-Square Statistics and Umbrella Orderings. LMU report 476, Section 2.](https://epub.ub.uni-muenchen.de/1844/1/paper_476.pdf#page=6)

### Data and artifacts

[UCI El Nino. Buoy observations and data description.](https://archive.ics.uci.edu/dataset/122/el+nino)

[UCI Online Video Characteristics. Metadata and archive.](https://archive.ics.uci.edu/dataset/335/online+video+characteristics+and+transcoding+time+dataset)

[BoostPaths 244. Reference stability, extraction and validation budgets.](https://github.com/AdamCage/BoostPaths/tree/v0.75.0/research/horizon244)

[BoostPaths 245. Fixed protocols, examples, compressed evidence and executable checks.](https://github.com/AdamCage/BoostPaths/releases/tag/v0.76.0)
