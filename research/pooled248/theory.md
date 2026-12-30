# PooledBoost. Selecting who shares a split in Newton tree boosting

## Selecting who shares a split

At a given depth a common threshold can pool information across small parent nodes. Should every node accept it? We let each parent stop, share the cut or pay for a local threshold or Boolean interaction. We fit the participants and their signed Newton jumps together.

### A tree-specific reduction

A local rule gives each parent a score it can secure on its own. Subtracting these scores turns the shared decision into a scalar truncated least-squares problem for each candidate cut. The exception price also bounds the influence of a parent on the competition between cuts. We derive a deletion bound and recover the optimal score across prices for fixed parents.

### What transferred

We developed the model on 24 previously inspected sources and froze it for 18 additional binary tasks. Mean log loss was 0.396739 versus 0.406399 for CatBoost, 0.406131 for LightGBM and 0.408315 for XGBoost under fixed settings. The corresponding records were 9, 15 and 16 wins in 18 comparisons. Omitting two sources together reverses the mean advantage over CatBoost.

### What remains unresolved

The primary success criterion failed. Removing interactions improved mean loss. The signed top three attribution sets were more stable on average, while explaining 90% of attribution mass required a larger fraction of fields than for LightGBM and XGBoost. This study supports a conditional optimization result and a narrower empirical lead on this panel.

## Orthogonal jumps within a tree

For binary labels let $f$ be the current logit and $f_0$ the empirical training log odds. Add a quadratic tether to each row of logistic loss. During one tree freeze the negative derivative and curvature, with $p_i=\sigma(f_i)$ and $\gamma=0.05/\sqrt{n}$ on $n$ training rows.

$$
g_i=y_i-p_i-\gamma(f_i-f_0),\qquad h_i=p_i(1-p_i)+\gamma .
$$

Write $G,H$ for sums of these quantities in a parent and use subscript $R$ for the right child. With indicator $R_i$ and $s=H_R/H$, a jump $\delta$ contributes $(R_i-s)\delta$ inside the parent and zero elsewhere. Its right and left changes differ by exactly $\delta$ before shrinkage by the learning rate.

### Proposition 1. Conditional decomposition

The constant at the root and all such columns of a fixed tree are orthogonal under the curvature weights. The doubled quadratic improvement of a column, with ridge $\lambda>0$, is

$$
2z\delta-D\delta^2,\quad z=G_R-sG,\quad D=\lambda+H_R(1-s).
$$

Proof. Each column has zero weighted sum on its parent. Disjoint supports have zero inner product. On a descendant's support the ancestor is constant, so their inner product vanishes as well. The weighted squared norm is $H_R(1-s)$ and the linear coefficient follows by summation. The optimal root offset is $G/(H+\lambda)$ using root totals. This proves the claim.

The construction permits non-axis rules and repeated fields. We choose a single level at a time. Future descendants can change which earlier choice would have been best. The score is a training surrogate before the learning rate, with no bound on new-data loss.

## Three choices for each parent

Use at most 128 bins fitted on training inputs. Every child needs eight observations and positive numerical curvature. For a common candidate $c$, the test is a single binned column above a threshold. A cut that lies on an empty stretch for one parent may matter elsewhere. We retain all equivalent positions when scoring common cuts.

### Outside options

Find the best local axis test by $Q=z^2/D$. Condition on this first bit and scan thresholds on every other column. For each second bit, try isolating each of four corners or taking the exclusive-or. A pair that wins is a branching rule. Both children may in turn split at the next level. If no first test is feasible, this search supplies no pair.

Let $d$ denote the number of columns. Define $L_i$ as the greatest available local score in parent $i$, net of the pair fee $2\log(5\max(1,d-1))$ when applicable. Include zero. With $m$ active parents the outside score is

$$
B_i=(L_i-P)_+,\qquad P=12\log(\max(2,d))\ \mathrm{if}\ m>1,\quad P=0\ \mathrm{otherwise}.
$$

Paying this price buys a separate rule and an unrestricted jump. A zero outside score permits a stop. A parent can use a common threshold locally to avoid sharing its coefficient. The fees are design choices. No error rate for false interactions follows from them.

### Limits of the dictionary

The first bit is chosen without examining its eventual partner. An XOR with no marginal signal can be missed if another field wins the first search. In particular, adding nuisance columns can break a favorable tie. Two encoded columns can also represent the same original field. There is no exhaustive search over pairs, projections or higher-order gates in this experiment.

## Fitting participants and coefficients together

For a fixed cut suppress its index. Write $u_i=z_i/D_i$, $Q_i=z_i^2/D_i$. A participating parent accepts an additional cost $\rho(\delta_i-\beta)^2$ for deviating from a fitted common jump. The agreement is directional. Every common test sends larger values to the right.

### Proposition 2. A scalar profile

Maximizing a participant's penalized score over its individual jump gives

$$
\delta_i^*=\frac{z_i+\rho\beta}{D_i+\rho},\qquad Q_i-w_i(\beta-u_i)^2,\quad w_i=\frac{\rho D_i}{D_i+\rho}.
$$

Completing the square proves both formulas. In each eligible parent take $q_i=(Q_i-B_i)_+$ and otherwise set $q_i=0$. Each parent independently takes the better of the shared score and its outside option, conditional on the center. Maximization over the center therefore gives this level value for cut $c$.

$$
V_c=\sum_i B_i+\max_\beta\sum_{i:q_i>0}[q_i-w_i(\beta-u_i)^2]_+ .
$$

We take the best $V_c$ or the outside scores alone. A strict improvement at the selected center identifies participation. Zero coupling yields a sum of the heights. In the infinite coupling limit each member uses $\beta$ itself and $w_i=D_i$. A stop or a local rule in one branch imposes no permanent restriction on other branches at lower levels.

### Connection to truncated least squares

The excess equals the sum of heights minus the minimum sum of $\min(q_i,w_i(\beta-u_i)^2)$. This is a known scalar optimization problem. Here both the caps and the preferred jumps depend on the proposed cut and the competing rules available within the same tree.

### Calculating the opening example

Let every weight equal three. One isolated preferred jump at -1 has height two. The other preferences at 0.55 and 0.95 have height 1.5 each. At their midpoint the pooled excess is twice $1.5-3(0.20)^2$, or 2.76. The isolated term there is zero.

## A bound on one parent's influence

A large local score can dominate a sum of unrestricted gains. A priced alternative changes which part of the score can affect the ranking of common cuts.

### Proposition 3. Capped excess

Suppose local options include every admissible axis partition and the price is fixed. For any cut and any parent,

$$
0\leq q_i\leq\min(Q_i,P).
$$

Proof. A local rule can copy the common cut without the pair fee. Thus $L_i\geq Q_i$. If $L_i\leq P$, then $q_i=Q_i\leq P$. Otherwise $q_i=(Q_i-L_i+P)_+\leq P$. In particular, if a local interaction beats this cut by at least the price after paying its own fee, this parent contributes no excess. At zero price there is no strict gain from sharing. These statements are for exact arithmetic.

### Corollary. A deletion certificate

Drop the common baseline and denote the optimized excess by $E_c$. Delete any $r$ parents, keeping the other statistics, candidate set, fees and price unchanged. For each cut the deleted terms were nonnegative and at most $rP$ in total, uniformly in the center. Taking maxima preserves these bounds.

$$
0\leq E_c-E_c^{\mathrm{remaining}}\leq rP .
$$

A lead strictly above $rP$ over every competitor preserves the winning cut under these deletions. Under replacement of $r$ parents a lead above $2rP$ suffices by comparison through the common remainder. The optimal center and membership can still change.

This is conditional on a frozen level. Deleting training rows, recomputing earlier trees or waiving the price after deletion can all invalidate it. If local cuts are disabled, the proof no longer applies.

## Solving the finite search

For each positive height and weight sort the entry and exit events of the open interval $u_i\pm\sqrt{q_i/w_i}$. Keep the sum of the active, unclipped parabolas in vertex form. When two groups have weights $a,b$, locations $x,y$ and heights $A,B$, their sum has weight $a+b$ and

$$
\mathrm{location}=x+\frac{b}{a+b}(y-x),\qquad \mathrm{height}=A+B-\frac{ab}{a+b}(x-y)^2 .
$$

We use a binary reduction tree and replace a leaf with zero on exit. Rebuilding the path to the root avoids subtracting a nearly equal quadratic from an aggregate on every exit.

### Why checking the vertex works

The maximum of any subset's unclipped sum is a lower bound on the clipped optimum. Evaluate the latter at that vertex. Negative terms disappear and omitted terms can only add value. Conversely the maximizing positive set is encountered on an interval. At an endpoint the derivative jumps upwards, even for coincident events, so no positive maximum requires an isolated kink. On the optimal interval the vertex attains the true score. These arguments justify testing unrestricted vertices, including those outside the current interval.

The sum of heights bounds each cut. We visit the highest bound first and skip losing cuts. During the sweep the sum of heights still open or yet to enter bounds the remaining search. Histogram scans and the restricted partner search give a worst-case level cost of

$$
O(nd+dBm\log(1+m))
$$

for $B$ bins. Beyond encoded data and model storage, the current implementation preallocates $O(n+dBM)$ workspace for a maximum of $M$ active parents. The search uses floating-point comparisons. The deployed partition must reproduce its gain within $10^{-7}(1+|\mathrm{gain}|)$.

## The path as exceptions become expensive

Hold the active nodes, all cuts and their statistics fixed. Vary only the nonnegative price of acting locally. A complete assignment specifies the common cut if any, its participants, and the parents using local rules or stopping. The coefficient optimum for this assignment does not depend on price.

### Proposition 4. A finite path

With $k$ local rules, a fixed assignment has score $a-kP$. For every count only the greatest intercept matters. Hence the optimal level score is convex, nonincreasing and piecewise linear, with at most $m+1$ nondegenerate pieces.

$$
V(P)=\max_{0\leq k\leq m}\{A_k-kP\}.
$$

Omit infeasible counts. If $P_1<P_2$, adding the two optimality inequalities gives $(k_1-k_2)(P_2-P_1)\geq0$. The count cannot increase. There is no corresponding inclusion constraint on the sets of exceptions.

### Recovering the exposed lines

Solve at zero and above the largest local score. The latter solution needs no exception. For two distinct endpoint slopes, query the intersection of their lines. Equality with the oracle there certifies the whole bracket. On each side any rival line lies below the corresponding endpoint line at both ends, hence throughout. Strict improvement reveals an intermediate slope. Recurse on both sides, skipping adjacent counts.

With at most $m-1$ internal discoveries and at most $m$ terminal checks, two initial calls give at most $2m+1$ calls for $m\geq1$. This recovers the optimal value, possibly omitting tied assignments. The intersection test uses $10^{-9}(1+|V|)$ tolerance. There is no outward rounding guarantee and no assertion about retraining the whole ensemble.

## Development on 24 exposed sources

The first grid of 16 configurations reused the test partitions of study 247 for development. It revealed a failure on nearly separable data. In roomcount, validation loss allowed large logits while generalization to a new episode was poor. This motivated the logit penalty and a second grid of 16. Each variant used three training and validation splits per source. Both grids are archived, including 2,304 fits in total.

| Variant | Grid | Loss | v Cat | v Light | v XGB | Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pooled | 1 | 0.464475 | 17 | 20 | 20 | 57 |
| joint | 1 | 0.468875 | 11 | 21 | 21 | 53 |
| slow | 1 | 0.460108 | 16 | 21 | 21 | 58 |
| joint_l2 | 2 | 0.449366 | 13 | 21 | 23 | 57 |
| slow_l2 | 2 | 0.446826 | 16 | 21 | 22 | 59 |
| slow_strict | 2 | 0.445188 | 20 | 21 | 22 | 63 |
| slow_common | 2 | 0.440034 | 19 | 21 | 21 | 61 |
| sparse_slow | 2 | 0.444195 | 20 | 21 | 23 | 64 |

The table shows eight development configurations. Wins refer to the first configurations of the three libraries in study 247, each with a 0.09 rate. Each column has 24 possible wins. The two grids and the preference for win counts were exploratory. The smaller mean loss of slow_common was visible when we chose sparse_slow, which led on total wins and preserved local interactions.

### External configuration

We fixed that choice as joint, the PooledBoost primary model. It uses depth eight, rate 0.05, $\lambda=6$, $\rho=4\lambda$ and the fees on page 3. The controls include the slow_common configuration under the name pooled. Source names and labels were visible when constructing the next panel. We did not fit this family on those sources before locking the design.

The method has had extensive development across earlier studies. Matching the number of fits on the next panel cannot equalize the historical effort spent on each library.

## A panel of 18 additional sources

Nine collections come from UCI. They include transfer across sensor sessions, power generation, occupancy or usage patterns, indoor localization and user activity. Nine more come from R collections and TidyTuesday, including purchase choice, entertainment, travel and economic series. The source cards document task-specific targets, date cutoffs, group exclusions and input hashes. Several targets are research constructions.

### Unit of evidence

Each source has one external test and three different internal partitions. The total row counts by partition are 476,323, 477,122 and 477,056. All include the same 89,921 external observations. The smallest test contains 155 purchases. It receives the same weight as the largest, with 17,778 observations. Exact input profiles are disjoint between roles within each split, also after conversion to binary32.

Average ordinary log loss over rows in each test, then over internal splits, then equally over sources. Count strict wins by source with tie tolerance $10^{-12}$. The primary descriptive criterion requires a negative mean difference and a strict majority against each library. Statistical confirmation additionally requires all three two-sided exact sign tests to pass Holm correction at 0.05 after excluding ties.

We assume independent fair signs under the null. The design cannot ensure this. Some sources share calendar periods, observations can be serially dependent, and the selection is purposive. Repeated splits do not triple the number of independent votes.

### Decision history

A first local record fixes inputs, candidate grids and selection code. A second fixes the validation curves, decisions and evaluation code before external scoring. Both are hash-checked. Neither has an independent timestamp. The public release contains no original samples.

## Primary comparison on the locked panel

We compare a single training trajectory per method with rate 0.05, depth eight or 63 leaves for LightGBM, and a penalty parameter of six in each library's own units. CatBoost 1.2.10, LightGBM 4.7.0 and XGBoost 3.4.1 use the same finite numeric inputs. Each run stops after 50 rounds without strict validation improvement or 1,536 rounds. We retain the first validation minimum and leave validation rows out of training.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.009660 | +0.000526 | 9 | 0 | 9 | 1.00000 |
| LightGBM | first | -0.009392 | -0.002651 | 15 | 0 | 3 | 0.01508 |
| XGBoost | first | -0.011576 | -0.005930 | 16 | 0 | 2 | 0.00394 |

Differences are PooledBoost minus the rival on untrimmed log loss. W, T and L count wins, ties and losses. Holm reports adjusted probabilities in the three-test family. Negative averages favor PooledBoost in all cases. The median contrast with CatBoost is positive and the vote is evenly split. Against LightGBM and XGBoost both primary comparisons pass at the stated level under the sign assumptions.

### Sensitivity to source deletion

| Rival | Low 1 | High 1 | Low 2 | High 2 |
| --- | ---: | ---: | ---: | ---: |
| CatBoost | -0.011697 | -0.001972 | -0.013779 | +0.002579 |
| LightGBM | -0.010448 | -0.007166 | -0.011222 | -0.005548 |
| XGBoost | -0.012668 | -0.009289 | -0.013470 | -0.006718 |

The bounds range over all 18 single deletions and, as an additional post hoc check, all 153 double deletions. The first interval has a negative upper end throughout. Removing brandpick and thaivideo together reverses the mean against CatBoost. No two deletions reverse it against either of the other libraries. These are sensitivity ranges, without a sampling interpretation.

## How much each source moves the result

The first column of numbers is the mean log loss of the joint model. The next four subtract the other method from that value, using the same splits. The last column isolates disabling local pairs throughout training.

| Source | Joint | v Cat | v Light | v XGB | v axis |
| --- | ---: | ---: | ---: | ---: | ---: |
| aremmove | 0.17916 | +0.00211 | +0.00041 | +0.00016 | -0.00059 |
| ausales | 0.64139 | -0.02368 | -0.03304 | -0.05045 | +0.00145 |
| autrips | 0.10571 | -0.00202 | -0.00216 | -0.00128 | +0.00016 |
| blogreply | 0.35828 | -0.00379 | -0.00157 | -0.00161 | -0.00095 |
| brandpick | 0.43668 | -0.14036 | -0.03294 | -0.01995 | +0.00375 |
| bwaysell | 0.16250 | +0.00292 | -0.00036 | -0.01479 | +0.00019 |
| deair | 0.64470 | -0.00080 | -0.00314 | -0.00746 | -0.00019 |
| gasstep | 0.68515 | +0.00604 | -0.00672 | -0.00440 | +0.00375 |
| lamp | 0.34212 | +0.02161 | -0.00058 | -0.02438 | +0.01240 |
| microgen | 0.09283 | +0.02498 | +0.00856 | +0.00700 | +0.00248 |
| newslink | 0.63567 | -0.00016 | -0.00139 | -0.00242 | -0.00028 |
| parkfall | 0.68249 | -0.00022 | -0.00875 | -0.00791 | +0.00100 |
| roadslow | 0.12778 | -0.01063 | -0.00960 | -0.01319 | +0.00072 |
| sandduo | 0.62595 | +0.00121 | -0.00039 | -0.00147 | +0.00011 |
| smlhouse | 0.11295 | +0.01119 | -0.01734 | -0.01186 | +0.00516 |
| steeluse | 0.54549 | +0.00422 | +0.00194 | -0.00036 | +0.00159 |
| thaivideo | 0.64011 | -0.07478 | -0.04723 | -0.05042 | -0.00503 |
| ujifloor | 0.12234 | +0.00828 | -0.01474 | -0.00358 | -0.00479 |

On brandpick, a transfer test with previously unseen offers and separate customers, the gain over CatBoost is about 0.140 on only 155 held-out purchases. On microgen the order reverses on a test of two turbine runs. The largest loss associated with enabling pairs is on lamp, a forecast of residential lighting usage. Each contrast concerns a complete sequence of trees.

## Discrimination, calibration and cost

| Method | Log loss | AUC | Brier | Trees | CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| PooledBoost | 0.396739 | 0.824118 | 0.131929 | 313.7 | 1.121 |
| CatBoost | 0.406399 | 0.820378 | 0.137063 | 158.6 | 3.366 |
| LightGBM | 0.406131 | 0.815820 | 0.135486 | 110.2 | 0.431 |
| XGBoost | 0.408315 | 0.812866 | 0.136494 | 124.0 | 0.580 |
| pooled | 0.396914 | 0.825114 | 0.132245 | 352.8 | 1.017 |
| axis | 0.395577 | 0.825003 | 0.131495 | 348.2 | 1.027 |
| shared | 0.397060 | 0.821695 | 0.131953 | 265.4 | 1.384 |
| uncoupled | 0.398247 | 0.823586 | 0.132548 | 273.1 | 1.877 |
| unbounded | 0.398047 | 0.822935 | 0.132324 | 276.4 | 0.982 |
| cheap | 0.398123 | 0.822426 | 0.132402 | 261.6 | 1.056 |
| local | 0.400431 | 0.820194 | 0.132930 | 174.8 | 1.680 |
| rigid | 0.396895 | 0.823672 | 0.132097 | 294.5 | 1.047 |
| delayed | 0.397094 | 0.823789 | 0.132078 | 318.6 | 1.206 |
| flat | 0.403037 | 0.820089 | 0.133706 | 143.1 | 0.683 |
| jump | 0.403785 | 0.819950 | 0.133880 | 154.2 | 0.510 |

These are first-trajectory means. Brier is the mean squared error of the probability and includes both calibration and resolution. AUC uses raw scores. PooledBoost improves both means over each library. The best mean loss among the controls belongs to axis. The best AUC belongs to pooled.

### What the clocks include

CPU is process time in seconds per fit, including validation, retaining the chosen prefix and scoring validation. For each job we take the higher of two measurements before averaging. A single thread runs each fit, with concurrent jobs on the machine. Compilation warm-up and shared input preparation are excluded. The Trees column counts retained trees, allowing for LightGBM steps that add no tree.

The primary model used about 2.6 times the training CPU of LightGBM and 1.9 times that of XGBoost. It used about a third of CatBoost's time under these settings. Equal trial counts leave compute budgets unequal. The timings do not establish deployment speed or scaling to a million rows.

## Changing the selection policy

| Method | First | Best | Mean | Standard | CPU 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PooledBoost | 0.396739 | 0.395630 | 0.396257 | 0.396696 | 2.336 |
| CatBoost | 0.406399 | 0.398872 | 0.400093 | 0.406599 | 6.445 |
| LightGBM | 0.406131 | 0.403011 | 0.403928 | 0.407831 | 0.959 |
| XGBoost | 0.408315 | 0.404430 | 0.405986 | 0.410365 | 1.165 |

The last column reports the three-trajectory CPU cost. The two additional rates are 0.09 and 0.12. Standard uses the second trajectory alone. Best chooses the lowest validation loss of the three. Mean averages all three logits. All four policies use the same recorded paths per method.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | best | -0.003242 | +0.000529 | 7 | 0 | 11 | 0.96136 |
| LightGBM | best | -0.007381 | -0.001472 | 14 | 0 | 4 | 0.12354 |
| XGBoost | best | -0.008800 | -0.005162 | 17 | 0 | 1 | 0.00130 |
| CatBoost | mean | -0.003836 | +0.001205 | 6 | 0 | 12 | 0.71365 |
| LightGBM | mean | -0.007671 | -0.002956 | 15 | 0 | 3 | 0.03769 |
| XGBoost | mean | -0.009729 | -0.005687 | 17 | 0 | 1 | 0.00130 |
| CatBoost | standard | -0.009902 | -0.000600 | 10 | 0 | 8 | 0.96136 |
| LightGBM | standard | -0.011135 | -0.005345 | 16 | 0 | 2 | 0.00787 |
| XGBoost | standard | -0.013669 | -0.008086 | 17 | 0 | 1 | 0.00130 |

The nine matched comparisons form a separate Holm family. At rate 0.09 the proposed model has a majority against each library, including 10 wins against CatBoost. Under validation selection that count falls to seven. CatBoost gains more from this search in mean loss than PooledBoost does.

In an additional comparison the first PooledBoost trajectory faces each library's validation choice among three. It wins 8, 14 and 17 times with mean differences of -0.002133, -0.006272 and -0.007691. These comparisons leave the primary result unchanged.

## Which design choices mattered

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pooled | first | -0.000175 | +0.000195 | 8 | 0 | 10 | 1.00000 |
| axis | first | +0.001163 | +0.000454 | 6 | 0 | 12 | 1.00000 |
| shared | first | -0.000321 | +0.000836 | 8 | 0 | 10 | 1.00000 |
| uncoupled | first | -0.001508 | -0.000144 | 12 | 0 | 6 | 1.00000 |
| unbounded | first | -0.001308 | -0.000114 | 11 | 0 | 7 | 1.00000 |
| cheap | first | -0.001383 | -0.000544 | 12 | 0 | 6 | 1.00000 |
| local | first | -0.003692 | -0.004056 | 14 | 0 | 4 | 0.27795 |
| rigid | first | -0.000156 | -0.000375 | 12 | 0 | 6 | 1.00000 |
| delayed | first | -0.000354 | -0.000057 | 9 | 0 | 9 | 1.00000 |
| flat | first | -0.006298 | -0.003187 | 15 | 0 | 3 | 0.08292 |
| jump | first | -0.007046 | -0.002449 | 15 | 0 | 3 | 0.08292 |

The sign and win convention is joint minus the listed control. In the first three rows pooled removes local exceptions, axis removes pairs only, and shared keeps a common threshold with independent jumps and optional stopping. The uncoupled variant allows exceptions while dropping jump pooling. Unbounded removes the quadratic tether on logits.

Cheap divides the local price by six. Local sets it to zero. Rigid imposes equality of participating jumps. Delayed chooses the cut by the uncoupled score, then fits membership and jump sizes for that cut. Flat and jump are the slower-rate local controls from study 247 with minimum leaf size 16. These last comparisons change several choices together.

### What the ablations identify

Against either earlier local control the model wins 15 times. No contrast passes the eleven-test correction. In particular, joint loses 12 times to axis and splits the vote with delayed. The results are compatible with gains from restricting local freedom. A gain specifically due to the interval optimization or the larger interaction dictionary has yet to be demonstrated.

## Rules in the fitted trees

| Variant | Nodes | Shared | Pairs | XOR | Below |
| --- | ---: | ---: | ---: | ---: | ---: |
| joint | 187343 | 156312 | 11284 | 1159 | 10124 |
| pooled | 198359 | 198359 | 0 | 0 | 0 |
| axis | 207719 | 177052 | 0 | 0 | 0 |
| shared | 487938 | 487938 | 0 | 0 | 0 |
| uncoupled | 542884 | 519895 | 10231 | 925 | 9592 |
| unbounded | 172084 | 144036 | 11380 | 1146 | 10211 |
| cheap | 213891 | 139072 | 26051 | 4364 | 22558 |
| local | 1186217 | 146 | 25212 | 4302 | 22829 |
| rigid | 157560 | 128604 | 11971 | 1318 | 10633 |
| delayed | 199548 | 168306 | 11272 | 1135 | 10140 |
| flat | 722357 | - | 25751 | 4435 | 23266 |
| jump | 773169 | - | 0 | 0 | 0 |

Counts sum over the 54 retained first-trajectory ensembles per variant. Nodes gives the number of internal nodes. Shared indicates acceptance of the common proposal, even when only one parent takes it. Pairs counts two-column truth tables. XOR is a subset. Below counts pair nodes with at least one further internal child. The older controls store no sharing mask.

For joint, 83.44% of internal nodes take the common proposal. A total of 11,284 nodes use a pair, and 10,124 of those continue branching. Of 130,575 visited levels, 24,584 contain multiple accepting parents. Across 334,891 queued parents, 147,548 stop. Local choices include lone parents with a waived fee.

At zero exception price full participation offers no strict advantage in real arithmetic. The 146 shared flags in local illustrate the finite precision of tie handling. The implementation uses small search tolerances and recomputes the chosen partition. The counts should not be read as proof of strict, practically important differences at every node.

## When an exception disappears and returns

For the primary model we reconstruct the first tree in each split. We use the last eligible depth from one through four, counting the root as zero and requiring at least two active parents. The procedure yields 54 fixed levels with 408 parents and 432 recorded lines, including potential ties at zero.

### Example from aremmove

In split zero at depth four, enumerate the 12 active parents from zero in queue order. At a price of 7, the common cut has encoded index 201 and exceptions are 2, 4, 6, 8, 9 and 10. At a price of 8 the cut index becomes 68 and exceptions are 2, 5, 6, 8 and 10. Parent 5 returns as the total drops from six to five. A procedure that can only remove exceptions from its current list cannot follow these assignments.

Across adjacent recorded lines we observe 37 changes that violate set inclusion in 22 profiles. The identity of the common cut changes 188 times, counting transitions from no shared cut. The path value agrees with direct optimization at knots, midpoints and four probes to within $1.2\cdot10^{-13}$. At nominal price the largest difference from the deployed training score is below $9\cdot10^{-10}$. These diagnostics use the same scalar solver. Separate small-instance tests compare with exhaustive search.

### Interpreting the price probes

The curve holds earlier decisions fixed. The zero-price case still charges the interaction fee. At the nominal price, 74 parents take a local choice. Doubling the price leaves 35. A parent leaving this set may stop instead of adopting the common test. The cut index combines the column number and threshold position on the common bin grid.

## Explaining a two-column rule

For an object $x$, a training reference $b$ and set $S$ of original fields, define $v_b(S)$ as the model logit after replacing fields in $S$ of $b$ with those of $x$. Encodings of one original field move together. A paired rule reads both columns from this hybrid input. The contribution for field $j$ averages its incremental effect over predecessor sets under a uniform random ordering of fields.

$$
\phi_j(b)=\int_0^1\sum_{S\subseteq F\setminus\{j\}} t^{|S|}(1-t)^{|F|-1-|S|}[v_b(S\cup\{j\})-v_b(S)]\,dt .
$$

The beta integral gives the permutation weights. The same field retains its coalition state on every branch along a path. Thus grouping and repeated tests are resolved in the game itself. There is no need to divide an interaction score arbitrarily between its columns. Linearity allows the tree-wise contributions and then the reference games to be combined exactly in real arithmetic.

For example, consider a unit XOR stump with reference $(0,0)$ and object $(1,1)$. Neither the baseline nor the final value is positive, while replacing either field alone produces one. Each field contributes zero after averaging its positive and negative increments. Perfect reconstruction can therefore coexist with an explanation that hides a real interaction.

### Reliability under reference changes

We use 32 common test objects per split and eight training references. The initial weights put one quarter on each of four references. Transfer at most 5% or 10% of the mass to the reserve four with each final weight between zero and one quarter. In the fixed regime preserve the initial weighted reference logit. The free regime drops this equality.

Freeze the signs and membership of the original top three by absolute attribution. For every member and outsider require the signed member to beat both signs of the outsider by more than $10^{-10}$. Each difference is linear in the reference weights, so it suffices to check the vertices of the allowed polytope. The order within the three can change. In the fixed regime different models can induce different feasible sets.

## Concentration and stability of attributions

| Method | Size | Signed | Fixed 5 | Fixed 10 | Free 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PooledBoost | 47.19 | 67.25 | 77.14 | 60.01 | 40.86 |
| CatBoost | 52.72 | 64.64 | 76.10 | 59.20 | 36.57 |
| LightGBM | 45.71 | 64.33 | 73.26 | 55.90 | 36.75 |
| XGBoost | 46.96 | 61.01 | 75.41 | 57.70 | 38.31 |
| pooled | 46.29 | 67.36 | 75.12 | 60.82 | 41.55 |
| axis | 45.87 | 68.09 | 75.35 | 60.76 | 42.59 |
| shared | 45.40 | 67.19 | 74.19 | 60.30 | 41.96 |
| uncoupled | 46.08 | 66.32 | 75.81 | 60.07 | 39.53 |
| unbounded | 45.88 | 68.00 | 76.27 | 60.01 | 43.63 |
| cheap | 49.18 | 66.76 | 77.66 | 60.82 | 40.22 |
| local | 49.41 | 64.68 | 75.46 | 57.35 | 38.31 |
| rigid | 47.25 | 67.03 | 77.72 | 63.31 | 41.96 |
| delayed | 47.41 | 66.88 | 74.42 | 60.01 | 40.51 |
| flat | 49.19 | 66.34 | 73.32 | 57.12 | 38.72 |
| jump | 47.09 | 65.82 | 74.94 | 56.66 | 39.29 |

All entries are percentages. Size is the minimum fraction of fields accounting for at least 90% of absolute attribution mass, counting all fields if it vanishes. Signed is the fraction of top-three slots retained with matching signs upon full replacement by the reserve. The final three columns count objects whose entire signed set survives every allowed transfer of the stated size.

### Two distinct criteria

The primary model has a higher mean fixed-10 survival rate than each library. The same direction holds under free transfer. Its explanations use more fields than LightGBM and XGBoost on average. The prespecified conjunction fails. The maximum absolute reconstruction discrepancy was below $3.5\cdot10^{-14}$ for the primary model and $1.4\cdot10^{-5}$ overall.

A substitution can create a physically implausible observation. This game identifies effects under specified references. Neither stability nor concentration measures understanding by a human.

## A candidate found after inspection

The registered comparison fixes the joint model. As a check on the direction for future development we also compared every control with each library. This table highlights three variants from 36 exploratory contrasts. Size and fixed-10 differences are in percentage points. A negative size difference means fewer fields, a positive fixed difference means more stable objects.

| Variant | Rival | Mean | Wins | Size gap | Fixed gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| axis | CatBoost | -0.010822 | 8 | -6.856 | +1.562 |
| axis | LightGBM | -0.010554 | 15 | +0.161 | +4.861 |
| axis | XGBoost | -0.012738 | 15 | -1.089 | +3.067 |
| shared | CatBoost | -0.009339 | 10 | -7.322 | +1.100 |
| shared | LightGBM | -0.009071 | 16 | -0.306 | +4.398 |
| shared | XGBoost | -0.011255 | 16 | -1.556 | +2.604 |
| uncoupled | CatBoost | -0.008152 | 11 | -6.646 | +0.868 |
| uncoupled | LightGBM | -0.007884 | 16 | +0.371 | +4.167 |
| uncoupled | XGBoost | -0.010068 | 15 | -0.879 | +2.373 |

### A simpler hypothesis

The shared model has no paid exceptions and no coupling of jumps. It uses centered contrasts, a common cut with optional early termination and the penalty on logits. Its mean loss is lower than every library mean. It wins 10, 16 and 16 times. Both explanation measures move in the required direction in all three comparisons. This observation was selected after seeing the results.

Ten wins in 18 are weak evidence against fair signs. Even here, deleting brandpick and thaivideo together reverses the mean advantage over CatBoost. This variant also has 487,938 internal nodes compared with 187,343 for joint. Contribution concentration and total model complexity answer different questions.

## Interpretation and boundaries

JointBoost chooses subsets of classes that share a stump. CatBoost uses common tests across a depth. Regularized multi-task learning already couples group coefficients. Orthogonal stump representations, interaction forests and capped quadratic estimation likewise precede this work. The endpoint sweep follows a known solution to scalar truncated loss, and the price recursion follows the intersection principle used in CROPS.

### Scope of the contribution

The technical question here is how the option to select a competing split inside each current parent shapes the objective for a common threshold. It induces cut-specific caps on signed coefficient agreement and limits a parent's effect on the chosen common cut. The guarantees apply to fixed gradients, earlier partitions and restricted rules. The value path concerns a single frozen level. The numerical solver omits improvements below its comparison tolerances.

### What the data suggest

Cheap exceptions and fully local growth do poorly on average relative to the joint configuration. Yet neither a positive fee nor the specific within-level optimization earns a corrected ablation win. The axis variant has the lowest mean loss. There is no basis to claim that adding more complex gates would improve this panel.

A decisive follow-up would freeze the shared-only variant, compare against resource-matched library searches including native categories, and use new source families and larger individual datasets. The two influential sources here involve different designs. One transfers purchase choice across customers. The other reconstructs a past media format using subsequent reactions, a task unsuitable for forecasting at posting time.

The recorded outcomes concern binary classification with finite numeric encodings. They cannot establish superiority for general tabular prediction, comparative human interpretability or publication priority.

## Sources and replication

### Split sharing and node coefficients

[Torralba, Murphy and Freeman. JointBoost and class subsets.](https://www.cs.ubc.ca/~murphyk/Papers/jointBoostPami07.pdf#page=5)

[Prokhorenkova et al. CatBoost and symmetric tree growth.](https://arxiv.org/pdf/1706.09516#page=6)

[Evgeniou and Pontil. Regularized multi-task learning.](https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/evgeniou%2Bpontil-2004.pdf#page=3)

[Agarwal et al. Hierarchical shrinkage and orthogonal stumps.](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=4)

[Interaction Forests. Rectangular and diagonal splits.](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=10)

### Truncation, price paths and explanations

[Liu and Jiang. Minimizing a sum of truncated convex functions.](https://arxiv.org/pdf/1608.00236#page=10)

[Yang and Carlone. Interval voting for truncated least squares.](https://www.roboticsproceedings.org/rss15/p03.pdf#page=5)

[Maity, Sun and Banerjee. Robust aggregation of heterogeneous effects.](https://www.jmlr.org/papers/volume23/21-0739/21-0739.pdf#page=7)

[Haynes, Eckley and Fearnhead. CROPS and penalty intersections.](https://arxiv.org/pdf/1412.3617#page=9)

[Merrick and Taly. Single-reference games and their averages.](https://arxiv.org/abs/1909.08128)

### Reproducible materials

[Study 248. Data cards, methods, tests and instructions.](https://github.com/AdamCage/BoostPaths/tree/v0.79.0/research/pooled248)

[Study 248. Two decision records, complete logs and 12 tables.](https://github.com/AdamCage/BoostPaths/tree/v0.79.0/results/248)

[Study 248. Implementation of growth and the price path.](https://github.com/AdamCage/BoostPaths/tree/v0.79.0/src/boostpaths/pooled_paths)

We repeated both development grids and all 810 external jobs, checking non-timing outputs. The software verifies 1,242 validation paths, 1,458 policy scores and 486 source summaries. Fourteen paths reached the iteration cap.
