# GuardBoost. Protecting logit mixtures and measuring the cost of changing their explanations

## Protecting a logit mixture

A model can beat its starting point on validation and still owe the entire gain to a handful of labels. We ask how far to move from a fixed tree ensemble when the same labels may be wrong for both predictors.

### Abstract

We consider three stopped binary classifiers. An adversary can exchange the labels of up to $k$ disjoint pairs from opposite classes. We minimize worst-case excess logistic loss relative to the first classifier. Along any ray from this anchor a single ordering of logit differences solves the adversary's problem. Supporting planes bound the remaining search, including directions whose optimum stays at the anchor. A second computation gives the smallest budget that rules out every strict improvement.

We also price the first change in the signed set of three most influential fields. Model weights and background weights can vary together. Normalizing the ranking constraints at the deployed model reduces this calculation to planar convex hulls and one-dimensional convex problems.

### Evidence and limits

On 24 new sources, GuardBoost improves mean test log loss from 0.473202 to 0.470686. It improves 15 source averages and ties nine. A uniform logit pool reaches 0.467029. The primary replication of our single pair-split model fails against the full set of three libraries. CatBoost leads. The protection applies to fixed validation predictions, including the selected stopping times.

## Learning a path with local interactions

The base learner is Flat from studies 245 and 246. With logit $f_i$, write $p_i=\sigma(f_i)$, $g_i=y_i-p_i$ and $h_i=p_i(1-p_i)$. A node has gradient and curvature sums $G,H$. A candidate right child has sums $G_R,H_R$. Put $s=H_R/H$. Centering the jump in the curvature metric gives the score and jump

$$
Q=\frac{(G_R-sG)^2}{\lambda+Hs(1-s)},\qquad J=\frac{G_R-sG}{\lambda+Hs(1-s)}.
$$

The children add $-sJ$ and $(1-s)J$ to their parent's value. These increments have weighted mean zero. Substitution into the regularized second-order objective gives a reduction of $Q/2$. The root starts at $G/(H+\lambda)$ and the learning rate scales the tree. Each child must have 16 observations and positive numerical curvature.

### What interacts

At every eligible node we scan ordinary thresholds, retain the best admissible bit A and construct a feature histogram on its smaller side. Subtraction gives the other side. With each threshold bit B of another column, four quadrants and the exclusive-or partition compete against A. A pair replaces A only if its gain, less $2\log(5(D-1))$ on the $Q$ scale, beats the incumbent. Here $D$ counts encoded columns. Descendants see the winning partition.

The Jump control omits the pair scan. The anchor bit in the node is distinct from the anchor model used later. Fixing A keeps the search small but can miss a balanced interaction when irrelevant variables win the marginal scan. The fee is a complexity heuristic. It gives no familywise error bound over adaptively grown trees.

### What the node counts show

The first Flat models have 11,161 pair nodes among 275,775 splits. Of these pair nodes 1,790 are exclusive-or and 9,865 have a splitting child. Flat beats Jump on 14 sources but has higher mean loss by 0.003781. With guarded weights the count falls to 12 and the mean gap is 0.003177. Page 15 compares selection rules. Pooling also improves mean loss for Jump.

## A contrast under label exchanges

Write $F=[f_0,f_1,f_2]$ for the three columns of validation logits on $n$ rows. The model weights $w$ belong to the probability simplex. With binary labels $y$, define mean loss and the criterion

$$
L_y(f)=n^{-1}\sum_i [\log(1+\exp(f_i))-y_i f_i],
$$

$$
R_k(w)=\max_{u\in\mathcal{Y}_k}\{L_u(Fw)-L_u(f_0)\}.
$$

An element of $\mathcal{Y}_k$ changes an equal number of original positives and negatives, at most $k$ of each. The unchanged labels are admissible. A maximum of convex functions is convex. The anchor $e_0$ attains zero, so an exact minimizer weakly improves on it for every allowed relabeling of these same rows.

### Proposition 1. The adversary needs two ordered lists

Let $d=Fw-f_0$. Sort its entries on positives in decreasing order $a_1,a_2,\ldots$ and on negatives in increasing order $b_1,b_2,\ldots$. Then

$$
R_k(w)=L_y(Fw)-L_y(f_0)+n^{-1}\sum_{j=1}^k \max(0,a_j-b_j).
$$

Proof. A change from one to zero adds $d_i/n$ to the contrast. The opposite change subtracts this amount. At any fixed count the first entries of both orders are optimal. Marginal gains decrease, so only positive terms need be taken. Fractional exchanges give the same answer. At any fractional count, the optimal lists have a common fraction of their next entry. The gain interpolates adjacent integers and its maximum is attained at an integer. This also explains the connection to preserving class marginals in robust optimization.

### An alternative objective

Worst absolute loss uses the largest logits on positives and the smallest logits on negatives. That orders predictions by $Fw$ instead of $Fw-f_0$. An exchange that damages both models equally can change the former ordering and contributes zero to the contrast. This is the reason to expose the comparator explicitly.

## Solving the triangle by rays

Set $A=f_1-f_0$, $B=f_2-f_0$ and $d_z=zA+(1-z)B$. Every prediction in the triangle is $f_0+t d_z$ for $0\leq t,z\leq1$. For a fixed $z$ the surcharge in Proposition 1 is $t$ times the surcharge of $d_z$. Its maximizer works all along the ray. The radial objective is smooth and convex. We check the endpoints and use bracketed Newton steps with bisection.

### Proposition 2. A lower bound survives a zero step

At the trial point choose a maximizing label vector $u$ for the direction $d_z$, even at $t=0$. Let $V$ denote the current objective, $g_1,g_2$ the inner products of $\sigma(f_0+t d_z)-u$ with $A,B$, divided by $n$, and $h=zg_1+(1-z)g_2$. Convexity of the active loss gives, for any trial ray and radius,

$$
R_k(t',z')\geq V-th+t'[h+(z'-z)(g_1-g_2)].
$$

If $g_1\geq g_2$, discard angles to the right of $z$, otherwise discard those to the left. On the discarded sector the displayed bound is at least $V-th+\min(0,h)$. At an exact radial optimum this equals $V$, including when the optimum is the origin. With an approximate radial solve keep the actual lower bound.

For the retained sector minimize the same plane over its three corners. Take the minimum over this bound and all discarded bounds, and the best feasible value as upper bound. After testing both extreme rays we bisect until the gap is at most $10^{-10}$. No search for the minimum of a flat angular profile is needed. A tied exchange still supplies a valid supporting plane. All active exchanges have the same radial derivative at positive radius.

### Computation

Selecting the top entries by partition and sorting just those entries costs a linear scan plus $O(k\log k)$ work per direction. Each radial iteration needs a linear pass. Working storage is linear in validation rows. Across 1,440 optimized pools the largest reported gap was below $10^{-10}$ and the largest number of trial rays was 27. This excludes the cost of fitting the trees.

## When does the anchor become unbeatable?

This additional diagnostic was developed after inspecting the external results. It changes no predictions. Define the best one-sided derivative at the anchor

$$
M_k=\min_{0\leq z\leq1}\max_{u\in\mathcal{Y}_k} [z a_u+(1-z)b_u],
$$

where $a_u=A^\top(\sigma(f_0)-u)/n$ and $b_u=B^\top(\sigma(f_0)-u)/n$. A strict improvement exists exactly when $M_k<0$. A negative derivative yields a feasible small step. Conversely convexity along any improving ray makes its derivative at zero strictly negative.

### Proposition 3. Two exchange patterns suffice

There is a distribution on at most two admissible relabelings whose expected derivatives on both pure rays are at least $M_k$. To see this, the envelope in the display is the maximum of finitely many affine functions. At an interior minimum two active slopes bracket zero, allowing equality. Mix those lines to cancel their slope. Their common height at the minimizer is then attained everywhere. At a left endpoint minimum choose an active line of nonnegative slope. At a right endpoint choose one of nonpositive slope. Either one suffices.

For any trial direction the active line gives an upper bound via its value there. Any mixture of lines gives a lower bound via the smaller endpoint of its average. Bisect by the sign of the active slope and keep the latest bracketing lines. Recompute both endpoint derivatives by applying their label changes. This dual calculation distinguishes an optimal refusal to move from a solver that merely missed a direction.

Since $M_k$ increases weakly with $k$, binary search finds the first blocking budget, if it exists. We use a lower bound of at least $-10^{-10}$ as the numerical rule and retain the neighboring budget. The labels in this certificate can be randomized. A single exchange pattern need not deter both directions.

## When neither edge can help

Consider twelve rows, six positive, six negative, and zero starting logits. On the first three positives A adds $(3,1,1)$, on the other three B adds the same vector, and all other entries are zero. For illustration choose one exchange explicitly. The study's default would give zero here.

Both pure derivatives are $(-2.5+3)/12=1/24$. A half-and-half direction reduces the largest exposed entry to 1.5, yielding $-1/12$. The two edges stay at the anchor. Symmetry and convexity put a joint optimum on the bisector. Its weights are approximately $(0.20283,0.39858,0.39858)$ and its worst excess loss is $-0.03169$. Two exchanges block every direction. The offline Triangle example lets the reader move the weights.

### Does this happen in fitted models?

In a post hoc pass we rebuilt all 72 Flat validation matrices and verified their original digests. Both edge derivatives are nonnegative while the joint derivative is negative in exactly three cases. B and A below denote endpoints, Joint is an upper bound on $M_k$, Stop is the first blocking budget and Test is the paired test loss change. Split indices start at zero.

| Source | Split | k | Stop | B | A | Joint | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| avila | 2 | 16 | 17 | +0.0012116 | +0.0000717 | -0.0000365 | -0.0000313 |
| bundes | 1 | 10 | 12 | +0.0001636 | +0.0001387 | -0.0004774 | -0.0005092 |
| ranked10 | 1 | 9 | 10 | +0.0000632 | +0.0031377 | -0.0003419 | -0.0002725 |

The gains are small. At the registered budgets, 40 fits have a positive lower bound and 32 have a negative upper bound. These account exactly for the 40 unchanged and 32 changed pools. Four fits already block movement with clean labels. This same-sample diagnostic explains the decisions. It cannot establish transfer.

## The explanation being protected

Let $x$ be a test object and $r$ a training reference. For each stopped logit function $f$, the game on a set $S$ of source fields is the prediction with fields in $S$ taken from $x$ and all others from $r$. Encoded columns in one group switch together. The Shapley contribution of a field is its expected marginal change in a uniformly random field ordering.

### Exact games for restricted paths

Traverse only paths reachable by these hybrid inputs. Bind a source field once and reuse its binding at later predicates, including both bits of a paired predicate. A terminal contribution on a restricted subcube fixes $d$ fields, of which $a$ are on the query side. For an included field, the probability of arriving just before that field with all other requirements met is

$$
\frac{(a-1)!(d-a)!}{d!}.
$$

For an excluded field the weight is negative with magnitude $a!(d-a-1)!/d!$. Each formula is used only when such a field exists. They follow by counting orders of the constrained fields. Unbound fields are irrelevant. Summing the terminal games recovers the prediction minus its reference. Enumeration of small grouped games checks the implementation for all five methods.

### Two linearities

Denote a single-reference contribution of field $i$ on path $l$ by $\phi_{ril}$. At reference weights $q$ and model weights $w$ the contribution is $\sum_{r,l}q_r w_l\phi_{ril}$. Compiling Flat multiplies tree values by the path weights and combines the intercepts. This preserves the entire game, including each hypothetical hybrid. The decomposition concerns the logit. Additivity does not generally survive the sigmoid.

### Computation limits

A paired node can query two previously unbound fields. The number of subcubes can therefore grow rapidly with depth. Flat caps tree depth at eight. Exactness for a finite reference game does not imply that a larger reference sample or a conditional distribution would give the same rankings.

## Joint changes of model and background

Start with four training references of weight one quarter and four reserves of weight zero. Each final weight is between zero and one quarter. At most 0.1 total mass may move to reserves. A constrained version preserves the mean reference logit of the deployed pool $w_*$, even while other model weights are tested. This is a fixed moment of the reference vector. Enforcing the moment anew for every mixture would change the problem.

The unconstrained transfer polytope is a truncated cone generated by moving mass from each donor to each receiver. At fixed transferred mass the source and destination shares range over two simplices. For transfers below one quarter the individual caps are automatic. Intersecting with the fixed moment adds crossings on edges of this product. Enumerating its vertices and the origin gives at most 65 candidates, using the construction of study 246.

### The signed set

Freeze the three fields with largest absolute contribution at deployment with the original references, and their signs $s_i$. The order within the set is immaterial. For selected $i$, outsider $j$, sign $\eta\in\{-1,1\}$ and reference vertex $q$, form one vector with entries

$$
a_l=\sum_r q_r(s_i\phi_{ril}-\eta\phi_{rjl})-10^{-10}.
$$

For a fixed mixture, each margin is linear in the reference weights on their simplex. All signed selections survive every allowed transfer exactly when $a^\top w>0$ for every row. If any row fails at deployment we already have a witness. If every coefficient of a row is positive it can be dropped outright. These operations preserve the full set of possible failures.

### Counting comparisons

With $P$ fields and $V$ reference vertices, the top-three check generates $6V(P-3)$ rows per object. Comparing both signs of every outsider also detects the loss of a selected sign. At equality the strict margin fails even if the original tie-breaking convention would keep the same names.

## The first change in a signed explanation

Define $C$ as the infimum of $R_k(w)$ over mixtures with at least one failing row. The infimum over an empty set is positive infinity. Finite values may be negative because the comparator is the first model. To price a change relative to the optimum subtract $\min R_k$.

### Proposition 4. A planar reduction

Suppose all remaining margins are positive at the deployed center. Normalize each by $a^\top w_*$. On the two free coordinates $v=(w_1,w_2)$ every normalized margin now equals

$$
1+b^\top(v-v_*),\qquad b=\frac{(a_1-a_0,a_2-a_0)}{a^\top w_*}.
$$

A nonvertex gradient is a convex combination of hull vertices and so is its entire normalized affine function. A failing combination forces a vertex to fail. Therefore the union of failure halfspaces is unchanged by keeping just hull vertices. One can sort and take the hull in $O(m\log m)$ comparisons for $m$ rows. We use integer orientation tests on homogeneous coordinates derived from the supplied binary floating-point margins. Earlier model arithmetic is still rounded.

### Why equality segments suffice

Join the center to any failing minimizer. The segment intersects a retained equality, possibly at its endpoint. By convexity the objective there is at most $\max(R_k(w_*),C)$. If deployment is within $\epsilon$ of optimality, this is at most $C+\epsilon$. Hence the minimum over retained equality segments lies in $[C,C+\epsilon]$. Each segment is convex and one-dimensional. Bisection with an active attack gives supporting lower bounds and explicit witnesses. Subtract the center gap from the smallest lower bound and intersect with the global lower bound. This accounts for numerical optimization error, subject to floating-point accuracy.

## A panel of 24 external sources

The earlier eleven-source comparison gave a favorable exploratory result for one preset per method. To check transfer we assembled a different panel. All tasks use binary targets and finite numeric columns. Many targets are derived. Source selection involved inspecting labels and available splits. The panel is purposive and offers no random sample from an industry-wide population.

### Three collections

Nine UCI sources cover frog calls, layouts in a manuscript, weather forecast error, parking, power demand, a robot grip signal, room occupancy, Wi-Fi localization and glove movements. The sensor tasks mix recognition and forecasting. Only the robot task keeps an original binary label in this group.

Seven further sources cover two transport surveys, the Hillstrom campaign, ranked game states, shopping histories, online learning and MovieLens 1M. Eight statistical panels cover football, bird observations, economies, flows, trade, cycling, rainfall and fertilizer use on rice farms. The source cards document labels, chronology, omissions and provenance. Encodings of one field such as the genre vector are grouped for the explanation game.

### What gets repeated

Across the first partitions the total is 374,784 rows, including 71,645 test rows. No individual partition shares a complete input profile across roles, even after conversion to binary32. Each role has both labels. A change of embargo in beantrade slightly changes total row counts.

Twenty sources keep the test set while varying the training and validation boundary or grouping. Four vary all roles, with possible overlap across repetitions. The three splits measure sensitivity. The source remains the unit of comparison. The largest individual table is below 100,000 rows. The experiment cannot establish large-scale throughput.

## Protocol and computational cost

We fixed the data fingerprints, model settings and plan before fitting. A second local record fixed trajectories, weights and external measurement code before scoring held-out rows. The records have no independent timestamp. The subsequent blocking analysis is separate. All validation paths were refitted on evaluation, then refitted again on replay. The validation curves, chosen coefficients, prediction hashes and external diagnostics reproduced, with clocks excluded.

### Which models compete?

The first three proposals per method were carried over from study 246. Flat and Jump use 128 bins, depths 8, 6, 8, rates 0.09, 0.12, 0.05 and penalties 2, 2, 6. The library proposals use the same fixed generator as before. These are prescribed settings on numeric inputs. The comparison does not address optimized native categorical pipelines or extensive tuning. Stop after 50 rounds without a strict validation improvement, retaining the earliest minimum. Of 1,080 paths, 29 reached the cap of 1,536 rounds. There is no refit on the union of training and validation rows.

| Method | AUC | Brier | CPU 1 | CPU 3 | AUC G | Brier G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 0.77091 | 0.14772 | 0.24089 | 0.79926 | 0.77260 | 0.14678 |
| Jump | 0.77008 | 0.14743 | 0.17925 | 0.56510 | 0.77181 | 0.14675 |
| CatBoost | 0.77838 | 0.14492 | 1.32465 | 3.83377 | 0.78049 | 0.14482 |
| LightGBM | 0.76253 | 0.14937 | 0.19835 | 0.57617 | 0.76845 | 0.14808 |
| XGBoost | 0.76078 | 0.14962 | 0.21289 | 0.70161 | 0.76555 | 0.14810 |

AUC and Brier appear for the first model and guarded pool (G). CPU columns give mean seconds for fitting one or three trajectories. For each split use the larger total across search and reconstruction. We used one thread per job and up to 18 concurrent workers. The separate Flat guard solve averaged 0.0076 seconds in search. Timing resolution is coarse for tiny jobs.

Matching the number of proposals leaves meaningful runtime differences. The first Flat path costs less here than CatBoost, more than LightGBM or XGBoost. The primary endpoint uses equal counts and never selects by recorded time.

## The primary replication fails

The endpoint is mean test log loss, averaged over the three splits within a source and equally over 24 sources. For the primary comparison use the First column only. The other columns give the validation winner among three, equal logit weights, clean stacking and guarded weights. Each row uses its own paths.

| Method | First | Best | Mean | Stack | Guard |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 0.473202 | 0.471757 | 0.467029 | 0.470586 | 0.470686 |
| Jump | 0.469421 | 0.469491 | 0.464988 | 0.467890 | 0.467509 |
| CatBoost | 0.457109 | 0.459115 | 0.453432 | 0.457903 | 0.457010 |
| LightGBM | 0.483776 | 0.480892 | 0.473138 | 0.478397 | 0.480309 |
| XGBoost | 0.472475 | 0.465166 | 0.464974 | 0.464201 | 0.467987 |

### Single-path differences

We required both a lower mean loss and strict wins on more than half of all sources against each of the three libraries. An additional statistical claim requires exact two-sided sign tests with Holm adjustment over the three rivals. Loss differences are Flat minus rival. A tie is within $10^{-12}$ and drops out of the sign test. W, T and L count wins, ties and losses.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | +0.016093 | +0.003956 | 5 | 0 | 19 | 0.01322 |
| LightGBM | first | -0.010575 | -0.003092 | 20 | 0 | 4 | 0.00463 |
| XGBoost | first | +0.000727 | -0.001744 | 18 | 0 | 6 | 0.02266 |

The criterion holds against LightGBM alone. CatBoost wins 19 times. XGBoost has a slightly better mean despite losing on 18 sources. Sign tests address directions under independent fair signs at the null. They do not measure the mean advantage. These assumptions can be strained by related applications and source selection.

Removing each source in turn leaves the mean gap against CatBoost between 0.00749 and 0.01712. The range against LightGBM is -0.01207 to -0.00612. Against XGBoost it spans -0.00453 to 0.00478.

## Where the signs and means diverge

First paths only. Flat is the test loss. Every other numeric column is the difference of Flat from the named method. Read negative values as improvements for Flat.

| Source | Flat | v Cat | v Light | v XGB | v Jump |
| --- | ---: | ---: | ---: | ---: | ---: |
| anuran | 0.52974 | +0.02107 | -0.04523 | -0.09257 | -0.01425 |
| avila | 0.52673 | +0.00302 | -0.00382 | -0.00218 | -0.00046 |
| beantrade | 0.66967 | +0.00048 | +0.00148 | -0.00164 | +0.00043 |
| biketime | 0.13656 | -0.00034 | -0.00061 | -0.00140 | +0.00092 |
| birdwatch | 0.27746 | +0.00417 | -0.00121 | -0.00185 | -0.00061 |
| brumpark | 0.24409 | -0.00047 | -0.00058 | +0.00267 | +0.00145 |
| bundes | 0.68842 | +0.00409 | -0.00160 | -0.00439 | +0.00109 |
| cobot | 0.10690 | -0.00742 | +0.00034 | -0.00087 | -0.00071 |
| esflow | 0.20269 | +0.00382 | -0.00030 | +0.00030 | +0.00051 |
| glove | 0.13385 | +0.06102 | +0.02372 | -0.02693 | -0.00152 |
| hillstrom | 0.40242 | +0.00226 | -0.00031 | -0.00156 | -0.00094 |
| ml1m | 0.59115 | +0.00008 | -0.01026 | -0.00353 | +0.00086 |
| moocweek | 0.56914 | +0.00185 | -0.00892 | -0.00926 | -0.00270 |
| optima | 0.45537 | +0.00351 | -0.00894 | +0.00672 | +0.00254 |
| pwtfall | 0.69686 | -0.00466 | -0.01816 | -0.01709 | -0.00748 |
| rain5city | 0.45945 | +0.01220 | -0.00972 | -0.02214 | -0.00039 |
| ranked10 | 0.54505 | +0.00781 | -0.00558 | -0.00036 | +0.00030 |
| ricefarm | 0.84353 | -0.00261 | -0.03492 | +0.05985 | +0.11806 |
| roomcount | 0.80733 | +0.21391 | -0.11306 | +0.12167 | -0.02364 |
| seoulbias | 0.63654 | +0.02258 | -0.00094 | +0.02850 | +0.02064 |
| swissmetro | 0.58512 | +0.00818 | -0.00381 | -0.00366 | -0.00059 |
| tafeng | 0.58515 | +0.00506 | -0.00237 | -0.00259 | -0.00056 |
| tetouan | 0.64798 | +0.01522 | -0.01016 | -0.00862 | -0.00140 |
| wifiloc | 0.01565 | +0.01141 | +0.00117 | -0.00163 | -0.00083 |

On roomcount a single positive test episode dominates many rows. Ricefarm has only 63 observations in its minority test class. These are genuine transfer challenges with limited independent evidence. Both stay in the primary mean. Removing roomcount alone changes the mean sign against XGBoost.

## Does guarding improve selection?

This secondary family has eight two-sided tests with its own Holm adjustment. The left side is always GuardBoost, the guarded pool of three Flat paths. Each library either pools its three logits with the identical criterion or selects the validation winner. The final rows use the first Flat model and its best single validation choice.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | guard | +0.013676 | +0.003426 | 5 | 0 | 19 | 0.03966 |
| LightGBM | guard | -0.009622 | -0.000282 | 14 | 0 | 10 | 1.00000 |
| XGBoost | guard | +0.002700 | -0.001198 | 16 | 0 | 8 | 0.60636 |
| CatBoost | best | +0.011571 | +0.004247 | 3 | 0 | 21 | 0.00194 |
| LightGBM | best | -0.010206 | +0.001132 | 11 | 0 | 13 | 1.00000 |
| XGBoost | best | +0.005520 | -0.000465 | 14 | 0 | 10 | 1.00000 |
| Flat | first | -0.002515 | -0.000318 | 15 | 9 | 0 | 0.00049 |
| Flat | best | -0.001071 | +0.000572 | 5 | 0 | 19 | 0.03966 |

The new rule gains 0.002515 over the first Flat path in mean loss. Its nine ties are consistent with choosing the exact anchor in all three splits on those sources. The adjusted sign result favors GuardBoost in that comparison. Against selecting the best single Flat path the mean also improves, yet the direction reverses on 19 of 24 sources. The specified secondary mechanism criterion requires a majority against both. It fails.

### Sensitivity to the split

In the primary test the three Flat win counts against CatBoost are 3, 6 and 8. Against LightGBM they are 17, 15 and 20. Against XGBoost they are 18, 12 and 21. Mean differences against XGBoost are respectively 0.00647, 0.00547 and -0.00975. The counts and sizes of the gaps both matter. The full paired table includes medians and leave-one-source ranges for every split.

### Follow-up comparisons

Against the same guard procedure fitted to CatBoost paths the mean gap is 0.013676 and CatBoost wins 19 times. These matched comparisons isolate the path family more directly than comparisons with unpooled library winners. The protected choice alone does not close the gap.

## How much protection is useful?

For $n$ validation labels set $k=\min(n_+,n_-,\lfloor\sqrt{n}/4\rfloor)$. The range was 3 to 39 pairs. This rule specifies a sensitivity scale. We have no estimate of the number of erroneous labels. Free allows up to $2k$ unconstrained flips. Double doubles the pair budget subject to class counts. Hard restricts the guarded choice to vertices.

| Rule | Loss | Worst | Changed | Mixed | Worse | Harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0.473202 | +0.000000 | 0 | 0 | 0 | 0.000000 |
| best | 0.471757 | +0.002895 | 64 | 0 | 15 | 0.002815 |
| mean | 0.467029 | +0.001454 | 72 | 72 | 8 | 0.000517 |
| stack | 0.470586 | +0.001807 | 68 | 47 | 11 | 0.002373 |
| guard | 0.470686 | -0.001297 | 32 | 30 | 2 | 0.000142 |
| free | 0.470737 | -0.001293 | 30 | 28 | 2 | 0.000145 |
| double | 0.471417 | -0.001128 | 5 | 4 | 0 | 0.000000 |
| hard | 0.471342 | -0.001142 | 5 | 0 | 1 | 0.000003 |

The table covers Flat. Worst is mean excess validation loss under the original $k$ exchanges for every rule. Changed counts departures from the anchor. Mixed counts multi-path pools. Worse counts test regressions against the anchor across 72 splits. Harm averages the positive part of the change, including zeros. Guard regresses twice, on glove split 0 and tetouan split 2. Clean stacking regresses eleven times. Pooling equally improves the mean over Guard on 20 sources but regresses against the anchor on eight splits.

## Stability and compactness do not coincide

We use the same 32 test queries per split and eight training references across methods. Size is the mean percentage of source fields needed for 90 percent of absolute attribution mass, counting the full width for an inactive explanation. Signed is the fraction of three slots recovered with matching sign after replacing the entire background by the reserve. Other columns count the percentage of queries retaining the signed set against every allowed transfer of up to 5 or 10 percent of total mass.

| Method | Rule | Size | Signed | Fixed 5 | Fixed 10 | Free 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | first | 53.38 | 61.14 | 74.13 | 53.04 | 33.07 |
| Flat | guard | 53.29 | 61.30 | 74.31 | 53.12 | 32.86 |
| Jump | first | 53.48 | 60.79 | 73.48 | 51.61 | 33.20 |
| Jump | guard | 53.32 | 61.00 | 74.05 | 52.17 | 33.51 |
| CatBoost | first | 56.53 | 59.33 | 70.62 | 50.22 | 32.47 |
| CatBoost | guard | 56.88 | 59.78 | 70.44 | 48.87 | 31.68 |
| LightGBM | first | 52.19 | 58.59 | 68.40 | 47.27 | 30.12 |
| LightGBM | guard | 51.68 | 59.87 | 70.10 | 49.78 | 32.94 |
| XGBoost | first | 52.35 | 58.26 | 70.14 | 47.92 | 30.60 |
| XGBoost | guard | 52.14 | 59.35 | 71.22 | 49.13 | 32.20 |

The two requirements are lower or equal Size and higher or equal Fixed 10 than each library under the same rule. Flat and GuardBoost each clear the stability requirement. Neither clears the size requirement against LightGBM and XGBoost. A fixed mean logit defines a different feasible background set for each model. Under the common free transfer, guarded LightGBM slightly exceeds GuardBoost.

Across compilation checks on Flat and Jump the maximum score discrepancy is below $2\cdot10^{-14}$ and the largest contribution discrepancy below $5\cdot10^{-14}$. Native reconstruction differs by up to $1.85\cdot10^{-5}$ for XGBoost. All other methods remain within $2\cdot10^{-13}$. These compare logit games with numerical predictors. Neither compactness nor stability measures how easily people understand a decision.

The denominator is 2,304 query instances per method and rule. Repeated queries can use different training references. No difference in this section should be interpreted as a confidence interval for a population or a formal noninferiority test.

## Cost of changing the explanation

For the first eight of the 32 queries in each split, the signed set is defined by the deployed GuardBoost. This yields 576 query instances. Repeated test objects can occur. We vary the model over the same three stopped paths and allow different reference sets. The joint audit was specified before external scoring.

| Support | Center | Zero | Unit | Infinite | Rows | Solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 576 | 499 | 435 | 263 | 32256 | 792 |
| preserve | 301 | 263 | 230 | 140 | 558576 | 1021 |
| free | 184 | 163 | 145 | 90 | 548352 | 520 |

Center counts stable queries when only the background can change. Zero requires stability for all mixtures with $R_k\leq0$. Unit requires stability for $R_k\leq\min R_k+1/n$. These regions need not contain one another. Infinite means the set survives every mixture, even at arbitrarily poor validation scores. Rows counts all signed linear inequalities. Solved counts the one-dimensional minimizations that remain after positivity, center and hull checks.

### Reading a certificate

With the original references, 499 signed sets survive every mixture meeting the anchor guarantee. With up to ten percent transfer preserving the nominal mean, 301 survive at the deployed center and 263 survive the entire zero sublevel. With unconstrained mean the latter count falls to 163. A stable displayed explanation can therefore become ambiguous without surrendering the validation guarantee.

Every finite interval has width below $1.83\cdot10^{-10}$. We verified a concrete transfer, mixture, ranking margin and relabeled loss at each finite upper bound. No interval straddles either decision threshold under the numerical rules. These computations use ordinary floating-point operations and tolerances. They are conditional on the precise paths, reference game and finite input coefficients.

## What the evidence supports

Three distinctions matter. A logarithmic pool, an adversarial comparison to a feasible reference, and agreement of feature rankings over a set of models all have precedents. The narrower contribution here is the linked computation on three predictors. A common ordering handles every radius along a direction. A mixture of two exchange patterns can explain refusal to move. The same convex validation objective then prices a change of signed explanation under joint movement of model and background.

### Limits of the comparison

The attack takes place after training. A different validation labeling could change the early stopping time, changing all three logit columns. The optimization result does not cover that event. Labels may also drift in prevalence, features may change, and dependence between repeated rows may dominate any individual exchange. The rankings refer to a particular substitution game. Correlated fields can yield unrealistic hybrid observations.

The observed reduction in regressions relative to clean stacking comes with a cost. Simple equal weighting has better average log loss on this panel. Larger exchange budgets can suppress useful moves. The plan includes no control minimizing worst absolute loss under the identical exchange budget. A separate comparison with that objective is needed to isolate the role of subtracting the first model. A comparison built after inspecting these outcomes would require fresh evidence.

### Reproducibility

The release contains the two local records, all 1,080 validation curves, test metrics and prediction digests, the 72 additional blocking profiles, eleven CSV tables and two offline pages. The standard-library checker rebuilds tables and both pages from the records. Independent retraining requires the original datasets and the stated numerical environment. The archive excludes raw observations and row-level logit vectors. The next page links the methods and source notes.

## Related methods and research materials

The references below link to specific work. Section and equation numbers appear in the accompanying related-work note. In particular, prior contrastive objectives already compare against a feasible baseline under common uncertain labels. The finite exchange model here is a marginally constrained uncertainty set. The ranking criterion concerns a set of predictor and background pairs.

### Decision rules and robust optimization

[Heskes. Selecting weighting factors in logarithmic opinion pools.](https://papers.nips.cc/paper_files/paper/1997/file/59f51fd6937412b7e56ded1ea2470c25-Paper.pdf)

[Loog. Contrastive pessimistic likelihood estimation.](https://arxiv.org/abs/1503.00269)

[Kouw and Loog. Target contrastive pessimistic risk.](https://arxiv.org/abs/1706.08082)

[Balsubramani and Freund. Aggregation with linear label constraints.](https://proceedings.neurips.cc/paper/2016/file/eaa52f3366768bca401dca9ea5b181dd-Paper.pdf)

[Frogner et al. Distributionally robust learning with label constraints.](https://jmlr.org/papers/volume22/19-1023/19-1023.pdf)

[Pasechnyuk and Stonyakin. Optimization on a square by cuts.](https://www.mathnet.ru/php/archive.phtml?jrnid=crm&option_lang=eng&paperid=718&wshow=paper)

### Explaining model families and reference choices

[Laberge et al. Partial orders for feature attributions.](https://www.jmlr.org/papers/volume24/23-0149/23-0149.pdf)

[Merrick and Taly. Single-reference games and their averages.](https://arxiv.org/abs/1909.08128)

[Cifuentes et al. Uncertainty of SHAP scores under distribution shifts.](https://arxiv.org/abs/2401.12731)

[Asudeh et al. Ranking stability over regions of scoring weights.](https://www.vldb.org/pvldb/vol12/p237-asudeh.pdf)

### Data and replication

[Harper and Konstan (2015). The MovieLens Datasets. ACM TiiS 5(4).](https://doi.org/10.1145/2827872)

[Study 247. Source cards, protocol, related work and reproduction.](https://github.com/AdamCage/BoostPaths/tree/v0.78.0/research/guarded247)

[Study 247. Machine-readable evidence and offline examples.](https://github.com/AdamCage/BoostPaths/tree/v0.78.0/results/247)
