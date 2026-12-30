# What changes below the first two-field split?

## A two-field gate and its descendants

A two-field predicate does two jobs. It makes a prediction through an immediate score change. It also picks a branch where later rules can specialize. Can a validation sample tell us how much to trust each part?

### Three questions that require different controls

We compare a boosted tree algorithm with an axis-only counterpart and three libraries. We then freeze the routing and remove specific score increments, one group at a time. Finally we ask whether validation fitting improves the original predictor and whether equally flexible depth-based controls can do as well.

On eleven new binary tasks, the prespecified model, Flat, beats LightGBM on seven and XGBoost on eight at a common CPU cap. It wins five against CatBoost and has higher mean log loss. Removing the score changes below a first pair makes ten fitted models worse. Separately scaling these changes in RelayBoost fails to improve the average over the uncorrected trees.

### Contribution and scope

RelayBoost pools the first explicitly bivariate step and the subsequent steps across an ensemble. Four fitted numbers suffice to reweight these parts and adjust the overall level and scale. The resulting tree representation admits a sharp sensitivity calculation for signed feature rankings under simultaneous reference and parameter changes.

This is a research draft. The predictive study covers eleven numeric binary tasks. The sensitivity result is conditional on fitted trees, an objective and a finite reference pool. Reproducible attributions and stable rankings are distinct properties. Neither measures how well people understand a model.

## How a pair enters a growing tree

The base model is Flat from study 245. At the current node let $g_i=y_i-p_i$ and $h_i=p_i(1-p_i)$ be the negative gradient and logistic curvature. Denote their sums on the node by $G,H$, and on the true side of a candidate bit $B$ by $G_B,H_B$. Define

$$
q_B=H_B/H,\quad T_B=G_B-q_B G,\quad V_B=Hq_B(1-q_B).
$$

The node contributes a step of size $\delta_B(B-q_B)$ within its support, with score equal to the improvement in twice the local quadratic objective. Penalize the jump between the two children by $\lambda\delta_B^2$ in this convention.

$$
\delta_B=\frac{T_B}{V_B+\lambda},\qquad S_B=\frac{T_B^2}{V_B+\lambda}.
$$

### A restricted competition

The best eligible single-field threshold supplies the first bit. For each cut on another field we form five partitions of the resulting four cells. Four isolate one corner and one separates the diagonals. Renaming left and right adds no new partition. A valid pair must improve on the best axis after paying a fixed fee with $D$ fields,

$$
\tau=2\log(5(D-1)).
$$

Both children of the winner can keep growing. The axis-only Jump control uses the same shrinkage, minimum leaf sizes and grid. The pair search needs histograms conditional on one bit. It avoids enumerating all threshold pairs. The price counts partner fields and shapes, omitting the search over cut locations. It carries no general false discovery guarantee.

### The cost of the restriction

A weak marginal anchor can hide an informative pair. If independent balanced bits determine a noiseless exclusive OR, every irrelevant bit ties both relevant bits in population. With an irrelevant anchor all two-bit tables examined in that step have constant conditional response. An unrestricted pair scan would find the signal. Finite sample noise can break the tie in either direction.

## A partition of the stored score changes

In each fitted tree let $s_v$ be the cumulative score stored at node $v$, including shrinkage. For a route to leaf $\ell$, let $p$ be the first node using two fields and $q$ its selected child. Assign this tree three numbers

$$
U=s_p,\qquad V=s_q-s_p,\qquad W=s_\ell-s_q.
$$

On a route without a pair set $U=s_\ell$ and $V=W=0$. Reuse $U,V,W$ for the sums across trees. With training prior logit $b$ the uncorrected score is $f=b+U+V+W$. A second two-field test on the same route belongs to $W$, as does an ordinary threshold below the first pair.

### Proposition 1. Within-tree orthogonality

For one tree on its fitting rows, the three columns are pairwise orthogonal in the weighted inner product using the Hessians of that step. This holds for the realized, adaptively selected partitions.

Each internal node contributes one column supported there and centered under the fitting weights. It is orthogonal to the root constant. Two nonzero node columns have disjoint supports or one belongs to an ancestor and is constant on the support of the other. The inner product is zero in either case. Membership in each of the three groups is determined by the node and its ancestors. Each group is therefore a sum over a disjoint subset of this orthogonal family.

The proof is conditional on the columns. It requires neither an unbiased split search nor independent fields. Across boosting rounds the weights change, and the same function can appear in different groups. Cross terms generally survive on validation rows.

### A representation matters

A diagonal predicate and a depth-two tree of univariate tests can implement the same exclusive OR. In the first representation the entry increment may carry the entire varying score. In the second it is zero everywhere. Consequently the partition measures the fitted computation. It cannot identify a unique statistical interaction from the prediction function alone.

## Four coefficients and the same decisions

For a frozen winner define a row $X_i=(1,f_i-b,V_i,W_i)$ of the correction design. The adjusted predictor and criterion are

$$
f_\theta=f+a+c(f-b)+dV+eW,\qquad \theta=(a,c,d,e),
$$

$$
J(\theta)=\sum_i \log(1+\exp((1-2y_i)(f_i+X_i\theta)))+\frac{1}{2}\theta^\top D_0\theta,
$$

where $D_0$ is diagonal with entries $16,16,64,64$. The sum runs over the validation set. Positive ridge precision ensures a unique solution even if an entire column vanishes. No coefficient has a sign restriction. The global control fixes $d=e=0$.

### Proposition 2. Compilation and attribution

One change to the ensemble intercept and a single pass over node scores implement the corrected prediction on every input. In particular, change the intercept to $b+a$. A leaf below a first pair receives

$$
\widetilde{s}_\ell=(1+c+e)s_\ell+(d-e)s_q-ds_p.
$$

Substitution of the three increments proves the identity. Other leaves receive $(1+c)s_\ell$. The formula applies also to the score accumulated on a partial route. The number of decisions at inference is unchanged. The estimator retains the unadjusted forest for inspection.

Every hybrid of an object and a reference follows the same route before and after the rewrite. Linearity of Shapley values therefore gives, for any fixed grouping of fields and reference distribution,

$$
\phi_i(f_\theta)=(1+c)\phi_i(f)+d\phi_i(V)+e\phi_i(W).
$$

The base value is recomputed separately. An earlier field may contribute to the tail game because replacing it can redirect the input. Assigning a jump only to fields appearing at that node would in general give the wrong game.

## Does the boundary carry information?

Suppose strong corrections concentrate at greater depth. A benefit from reweighting the first pair and its descendants might simply reflect that fact. We construct two controls that keep every routing decision, the count of marked nodes by depth and the dimension of the fit.

### Proposition 3. Expected columns under relabeling

Mark every node with an explicit pair. Within each depth group uniformly permute the marks among the internal nodes, independently across depths. In the local version a group belongs to one tree. In the pooled version it extends across all trees. For a fixed route let $h_j$ be the fraction of marked nodes in the group at depth $j$, and put

$$
s_j=\prod_{k<j}(1-h_k).
$$

For a jump $z_j$ along that route the expected contributions to the entry and tail columns are

$$
E[V_j]=s_jh_j z_j,\qquad E[W_j]=(1-s_j)z_j.
$$

Indeed the route visits one node per traversed level. The probability of no earlier mark is $s_j$. The current mark is independent of that event. A previous mark suffices to assign this jump to the tail. Summing recovers both expected design columns without random sampling.

### What the comparison can distinguish

Fit the same four coefficients to these expected columns. Taking the expectation first avoids a new random seed, although fitting after averaging generally differs from averaging fitted predictors. A local root has a group of one and therefore keeps its mark. The pooled control loses that information. Neither control alters the fitted leaf or the thresholds.

Separately, removal experiments evaluate $b+U$, $b+U+V$ and $b+U+W$. Even in the last expression we follow the selected branch at the first pair. It removes the immediate change in score while retaining subsequent routing. Only a separate training procedure such as Jump measures performance when pair splits are forbidden throughout fitting.

## A signed ranking as a family of inequalities

For an object $x$ and reference $z_l$, a coalition of fields copies those fields from $x$ and leaves the rest at $z_l$. Its value is the model logit. Average the marginal change of field $i$ over uniform field orderings. With $L=f-b$, store three such Shapley values

$$
F_{li}=(\phi_i(L),\phi_i(V),\phi_i(W)).
$$

A repeated field is one player, including when it enters both a pair and an ordinary threshold. For nonnegative weights $q$ summing to one the adjusted attribution is

$$
\Phi_i(q,\theta)=\sum_l q_l F_{li}^{\top}(1+c,d,e).
$$

Freeze the $k$ largest absolute contributions and their signs at the deployed correction and initial reference weights. Call the set $S$, with signs $\sigma_i$. For $1\leq k<D$, persistence with slack $\epsilon\geq 0$ requires the following family of strict inequalities.

$$
\sigma_i\Phi_i-\eta\Phi_j-\epsilon>0,\quad i\in S,\quad j\notin S,\quad\eta\in\{-1,1\}.
$$

### Membership, signs and order

Taking both values of $\eta$ compares each signed member to every outsider in absolute value. Thus each retained field has its original sign and exceeds every outsider by more than the slack. A tie across the boundary fails. A change of order inside the set is allowed. At fixed $q$ the failure of any one inequality defines a closed halfspace in four parameters.

The intercept cancels from the inequalities but remains free in the logistic fit. Fixing it artificially can increase the apparent distance to failure. At fixed calibration, on the other hand, the inequalities are affine in the reference weights. The two sources of variation enter together through a bilinear expression.

### Why the mean can be misleading

Suppose two references give contribution vectors $(2,1)$ and $(1,2)$ for the same object. The overall attribution is three in both cases. Both reference logits are therefore equal. Even so, a complete switch changes the leading field and equal weights create a tie. Comparing the reference logits alone cannot detect this.

## Moving mass into a reserve

Start with $m$ references of weight $1/m$ and $m$ reserves of weight zero. Write $p$ for this vector. Allow new weights with total variation at most $r$ and no weight above $1/m$. In one version preserve the nominal average logit, using $B_l=f_{\theta_0}(z_l)$ at deployment.

$$
0\leq q_l\leq 1/m,\quad \sum_l q_l=1,\quad \frac{1}{2}\|q-p\|_1\leq r,\quad q^\top B=p^\top B.
$$

### Lemma. At most three active endpoints per direction

For $0<r\leq 1/m$ the feasible weights are the convex hull of $p$ and full-radius transfers. Each generating transfer involves a single donor and at most two recipients, or the reverse. Without the mean constraint a single donor and recipient suffice.

Only the original references can donate. Write any change as $t(-\alpha,\beta)$ with $\alpha,\beta$ probability vectors and $0<t\leq r$. Every feasible direction extends to $r$ by the coordinate cap and the bound on $r$. The mean constraint, when present, equates two weighted averages. The direction polytope has two simplex equations and at most one more independent equality. A vertex with more than three positive entries would admit a nonzero feasible perturbation of both signs by linear dependence.

If the single endpoint has score $B_i$ strictly between $B_j$ and $B_l$, the two opposite masses as fractions of the total are

$$
\frac{B_l-B_i}{B_l-B_j},\qquad \frac{B_i-B_j}{B_l-B_j}.
$$

Equal endpoint scores require only direct transfers. There are at most $1+m^3$ candidates including the origin. The implementation uses ratios of the supplied binary floating point numbers for the ordering and equality tests.

The constraint fixes a nominal moment. Recalibration can change the mean at the new parameters. Requiring equality at every new parameter vector would make the direction polytope itself depend on the fit.

## The cost of changing a list

### Theorem. Joint reduction to convex problems

Let $J_*=\min_\theta J(\theta)$. For a fixed signed list, fixed routing and the preceding reference sets, the least increase in $J$ that permits any failure equals

$$
\Delta=\min_{q\in Q_0}\;\min_{i,j,\eta}\;\min_{\theta:\ \sigma_i\Phi_i-\eta\Phi_j\leq\epsilon}\ J(\theta)-J_*,
$$

where $Q_0$ is the finite generating set. In particular every smaller excess protects against every allowed transfer, even when the transfer and coefficients are chosen together.

Fix the correction of any violating joint choice. Its failed inequality is affine in $q$, so some generator also violates it at that same correction. All generators are feasible, proving the converse. For each of the resulting $2|Q_0|k(D-k)$ contrasts the failure region is a halfspace. The positive definite penalty makes the objective coercive. A nonempty failure region therefore attains its minimum. Taking $c=-1$ and $d=e=0$ makes all attributions vanish, so failure is possible here.

### Computing a single boundary

Write $w=D_0^{1/2}\theta$ and $F(w)=J(D_0^{-1/2}w)$. Normalize a nonconstant failure inequality to $h(w)=b_0+u^\top w\leq 0$, with $\|u\|=1$. The Hessian dominates the identity. If the unconstrained optimum violates the statement, the cost is zero. Otherwise the constrained optimum is on the boundary. A strictly feasible minimizer could be improved by moving toward the unconstrained optimum until equality.

The numerical method projects the free solution onto the boundary in the local Hessian metric. Damped Newton updates in a basis tangent to the hyperplane then require at most three free coordinates. We evaluate a feasible witness after correcting roundoff on the largest component of the normal.

## Bounds for stopping the search

Let $g=\nabla F$, let $v$ be the approximate free solution and let $E=\|g(v)\|$. For any feasible point $w$ of one failure halfspace and any $\mu\geq 0$, its minimum excess $\delta$ satisfies

$$
F(w)-F(v)+\mu h(w)-\frac{1}{2}\|g(w)+\mu u\|^2\leq\delta\leq F(w)-F(v)+\frac{1}{2} E^2.
$$

Strong convexity bounds the infimum of $F+\mu h$ by its value minus half its squared gradient norm at any point. This gives the lower bound even for an infeasible evaluation point. Apply the same inequality to the unconstrained fit at $v$ for the upper bound. Maximizing the lower bound over $\mu$ gives $[h(w)-u^\top g(w)]_+$. At $w=v$ we obtain a cheap screen for every contrast.

### A second screen for steep validation loss

With a witness costing at most $A$, a competitive point satisfies $\|w-v\|\leq R$ by strong convexity, where

$$
R=E+\sqrt{E^2+2A}.
$$

Write the signed validation logits as $z_i(w)=b_i+a_i^\top w$. Throughout this ball their absolute values are bounded by $t_i=|z_i(v)|+\|a_i\|R$. Logistic curvature decreases with absolute logit. With logistic function $s$, a lower Hessian bound is

$$
K=I+\sum_i s(t_i)s(-t_i)a_i a_i^\top.
$$

Taylor expansion from $v$ and Cauchy-Schwarz in this metric give a lower bound for any competitive failure of the contrast,

$$
\frac{[h(v)]_+^2}{2u^\top K^{-1}u}-ER.
$$

If it exceeds $A$ this contrast cannot improve the witness. The argument applies inside the ball. We retain the original ball if the incumbent improves. Bounds in the code are numerical estimates in double precision. They do not enclose all rounding errors by interval arithmetic.

## How many label errors are tolerable?

This supplementary result was developed during external computation. It keeps all validation features, the original winner, the stopping time and the nominal signed list fixed. Only the four coefficients are optimized again. The original boundary $\Delta$ includes any specified reference transfers.

### Proposition 4. A deterministic conversion

Use whitened coordinates and the original $F$. At any center $v$ define $H=\nabla^2 F(v)$, $E=\|\nabla F(v)\|_{H^{-1}}$, $C=\max_i\|a_i\|_{H^{-1}}$ and $P=\max_i\|a_i\|_2$. Here $a_i$ is the signed whitened row. For any change of at most $k$ binary validation labels let $w'$ minimize the changed criterion. With $\alpha=1-C(E+kC)$,

$$
F(w')-\min F\ \leq\ \min\left\{\frac{k^2 P^2}{2},\frac{k^2 C^2}{2\alpha}\right\}.
$$

Omit the second term for $\alpha\leq 0$. Any bound strictly below $\Delta$ preserves the signed list for all those changes.

Flipping a label adds a signed linear logit to the objective. At the new optimum the old gradient therefore has norm at most $kP$ in Euclidean coordinates and $kC$ in the dual local metric. Strong convexity gives the first term.

For the second, the log of the logistic curvature has derivative bounded by one in absolute value [8]. Write $d=w'-v$ and $r=\|d\|_H$. Along the segment the Hessian dominates $\exp(-tCr)H$ at $v+td$. Integrate the directional gradient from zero to one and divide by $r$ when positive.

$$
(1-\exp(-Cr))/C\ \leq\ E+kC.
$$

The same bound holds for the original optimum with $k=0$. Both optima lie in the same local ball on which the Hessian dominates $\alpha H$. Strong convexity between them proves the second term. If $C=0$ every label change has zero effect. The bound is sufficient. A count of zero does not establish that one error would change the ranking.

We also checked this derivation by exhaustive refitting for three eight-row examples. Each used all 256 binary label vectors. One center was deliberately displaced to exercise the residual term.

## Eleven new classification problems

The panel contains 2,155,354 rows. We give each source one vote and one test partition. A large row count on one source cannot create evidence of transfer across problems. Splits, construction rules and input digests were recorded before tuning. Source selection used knowledge of label counts.

| Source | Train | Validation | Test | Fields | Target |
|---|---:|---:|---:|---:|---|
| mot | 1,103,294 | 281,744 | 187,096 | 6 | Inspection outcome |
| fanrpm | 81,000 | 36,000 | 36,000 | 4 | Fan load arrangement |
| metropt | 85,538 | 29,634 | 35,017 | 7 | Compressor state |
| pgcb | 17,333 | 5,628 | 6,738 | 9 | Supply restriction |
| i94flow | 25,220 | 8,538 | 6,365 | 8 | Hourly flow |
| ndvi | 8,436 | 2,109 | 300 | 27 | Land cover |
| ijcnn1 | 39,982 | 9,988 | 91,701 | 22 | Engine misfire |
| svmguide1 | 2,472 | 617 | 4,000 | 4 | Event class |
| nba | 22,673 | 7,919 | 9,006 | 13 | Home win |
| txhousing | 2,447 | 1,482 | 1,407 | 12 | Sales increase |
| clarklake | 3,631 | 1,082 | 957 | 24 | Ridership increase |

### Sources of dependence

The largest experiment uses selected 2019 inspections in Great Britain [9]. A positive label combines F and PRS outcomes. The latter can lead to a pass after rectification. January through August supply training observations. September and October supply validation data. The test spans only November and December.

Five sources come from UCI. The PGCB period was restricted after inspecting a discontinuity in recorded event rates. The NDVI validation labels have a different quality from the test labels. Two tasks use prepared LIBSVM data. The remaining three use basketball, housing and transit histories. Separate source notes specify every transformation.

No complete feature vector occurs across roles within a task even after conversion to binary32. Temporal dependence, spatial dependence and near duplicates remain possible. The test sets are neither random samples of tasks nor interchangeable individual replications.

## A retrospective common CPU limit

Flat and Jump each have twelve ordered configurations. The other three learners use twelve settings each from a seeded generator. Every trial sees at most 1,536 rounds and stops after 50 rounds without strict improvement. We retain the first validation minimum. Across a completed prefix of trials we keep the earliest raw winner and never refit on the union of training and validation rows.

### Accounting for completion

A trial includes training, validation, retaining the chosen prefix and scoring validation rows. Common data preparation, compilation warm-up, test prediction and explanation are outside the search. Calibration is charged when the raw incumbent changes. Relay includes decomposition and compilation of the updated scores. An uncalibrated procedure pays neither cost.

After warm-up we measured two entire passes with one model thread per job and up to 18 independent jobs on one host. Let $t_{mjk}$ be process time for method $m$, pass $j$, trial $k$, including any charge above. For each task set

$$
T_m(k)=\max_j\sum_{s=1}^k t_{mjs},\quad B=\max_m T_m(3),\quad K_m=\max\{k\leq12:T_m(k)\leq B\}.
$$

The maximum defining $B$ includes all eleven procedures. The two clocks are combined after accumulation. No partial trial reveals its quality. Equal completion times form a single event. The comparison uses the validation winner at $K_m$.

### What equal time means here

This is a retrospective reading of a completion log. The run did continue to all twelve trials. The cap allows different numbers of completed proposals and idle time after exhausting the grid. Variation in processor cores, memory contention and timer precision can change observed completion order. We also evaluate fixed prefixes, both clocks separately, and perturb each procedure's timing map by up to ten percent at fixed $B$.

There are 660 distinct trials. All validation paths and score digests agreed on repetition. A second local register fixed 205 distinct incumbents and their evaluation roles before scoring the external rows.

## Flat falls short against CatBoost

We required a lower mean test log loss and at least six strict wins against each library for uncorrected Flat. A tie means an absolute difference at most $10^{-12}$. The suffix G denotes the global correction. CPU is the mean percentage of each task's cap consumed by complete proposals. Full counts sources that admitted the entire grid.

| Method | Log loss | AUC | Brier | Trials | CPU % | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 0.349323 | 0.840432 | 0.118272 | 11.18 | 68.2 | 8 |
| Jump | 0.350109 | 0.838575 | 0.119043 | 11.45 | 55.4 | 9 |
| CatBoost | 0.345327 | 0.836340 | 0.115873 | 3.00 | 99.7 | 0 |
| LightGBM | 0.359899 | 0.841038 | 0.123055 | 11.64 | 57.7 | 9 |
| XGBoost | 0.353412 | 0.835592 | 0.119869 | 11.09 | 71.0 | 5 |
| Flat + G | 0.357410 | 0.848929 | 0.121603 | 11.18 | 68.5 | 8 |
| Jump + G | 0.357781 | 0.851523 | 0.122005 | 11.36 | 54.7 | 9 |
| CatBoost + G | 0.353449 | 0.847526 | 0.119758 | 3.00 | 100.0 | 0 |
| LightGBM + G | 0.357210 | 0.841038 | 0.121600 | 11.55 | 57.6 | 9 |
| XGBoost + G | 0.358270 | 0.835592 | 0.121790 | 11.00 | 70.6 | 5 |
| Relay | 0.356837 | 0.846734 | 0.121355 | 11.09 | 70.5 | 8 |

### Paired results

Change is Flat minus its rival. W and L count wins and losses for Flat. The next columns give the range of means after removing any one source. The last column gives Holm-adjusted two-sided exact sign test probabilities for the three primary comparisons.

| Rival | Change | W | L | Min LOO | Max LOO | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | +0.003997 | 5 | 6 | +0.001793 | +0.005282 | 1.0000 |
| LightGBM | -0.010575 | 7 | 4 | -0.013137 | -0.001703 | 1.0000 |
| XGBoost | -0.004089 | 8 | 3 | -0.004754 | -0.003211 | 0.6797 |

CatBoost has the lowest mean log loss and Brier score. Flat meets the descriptive rule against LightGBM and XGBoost. All three directions of the mean survive omission of any single task. None of the three sign tests rejects at the 0.05 family level. The tests assume independent, equiprobable signs under the null. The chosen panel limits generalization even if those assumptions hold.

## What drives the aggregate?

Test log loss at the registered common cap. Cat, LGB and XGB denote CatBoost, LightGBM and XGBoost. Lower is better.

| Source | Flat | Jump | Cat | LGB | XGB | Relay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mot | 0.580123 | 0.580119 | 0.579937 | 0.579863 | 0.579892 | 0.579983 |
| fanrpm | 0.257973 | 0.258670 | 0.262367 | 0.271784 | 0.268054 | 0.253768 |
| metropt | 0.126459 | 0.126185 | 0.134080 | 0.124591 | 0.129064 | 0.129197 |
| pgcb | 0.532206 | 0.513242 | 0.510152 | 0.517162 | 0.537998 | 0.575577 |
| i94flow | 0.110239 | 0.109203 | 0.113475 | 0.111693 | 0.111558 | 0.112162 |
| ndvi | 0.107066 | 0.105051 | 0.115919 | 0.112741 | 0.112836 | 0.110966 |
| ijcnn1 | 0.064163 | 0.069808 | 0.055209 | 0.073474 | 0.067423 | 0.052105 |
| svmguide1 | 0.086651 | 0.086749 | 0.095008 | 0.092148 | 0.086347 | 0.091820 |
| nba | 0.621895 | 0.621832 | 0.619370 | 0.619626 | 0.619327 | 0.621487 |
| txhousing | 0.692332 | 0.693972 | 0.666294 | 0.791633 | 0.705201 | 0.769486 |
| clarklake | 0.663446 | 0.686365 | 0.646780 | 0.664169 | 0.669829 | 0.628652 |

### Several large effects and a near tie

On housing, LightGBM loses almost 0.10 to Flat. On excluding this source the mean advantage of Flat drops to 0.001703. On the power grid task, Jump outperforms Flat by about 0.019. On transit the comparison reverses by 0.023. The mean advantage over Jump is only 0.000785 with five wins. Dropping one source can reverse it.

On the million-row training split, LightGBM leads. Flat trails it by 0.000260 and Relay by 0.000120. The budget of 875.75 process seconds admits twelve trials for Flat and LightGBM, eleven for XGBoost and three for CatBoost. This supports a statement about feasibility at scale. The table gives no evidence that larger samples automatically favor the pair search.

### A reproducible example

The portable inspection model has 643 trees. On the synthetic object in the interactive report, 275 routes include a pair. The unadjusted probability is 42.26 percent and the adjustment lowers it to 41.49 percent. Six input fields give 64 hybrid inputs for each reference. Enumerating all of them checks the exported scores and contributions without the training libraries.

## The importance of the search policy

The first three columns use an equal number of configurations. Early stopping is active throughout. The last two use a single recorded clock at the original common cap. Each entry is mean test log loss.

| Method | First | Three | Twelve | Clock 1 | Clock 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 0.348455 | 0.348673 | 0.349323 | 0.349323 | 0.349323 |
| Jump | 0.351661 | 0.348184 | 0.350109 | 0.350109 | 0.350109 |
| CatBoost | 0.353878 | 0.345327 | 0.354251 | 0.347611 | 0.345327 |
| LightGBM | 0.352178 | 0.349320 | 0.359899 | 0.359899 | 0.359899 |
| XGBoost | 0.353392 | 0.351152 | 0.353389 | 0.353412 | 0.353412 |
| Relay | 0.358833 | 0.358112 | 0.356837 | 0.356837 | 0.356837 |

### The first trial is promising

Under the first settings alone, Flat has the lowest mean among the listed raw methods and wins seven comparisons with CatBoost and eight each with LightGBM and XGBoost. This includes no search across the twelve configurations. It still uses validation for stopping. One omission can reverse the first-trial advantage over CatBoost. This secondary result cannot replace the registered comparison.

At three trials CatBoost leads. At twelve it has a worse mean than Flat yet wins six tasks against it. Extra validation improvements can hurt test performance. Charging every method only for completed work leaves Flat at about 68 percent of the common budget on average. It exhausts the grid on eight tasks.

### Sensitivity to the clock

Changing recorded completion times by up to ten percent at the fixed cap keeps all three primary win counts unchanged. The mean loss difference with CatBoost remains between 0.001357 and 0.005793. Integrating the stepwise difference uniformly in CPU time from the slowest first completion to the cap, then averaging across tasks, gives 0.003489. It gives -0.010204 against LightGBM and -0.004460 against XGBoost.

These ranges hold the grid and the fitted trajectories fixed.

## Entry versus continuation

Across the eleven selected Flat ensembles, 7,575 of 59,865 internal nodes use pairs, including 892 diagonals. There are 1,489 first pairs, 21,887 internal nodes below a pair and 4,859 pair nodes with at least one internal child. The latter count includes later pairs.

| Variant | Log loss | Change | W | L |
| --- | ---: | ---: | ---: | ---: |
| before | 0.454728 | -0.105405 | 10 | 1 |
| through | 0.383629 | -0.034306 | 10 | 1 |
| skip | 0.379556 | -0.030233 | 7 | 4 |
| raw | 0.349323 | +0.000000 | 0 | 0 |
| common_raw | 0.349323 | +0.007513 | 5 | 6 |
| common_global | 0.357410 | -0.000574 | 5 | 6 |
| local | 0.356725 | +0.000111 | 5 | 4 |
| pooled | 0.356948 | -0.000111 | 6 | 4 |
| relay | 0.356837 | +0.000000 | 0 | 0 |

In the first four rows the change is raw minus the listed model, with wins and losses for raw. Before drops entry and tail. Through keeps entry but removes the tail. Skip keeps the tail and removes the entry jump. The remaining rows compare Relay minus the listed control with wins and losses for Relay. All eleven raw winners coincided under the Flat and Relay caps. Local and pooled are the expected depth controls. Ties count for neither side.

### What these controls say

Removing the continuation increases mean loss by 0.034306. The full model beats that truncation ten times. This says that the fitted trees use the branches. A separately trained Jump can recover much of the information using other splits.

Relay improves over ordinary calibration by 0.000574 on average. The local depth control has slightly lower mean loss than Relay. Neither the placement of the first pair nor recalibration as a whole has established a reliable predictive gain. On housing, Relay even learns a negative tail multiplier of about -0.15 and loses 0.077 to the original score.

## Accuracy and stability

Each source contributes 32 test examples and eight training references, identical across procedures. Use four equal reference weights initially. Size is the mean percentage of fields needed to collect 90 percent of absolute attribution mass, counting all fields at zero mass. Halves compares two pairs of initial references. Reserve compares the original four with four replacements. Signed also requires matching signs on the shared fields. These overlap columns average the percentage of three fields retained.

| Method | Size | Halves | Reserve | Signed | Fixed 5 | Fixed 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 51.5 | 68.1 | 74.6 | 68.2 | 74.4 | 58.5 |
| Jump | 51.0 | 68.3 | 72.7 | 66.5 | 74.1 | 55.7 |
| CatBoost | 53.5 | 65.0 | 73.4 | 66.4 | 73.6 | 58.0 |
| LightGBM | 50.0 | 70.1 | 74.6 | 68.7 | 76.7 | 60.2 |
| XGBoost | 52.6 | 69.3 | 71.1 | 63.9 | 77.0 | 57.7 |
| Relay | 52.6 | 67.0 | 73.1 | 66.0 | 71.3 | 56.0 |

### A stronger comparison

Fixed 5 and Fixed 10 give the percentage of examples where every allowed transfer of at most five or ten percent of total mass preserves the signed triple with nominal reference mean fixed. Each weight is capped at one quarter. We require separation above $10^{-10}$. Order within the triple is free.

Flat needed no more fields and at least as many stable triples as each rival to meet the descriptive explanation criterion. It satisfies both against CatBoost and XGBoost. LightGBM uses fewer fields and has more stable triples than Flat. This second criterion also fails overall.

The maximum discrepancy in reconstructing a raw score or reference logit is below $4.1\times10^{-14}$ for Flat and $3.8\times10^{-14}$ for Relay. For XGBoost it reaches $6.84\times10^{-6}$ compared with its native prediction. Numerical agreement addresses implementation accuracy. Humans did not judge these explanations and the games allow combinations of features that may be implausible.

## Two sources of instability at once

For Relay take the first eight of the 32 shuffled test examples per task. Original uses the four initial references. Preserve and free allow transfers up to ten percent, with and without the nominal mean constraint. Columns headed by objective increases count lists guaranteed stable at those levels of excess summed penalized validation loss.

| References | Queries | At 0.1 | At 1 | Contrasts | Solved |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 88 | 73 | 69 | 4944 | 1799 |
| preserve | 88 | 42 | 38 | 92688 | 12139 |
| free | 88 | 33 | 33 | 84048 | 6217 |

All 264 thresholds are finite. The largest numerical interval width is below $5\times10^{-9}$. No interval straddles either reporting threshold. Solved counts the constrained problems left after screening and early exits. We checked witnesses by recomputing the contributions at the perturbed coefficients. Neither threshold is a probability or a confidence level.

### Translating excess loss into label changes

This supplementary calculation uses Proposition 4. Each column counts the lists certified against any set of at most that many validation label changes followed by reoptimizing the correction. The routing, selected configuration and stopping round stay fixed. Transfer constraints are identical to the table above.

| References | Zero | One | Five | Ten | Fifty | Hundred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 88 | 78 | 52 | 40 | 15 | 7 |
| preserve | 51 | 47 | 39 | 30 | 9 | 7 |
| free | 39 | 37 | 29 | 18 | 6 | 6 |

Under the preserved nominal moment, 51 of 88 triples survive all allowed transfers at the optimum. Of those, 47 are also certified for one label change and 30 for ten. On the inspection sample the eight sufficient counts in this regime range from 6 to 406. Integer counts are easier to interpret within a task. They correspond to very different fractions of the validation sample across tasks.

## What to retain and what to test again

### A predictive conclusion

The primary result rules out a claim of winning this benchmark against all three libraries. The comparison with a freshly trained axis-only control is mixed, despite clear score dependence on the descendants of two-field gates. Removing those descendants from a fitted model and learning an axis-only ensemble answer different questions.

A useful follow-up would fix the first Flat configuration before collecting new sources and repeat the comparison against equally preselected library configurations. In parallel it should test a selection rule that demands evidence of validation improvement beyond estimation noise. The first-configuration result here is a hypothesis for that replication. Choosing a deployment policy by these test scores would reuse the panel.

### An explanation conclusion

The useful object for auditing a frozen path is a boundary. For example, a small numerical error in adding field contributions says little about whether one outsider could displace a selected field. The finite reduction gives an explicit failing correction and reference distribution, or a range of changes below which that event is excluded. On this panel moving the references can sharply reduce stability even when their nominal mean is unchanged.

### A limit of the evidence

Validation served both model selection and correction. A new calibration period could separate those effects. A larger study should include repeated grouped splits, categorical and missing inputs, separate inferential units and a user study of explanation accuracy. No result here establishes general superiority, a causal interpretation of the increments or publication priority.

## Relation to existing work

Two-field corners and diagonals already appear in Interaction Forests [1]. Maximal subtrees rooted at the first use of a variable and the effect of randomizing their routing have also been studied [2]. The entry boundary here is the first use of a predicate family. The routing remains intact while entry and continuation can receive different weights.

Hierarchical shrinkage rewrites parent-to-child differences using sample counts [3]. LOP allows affine changes on entire subtrees and can prune an ensemble [4]. The leaf formula on page 4 falls within affine subtree adjustment. The restriction here ties the slope and offsets across the first marked nodes of many trees, often at different depths. The offset uses two stored node scores. A claim of general novelty for rewriting leaves would be too broad.

A global logistic correction is an established comparison [5]. Relay can change the order of predictions. Lower log loss alone would not demonstrate better probability calibration. Likewise, a decomposition into rules can have multiple representations [6]. The three columns depend on the trained representation.

### Explanations and sensitivity

Input-reference values can be computed by summing path contributions [7]. We use their linearity to compare perturbed models in a fixed game. The reduction in this draft combines the finite transfer geometry with an objective profile over a shared correction. The result is a threshold for a specific perturbation set. It gives no coverage for arbitrary distribution shift or training a new tree.

The supplementary label conversion uses self-concordant analysis of logistic objectives [8]. Its target is especially narrow. Errors in validation labels could also change early stopping or model selection. Holding these decisions fixed makes the bound meaningful for auditing a frozen predictor that will undergo recalibration. A full retraining guarantee would require further analysis.

## References and supporting material

[1. Hornung and Boulesteix. Interaction Forests. Sections 3.2 and 3.3.](https://epub.ub.uni-muenchen.de/75432/1/TR.pdf#page=9)

[2. Ishwaran. Variable importance in binary regression trees and forests. Definition 2.](https://projecteuclid.org/journals/electronic-journal-of-statistics/volume-1/issue-none/Variable-importance-in-binary-regression-trees-and-forests/10.1214/07-EJS039.pdf#page=4)

[3. Agarwal et al. Hierarchical shrinkage. ICML 2022.](https://proceedings.mlr.press/v162/agarwal22b.html)

[4. Devos et al. Leaf-refinement with pruning. ICML 2025.](https://proceedings.mlr.press/v267/devos25a.html)

[5. Niculescu-Mizil and Caruana. Predicting good probabilities. ICML 2005.](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf#page=2)

[6. Lengerich et al. Purifying interaction effects. AISTATS 2020.](https://proceedings.mlr.press/v108/lengerich20a.html)

[7. Laberge and Pequignot. Input-reference Shapley values. Section 4.](https://arxiv.org/abs/2209.15123)

[8. Bach. Self-concordant analysis for logistic regression. 2010.](https://arxiv.org/abs/0910.4627)

[9. UK Department for Transport. Anonymised MOT tests and results.](https://ckan.publishing.service.gov.uk/dataset/anonymised_mot_test)

Contains public sector information licensed under the Open Government Licence v3.0. The archive supplies code for acquiring the underlying sources separately. It contains aggregate measurements, hashes, a fitted model and synthetic input examples.

### Reproducing the study

[Study 246. Local protocol, source notes, numerical derivations and reproduction.](https://github.com/AdamCage/BoostPaths/tree/v0.77.0/research/capped246)

[Measurements. Completion traces, decisions, prediction summaries and explanations.](https://github.com/AdamCage/BoostPaths/tree/v0.77.0/results/246)

[Python. Fitted model, calibration, transfer enumeration and objective solver.](https://github.com/AdamCage/BoostPaths/tree/v0.77.0/src/boostpaths/capped_paths)

[Release. Archive, checksums and two offline interactive reports.](https://github.com/AdamCage/BoostPaths/releases/tag/v0.77.0)
