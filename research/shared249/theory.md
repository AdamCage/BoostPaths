# SharedBoost. Shared Boolean tests in Newton trees and sensitivity to a common search budget

## The price of a shared interaction

Should every node at a depth use the same interaction? We compare one threshold, a common Boolean test and selective adoption. A second question is how much a comparison can change when all methods face one measured search budget.

### Findings on 22 held-out sources

We replicate the shared-axis control that emerged in study 248. With one fixed configuration it wins 13, 15 and 18 comparisons against CatBoost, LightGBM and XGBoost. Only the last contrast passes the prespecified adjustment. A common CPU limit reduces these counts to 11, 12 and 13. The full prespecified test fails. The axis model needs fewer fields for most attribution mass, but its leading signed fields can be less stable than a rival's.

A control that replaces an entire level by one two-input rule reaches the lowest average log loss, 0.49023. It improves on the axis model in 15 of 22 cases, with adjusted sign-test probability 0.669. Its comparisons to the libraries are exploratory. We give an exact rule for selecting parents, a timing sensitivity theorem and a reproducible counterexample to robust ranking.

### Scope

Binary classification on finite numerical inputs, including pre-encoded fields. All reported models were refitted and replayed. Two million-row synthetic tasks probe the splitting mechanism separately.

## Independent jumps at a shared threshold

At one boosting iteration let $f$ denote the current logit and $f_0$ the log odds at the training prevalence. Add a quadratic penalty toward this fixed initial prediction to each logistic loss. For $n$ training observations define

$$
\gamma=0.05/\sqrt{n},\quad p_i=\sigma(f_i),\quad g_i=y_i-p_i-\gamma(f_i-f_0),\quad h_i=p_i(1-p_i)+\gamma .
$$

Write $G,H$ for sums of $g,h$ over a parent and subscript $R$ for the right child. Give a split the column $u=1_R-s$ inside its parent and zero outside. The mass fraction $s=H_R/H$ centers that column in the curvature metric.

$$
\sum_i h_i u_i=0,\quad z=\sum_i g_i u_i=G_R-sG,\quad v=\sum_i h_i u_i^2=H_R(1-s).
$$

### Conditional optimization

The root constant and every split column of one fixed tree are mutually orthogonal in that metric. Disjoint supports give zero products. On a descendant support each ancestor is constant, and the descendant has zero weighted sum. This holds for Boolean tests too. With a separate ridge $\lambda$ per coefficient the negative quadratic approximation, multiplied by two and up to an additive constant, separates. Each split contributes

$$
\max_b\{2zb-(v+\lambda)b^2\}=Q=\frac{z^2}{v+\lambda},\qquad b^*=\frac{z}{v+\lambda}.
$$

Add the root coefficient $G/(H+\lambda)$ and the jumps $b^*u$ on a row's path, all scaled by the learning rate. Coefficients are optimized before scaling. The criterion ranks local quadratic approximations. It does not certify descent of the true loss or optimize future levels.

A parent may stop. Give unusable splits score zero. Find the axis test A maximizing the sum of scores over active parents. The shared estimator uses A wherever the branch is taken. Parents need not agree on the sign or size of the jump.

## One interaction, two sharing policies

Against A, enumerate a second numerical threshold B on another column. A nontrivial partition of four input cells has seven possible forms up to branch reversal. Two are single tests. Four isolate one corner and the last separates the diagonals by XOR. Reversal changes the signs of both the centered column and its coefficient, leaving predictions invariant.

Let $a_i$ be the score of A in parent $i$ and $q_i(P)$ that of the proposed pair rule P. The common policy purchases one pair at cost $F$ for the whole level if the following quantity is positive for the best offer.

$$
C(P)=\sum_i(q_i(P)-a_i)-F,\qquad F=2\log(5\max(1,d-1)).
$$

Here $d$ counts encoded columns. Stopping is still allowed. Losing the ability to keep A in other parents can outweigh one large gain.

### Proposition 1. Optimal subset for a fixed offer

For the selective policy, a parent retaining A contributes $a_i$. A parent using P contributes $q_i(P)-\tau$. The opening fee is charged once. Relative to the axis solution, the optimum over purchase and adoption is

$$
\max\left(0,\ \max_P\left[\sum_i (q_i(P)-a_i-\tau)_+-F\right]\right).
$$

Proof. Conditional on purchase and P, compare the two contributions separately for each parent. Include every strictly positive difference. If this leaves no adopters, the fee cannot improve the axis score. Maximization over P and the outside option proves the expression. At equality retain A. The implementation uses a small numerical tolerance for score comparisons.

For $\tau=2$ this selects a subset with one pass per offer. The formula requires independent jumps. Coupling their coefficients as in study 248 would invalidate the separable comparison. Both policies fix A first. Neither searches over all pairs of arbitrary thresholds.

For example, consider three parent gains over A of 9, 4 and -8. With an illustrative fee of 6, common rejects the offer because its net gain is -1. Selective retains A in the third parent, pays 2 twice, and accepts a net gain of 3.

## A balanced XOR can escape the anchor

Take two independent fair bits and a positive strength depending on a third independent bit. Set the logit to the strength times the signed parity of the first two bits. Every individual bit has zero population association with the response. Symmetry of the logistic link around zero makes the marginal success probability one half.

If the axis tie is resolved in favor of a fourth independent bit, any two-input test involving that anchor also has zero signal. The pure parity rule has strictly positive score. After this split both children can use the third bit, with opposite jump directions. A single shared condition at the second level can therefore recover both magnitudes.

### Root search

The scout policy augments selective at the root of each tree. For each variable column choose a threshold minimizing the absolute child count difference. Keep up to 64 of the most balanced columns and test all pairwise XORs in this subset. The charge uses $w=\min(d,64)$, even if some columns lack variation.

$$
F_{\rm root}=2\log\left(\max\left(5\max(1,d-1),w(w-1)/2\right)\right)+\tau .
$$

The direct score must beat both the axis and the anchored offer after charges. This screen can miss unbalanced parity or omit the two relevant features. All prices are heuristic. They omit the effective multiplicity of the thresholds.

### Computational cost

For $m$ active parents, $b$ bins and $d$ columns, accumulate level scores while streaming one parent histogram at a time. Split-search storage is $O(db+m)$, plus $O(w^2)$ for root intersections. A level takes $O(nd+mdb)$ operations, with a second scan and larger constants for pairs. The root adds up to $O(nw^2+d\log d)$ work. The encoded matrix, row buffers and dense tree slots are separate. No observation-by-observation kernel matrix is formed.

## What was fixed before testing

Study 248 suggested the shared-axis estimator after inspection. Study 249 makes this a prospective choice on different sources. The streaming implementation reproduced all 54 old validation curves, retained structures and validation and test logit hashes. This is a replication of an estimator with a new implementation. The three Boolean policies are controls in the new design.

### Search order

The first configuration uses depth 8, rate 0.05, ridge 6, at most 128 bins and a minimum of eight rows per child. A child must also have positive numerical curvature. For the other five SharedBoost configurations, the triples of depth, rate and ridge are

$$
(8,.09,2),\quad (6,.12,2),\quad (4,.07,6),\quad (6,.07,3),\quad (3,.10,1).
$$

CatBoost, LightGBM and XGBoost follow six library-specific proposals frozen with the design. First settings use the same rate and numerical regularization parameter in their own conventions. LightGBM uses 63 leaves. These controls do not match capacity. Every real-data trajectory has a cap of 1,536 rounds and patience 50. Keep the first strict validation minimum. Each prefix returns the completed candidate with smallest validation loss, ties going to the earlier candidate. There is no refit on the union of training and validation rows.

### Audit trail

The first local record fixes code, array hashes, proposal order and evaluation criteria. Two passes in different orders must agree on validation trajectories and logit hashes. The second record fixes every selected prefix and the pairs reachable under timing perturbations. Each distinct incumbent is refitted from scratch and checked before its test inputs are loaded for evaluation. An additional replay checks the numerical outputs excluding timing. There were 1,914 validation paths and 1,012 distinct incumbent fits in 594 jobs on the panel. These records have no independent timestamp.

## When can two search lengths coexist?

For each method $m$ let $c_{mk}$ be its nondecreasing cumulative cost through candidate $k$. Use the larger of two cumulative measurements. A factor $\alpha_m\in[1-e,1+e]$ scales that method's whole sequence on one split, with $0\leq e<1$. The common cap is recomputed as $B=\max_m \alpha_m c_{m2}$. The last affordable prefix includes all candidates tying at B.

### Proposition 2. A sharp radius

Specify a length $k_m\geq2$ for each method in a subset S. A tied successor makes that length impossible. A method can set the cap only if unconstrained or its requested cost equals its second cost. Let T contain these possible setters. Empty T means infeasibility. Denote by J the smallest next cost among constrained nonterminal prefixes, or infinity if none.

$$
A=\max\left(\max_m c_{m2},\max_{m\in S} c_{m k_m}\right),\quad D=\max_{m\in T}c_{m2},\quad U=\min(D,J).
$$

A feasible cap must satisfy the following three inequalities.

$$
(1-e)A\leq B,\qquad B\leq(1+e)D,\qquad B<(1+e)J .
$$

They suffice. Choose the lower endpoint for B. A setter attaining D can reach it because $D\leq A$. Another constrained method can keep its requested cost at or below B while pushing its strictly larger successor above B. Indeed the lower scale fits the requested cost and the upper scale excludes the successor. For positive B the factor bound $B/c_{m,k_m+1}$ for excluding a successor lies strictly below the upper affordability bound $B/c_{m k_m}$ whenever the requested cost is positive. A zero requested cost imposes no upper bound. A constrained setter with a strictly larger successor excludes it automatically. All unconstrained nonsetters may use the lower scale.

If A vanishes, all second costs and requested costs are zero. Any successor still under consideration is positive because ties were removed. The zero cap works without perturbation. If $A>0$ and $U=0$, no perturbation below one works. Otherwise solving the inequalities gives

$$
e_*=\frac{A-U}{A+U},\qquad \text{the endpoint is included exactly when } U<J .
$$

For a concrete closed endpoint, take second costs 4 and 6, with third costs 8 and 9. Request three and two trials respectively. The second method alone can fund the cap. The first can just afford three at error 1/7. In contrast, shrinking an affordable prefix requires strict exclusion of the next trial.

## Panel and unit of inference

The 22 sources give 22 test blocks with 192,858 test rows in total. Three internal splits per source reuse its test block. The three panels contain 822,307, 823,942 and 822,534 training, validation and test rows combined. Fourteen outer partitions use time or order, six use groups or supplied tests and two use stratified random splits after deduplication. No complete numerical profile crosses roles at binary32 precision.

### What these tasks measure

Tasks include classification of a recorded state, retrospective reconstruction and forward prediction. Eight sequential tasks update lagged inputs using facts observed earlier in the test interval. The predictor stays fixed. This is a sequence of predictions with updated information. A single forecast origin for the entire horizon would be a different task.

Several definitions condition on future record availability or clean outcomes. Historical versions of some recorded fields are unavailable. Similar entities and adjacent sensor states can recur. In gasstim, 53,269 test rows cover only 24 inductions. In gestrest one storyteller supplies the test block. In weeksale the test spans six weeks. Test rows offer no defensible count of independent replications.

### Analysis

Compute log loss on raw logits without clipping, average within each split, then across splits and finally across sources with equal weights. One vote follows each source average. Differences below $-10^{-12}$ are wins and magnitudes up to $10^{-12}$ are ties. We report two-sided exact sign tests dropping ties, then Holm adjustment within each prespecified family. The sign model assumes independent fair signs under the null. Deliberate sampling and possible shared events limit that interpretation.

The source notes identify each target, available inputs, construction choices, checksums and exclusions. A proposed motor racing task was removed before fitting because earlier study 182 already covered overlapping outcomes.

## Primary comparisons on new sources

The first configuration and the common CPU cap each have three prespecified comparisons. The sign is SharedBoost minus the library. A negative mean favors SharedBoost. W, T and L count sources. Each row gives the within-family adjusted sign-test probability.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.001382 | -0.000539 | 13 | 0 | 9 | 0.52347 |
| LightGBM | first | -0.014738 | -0.001938 | 15 | 0 | 7 | 0.26760 |
| XGBoost | first | -0.020204 | -0.004352 | 18 | 0 | 4 | 0.01303 |
| CatBoost | cpu | +0.000497 | -0.000143 | 11 | 0 | 11 | 1.00000 |
| LightGBM | cpu | -0.006522 | -0.000153 | 12 | 0 | 10 | 1.00000 |
| XGBoost | cpu | -0.007454 | -0.000229 | 13 | 0 | 9 | 1.00000 |

### What replicates

A single configuration meets both descriptive quality requirements, lower mean loss and a strict majority of wins, against each library. Only the XGBoost contrast survives adjustment. Its probability is 0.02606 when correcting over all six primary comparisons. The other five do not pass either joint assessment. The full statistical criterion requires success against every rival under both regimes.

Under the CPU cap, the median against CatBoost is slightly negative, yet 11 wins in 22 and a positive mean fail both descriptive requirements. There is no statistically supported advantage against any rival at that cap.

### Variation across splits

With one configuration, the three mean differences from CatBoost are -0.00526, +0.00425 and -0.00314. Under the cap they are -0.00482, +0.01864 and -0.01233. In the middle split the CPU comparison wins on 14 sources and still has the largest positive mean. A win count discards the size of occasional large losses.

Both original timing passes separately produce the same selected models for all 264 method and split combinations. This empirical agreement is compatible with a change under other admissible clocks.

## Where the averages come from

One fixed configuration per method. Shared gives absolute log loss. The remaining columns subtract each comparator from SharedBoost, including the Boolean control common.

| Source | Shared | v Cat | v Light | v XGB | v common |
| --- | ---: | ---: | ---: | ---: | ---: |
| ansett | 0.67226 | -0.00747 | -0.01050 | -0.01124 | +0.00297 |
| arabiczero | 0.09053 | -0.00484 | -0.02734 | -0.02195 | -0.00293 |
| atprank | 0.59358 | -0.00130 | -0.00392 | -0.00561 | -0.00045 |
| basketweek | 0.55485 | -0.00031 | -0.00061 | -0.00191 | -0.00022 |
| cargodelay | 0.57245 | -0.00443 | +0.00559 | -0.00574 | +0.00244 |
| chartup | 0.59877 | +0.00054 | +0.00128 | +0.00025 | +0.00341 |
| cycleway | 0.49591 | -0.00004 | -0.00251 | -0.00844 | +0.00177 |
| deload | 0.65454 | +0.00154 | -0.00604 | -0.00723 | +0.00014 |
| forecastus | 0.68366 | +0.00417 | +0.00356 | +0.00285 | +0.00696 |
| fuelcut | 0.79173 | -0.00903 | -0.02481 | -0.01291 | +0.00290 |
| gasstim | 0.73336 | -0.01367 | +0.03309 | +0.01592 | -0.02016 |
| gestrest | 0.59440 | +0.03979 | +0.02925 | +0.06593 | +0.00186 |
| nhlhome | 0.68786 | -0.00097 | -0.00064 | -0.00048 | -0.00007 |
| olistlate | 0.23639 | -0.00077 | +0.00022 | -0.00005 | +0.00074 |
| penupper | 0.42411 | +0.00092 | -0.01138 | -0.01313 | -0.00141 |
| scitos | 0.31204 | -0.00450 | -0.00310 | -0.01019 | +0.00603 |
| stadium | 0.03473 | +0.00048 | -0.00218 | -0.00294 | +0.00008 |
| steamos | 0.43443 | +0.00100 | -0.00170 | -0.00110 | -0.00001 |
| tranlake | 0.67146 | -0.02471 | +0.00924 | -0.00310 | +0.00630 |
| valve | 0.53796 | +0.04303 | -0.03004 | -0.11680 | +0.02560 |
| weeksale | 0.24812 | +0.00437 | -0.00138 | -0.00249 | +0.00036 |
| windmake | 0.22365 | -0.05420 | -0.28031 | -0.30414 | +0.02547 |

On windmake the gap to LightGBM is larger than a quarter of a natural log unit. The gap to CatBoost has the opposite sign on valve and gestrest. Very small differences count equally as votes. The displayed values are rounded after the comparisons.

## Single-configuration cost and influence

The first four methods enter the main comparison. Other rows are controls. CPU is mean process time in seconds for the first candidate after warm-up. Trees refers to the retained ensemble. Higher AUC is favorable, as are lower Brier score and log loss.

| Method | Log loss | AUC | Brier | Trees | CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| SharedBoost | 0.493036 | 0.743459 | 0.167758 | 207.6 | 0.953 |
| CatBoost | 0.494418 | 0.744382 | 0.167826 | 129.2 | 3.463 |
| LightGBM | 0.507774 | 0.739641 | 0.172371 | 127.3 | 0.361 |
| XGBoost | 0.513240 | 0.737145 | 0.173344 | 118.4 | 0.512 |
| common | 0.490227 | 0.744348 | 0.166848 | 183.8 | 1.828 |
| selective | 0.492609 | 0.746901 | 0.167568 | 179.3 | 1.828 |
| scout | 0.492578 | 0.747054 | 0.167551 | 179.4 | 2.148 |
| untethered | 0.493639 | 0.743846 | 0.167554 | 186.2 | 0.852 |
| joint | 0.504751 | 0.744462 | 0.171428 | 262.3 | 0.927 |

SharedBoost wins on mean log loss within the main group, but CatBoost has higher mean AUC. The interaction policies cost roughly twice as much as the axis model. Both LightGBM and XGBoost are faster than that model. On the first configuration the mean cost of scoring one test block is 0.049 seconds for SharedBoost and 0.004 for CatBoost. Windows process timers can report zero on short operations.

### Influence of individual sources

Each range takes the minimum and maximum mean difference after dropping any one or any two sources. These are sensitivity calculations on this panel.

| Rival | Rule | Low 1 | High 1 | Low 2 | High 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.003496 | +0.001133 | -0.005660 | +0.002426 |
| LightGBM | first | -0.017016 | -0.002092 | -0.019329 | -0.000694 |
| XGBoost | first | -0.024305 | -0.006683 | -0.026317 | -0.001177 |
| CatBoost | cpu | -0.005150 | +0.006263 | -0.007193 | +0.007184 |
| LightGBM | cpu | -0.008274 | -0.003470 | -0.009114 | -0.000548 |
| XGBoost | cpu | -0.010933 | +0.000019 | -0.012325 | +0.001470 |

Under one setting the direction against LightGBM and XGBoost survives any two removals. Against CatBoost even one removal can reverse it. Under the common cap only the LightGBM direction survives every pair of deletions.

## A common limit and equal search sizes

Training, validation, retention of the selected prefix and recovery of validation logits are timed together. Common preparation, external predictions, explanations and hash checks are excluded. We measure process time with one thread per fit and multiple independent fits in parallel. Each split sets its own limit at the largest two-candidate cumulative cost across methods. All trajectories run to completion for the audit.

| Method | Trials | All six | Sets cap | Changes | Spent | Unused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SharedBoost | 5.36 | 48 | 0 | 0 | 2.634 | 3.012 |
| CatBoost | 2.00 | 0 | 66 | 0 | 5.646 | 0.000 |
| LightGBM | 6.00 | 66 | 0 | 0 | 1.550 | 4.095 |
| XGBoost | 5.98 | 65 | 0 | 0 | 2.136 | 3.509 |

Trials is the mean number of affordable configurations. The next three columns count splits with the full grid affordable, a binding second cost and different winners under the two individual clocks, respectively. Spent and unused are mean seconds. CatBoost sets all 66 caps. The six-slot ceiling leaves much of the allowance unused elsewhere.

### Mean log loss by search policy

| Method | First | CPU | Three | Six |
| --- | ---: | ---: | ---: | ---: |
| SharedBoost | 0.493036 | 0.498894 | 0.494953 | 0.499756 |
| CatBoost | 0.494418 | 0.498397 | 0.497333 | 0.505366 |
| LightGBM | 0.507774 | 0.505417 | 0.508480 | 0.505417 |
| XGBoost | 0.513240 | 0.506349 | 0.525349 | 0.506349 |

The column CPU uses the common limit. Three and Six give equal candidate counts. A larger search can hurt test loss despite better validation scores. The secondary family compares all six equal-count contrasts jointly.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | three | -0.002380 | -0.000025 | 11 | 0 | 11 | 1.00000 |
| LightGBM | three | -0.013527 | -0.001021 | 16 | 0 | 6 | 0.26239 |
| XGBoost | three | -0.030396 | -0.003921 | 19 | 0 | 3 | 0.00513 |
| CatBoost | full | -0.005610 | -0.000032 | 11 | 0 | 11 | 1.00000 |
| LightGBM | full | -0.005661 | -0.000153 | 13 | 0 | 9 | 1.00000 |
| XGBoost | full | -0.006593 | -0.000229 | 13 | 0 | 9 | 1.00000 |

Only the three-attempt XGBoost contrast passes its family adjustment. Changing the comparison from a single configuration to a longer search changes which models are deployed.

## Sensitivity to the clocks

For each rival enumerate all pairs of prefix lengths and apply Proposition 2 to the four methods. Map each reachable pair to its validation incumbents. For each split the lowest and highest test differences among reachable pairs are attainable. Independence of the allowed scale factors across splits and sources makes their sums sharp for one contrast at a time. Minimizing each source difference also maximizes the number of wins. Different rivals may require incompatible choices.

| Rival | Error % | Low | High | Min wins | Max wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 5 | +0.000486 | +0.000505 | 11 | 11 |
| CatBoost | 10 | -0.001868 | +0.002371 | 11 | 12 |
| CatBoost | 25 | -0.002045 | +0.002628 | 11 | 14 |
| LightGBM | 5 | -0.006533 | -0.006514 | 12 | 12 |
| LightGBM | 10 | -0.008888 | -0.004632 | 12 | 12 |
| LightGBM | 25 | -0.009760 | -0.004376 | 12 | 15 |
| XGBoost | 5 | -0.007465 | -0.007446 | 13 | 13 |
| XGBoost | 10 | -0.009820 | -0.005581 | 11 | 13 |
| XGBoost | 25 | -0.012129 | -0.003757 | 10 | 13 |

### Interpreting the bounds

Each error is the largest permitted percentage change in either direction for a whole method on a split. The cap moves with the scaled clocks. These ranges condition on the recorded validation curves and test predictions. They describe the effect of this perturbation model, without an estimate of the probability of such changes.

The first radius at which either the negative-mean indicator or strict majority can change against CatBoost has infimum $33/515$, excluded for both. For LightGBM the respective infima are $149/399$ and $31/89$, both excluded. For XGBoost the mean threshold $11/21$ is excluded, while a majority can be lost exactly at $69/773$.

We order events by exact rational edge and process closed events before open events at the same value. Test losses enter as their archived binary64 rational values. The exported profile rounds for presentation. Loss bounds at 10 percent leave the direction open against CatBoost but preserve it against both other libraries.

## A reversal traced to one split

The middle internal split of gasstim is a concrete witness. CatBoost sets the original budget at 4.28125 seconds. The first three SharedBoost proposals cost 2.8125 seconds together, and the fourth raises that total to 3.765625. The fourth improves validation loss from 0.61390 to 0.53442, while increasing test loss from 0.71231 to 0.86732.

### A strict inequality matters

Scale only CatBoost down and SharedBoost up on this split. The fourth candidate is excluded when

$$
(1+e)\,3.765625>(1-e)\,4.28125,\qquad e>33/515 .
$$

At equality it still fits. Immediately beyond the boundary the first three remain affordable and their validation winner is the first. CatBoost still funds the cap and retains its own first configuration from two. All other splits can stay unchanged.

The SharedBoost test loss reduction on this one split is 0.1550135. Dividing by 66 reduces the panel difference by about 0.002349, enough to move +0.000497 to roughly -0.001851. The gasstim source changes from a loss to a win. This is a feasible witness. Other clocks can attain even lower means at ten percent.

### Why validation alone does not settle it

A later validation winner can perform worse under shift. Scaling its cost against a fixed cap misses the effect of the rival's changing clock.

The example explains a transition after evaluation. The published result retains the fourth proposal.

## Which component helped?

Each contrast below subtracts the named control from the shared-axis estimator under the first configuration. Positive values favor the control. The five hypotheses form one family. No adjusted sign test rejects at 0.05.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| common | first | +0.002809 | +0.001258 | 7 | 0 | 15 | 0.66900 |
| selective | first | +0.000427 | +0.000130 | 8 | 0 | 14 | 1.00000 |
| scout | first | +0.000458 | +0.000130 | 8 | 0 | 14 | 1.00000 |
| untethered | first | -0.000603 | +0.000005 | 9 | 0 | 13 | 1.00000 |
| joint | first | -0.011715 | -0.000385 | 14 | 0 | 8 | 1.00000 |

### Structure versus coefficient shrinkage

The common policy outperforms the axis model on 15 sources. Its mean advantage remains between 0.000536 and 0.004244 after deleting any two. With the larger class of selective assignments the gain shrinks to 0.000427. A more permissive training objective does not imply a better test model. The prices and the conditional candidate set also change the search.

The scout policy changes average source losses relative to selective only on arabiczero and forecastus at the voting tolerance. This near equivalence coexists with a large mechanistic difference on constructed parity data.

### Two other controls

Untethered sets the penalty toward the initial logit to zero. It wins on 13 sources yet has higher mean log loss. The small negative mean difference for the anchored estimator is sensitive to individual sources. No universal improvement from the penalty is established.

Joint is the primary PooledBoost model of study 248. It permits local alternatives and couples common signed jumps. Its average loss is larger here. This changes several components together and cannot isolate a single penalty.

## Interaction depth and reuse

The following counts are summed over retained trees of the first configuration across all 66 fits per method. Nodes counts actual splits. Below counts pair splits with at least one further internal child. Mixed counts levels that contain both axis and pair splits. Direct counts winning root searches independent of A. The last two counters do not apply to the older joint implementation.

| Variant | Nodes | Pairs | XOR | Below | Mixed | Direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 697199 | 0 | 0 | 0 | 0 | 0 |
| common | 693033 | 222674 | 114330 | 120686 | 0 | 0 |
| selective | 649545 | 27461 | 8720 | 21436 | 11966 | 0 |
| scout | 648452 | 27715 | 8794 | 21625 | 12086 | 22 |
| untethered | 567969 | 0 | 0 | 0 | 0 | 0 |
| joint | 196587 | 10849 | 1099 | 9419 | - | - |

### Reuse on real sources

The common policy uses a pair on 18,112 levels. More than one parent adopts it on 15,227 of these. Over half the 222,674 pair splits have further branches. Of 15,118 selective levels with interactions, 11,966 also retain an axis split elsewhere. In scout, 22 of 272 retained XOR roots come from the independent search.

These counts weight a long tree ensemble more heavily. They measure deployed behavior, without assigning causal credit for a performance difference. A corner or diagonal rule can also behave like an axis test on restricted support.

### A check independent of the search code

On small fixtures we enumerate axis tests, every anchored Boolean offer and all assignment subsets, then reconstruct child membership, path increments and the deployed logits. A separate balanced-bit fixture has no greedy first step for the anchored procedure. Scout splits on parity and continues in both children. Exhaustive coalition values reproduce the grouped contributions even with two columns assigned to one field.

The interactive four-parent example also permits independent adjustment of the opening and per-parent prices. Its 768 synthetic rows are separate from all scored datasets.

## Exact contributions for original fields

A Boolean node can depend on two fields, or on two columns of the same field. We use a reference game on the logit. For a test row x, reference r and coalition S of original fields, define $v_r(S)=f(x_S,r_{-S})$. All columns encoding a field switch together. For $p$ fields, the contribution of field j is

$$
\phi_j(r)=\sum_{S\subseteq [p]\setminus\{j\}}\frac{v_r(S\cup\{j\})-v_r(S)}{p\binom{p-1}{|S|}} .
$$

### Why a pair can be explained exactly

For a path to a leaf, each field has one Boolean membership variable. Enumerate the consistent assignments for the inputs to each gate. A variable already encountered retains its value when reused. Discard inconsistent branches. A completed assignment specifies necessary present and absent fields, leaving all others free. The disjoint assignment indicators, each multiplied by the leaf value, sum to the game.

If a term requires $a$ fields present and $b$ absent, a required present field contributes its coefficient times the following probability under a uniformly random arrival order. The second expression applies to a required absent field when $b>0$.

$$
\frac{(a-1)!\,b!}{(a+b)!}\quad(a>0),\qquad -\frac{a!\,(b-1)!}{(a+b)!}\quad(b>0).
$$

All other fields contribute zero. This follows by placing the pivot after the necessary present fields other than itself and before the necessary absent fields other than itself. Linearity gives the total over paths, trees and reference rows. The intercept enters the base only.

### Example of a mixed interaction

For the term that pays one when field A is present and B absent, A contributes one half and B minus one half. Both the empty coalition and the full coalition receive zero. Replacing the pair by an invented single feature would lose the cancellation between the two original fields.

An exact game can still involve unrealistic combinations of correlated fields. These contributions describe the fitted model under a stated replacement operation. No causal effect or human understanding follows from additivity.

## Concentration and stability

For the same 32 test queries per split, average games over four training references. Size is the smallest percentage of fields covering 90 percent of absolute attribution mass, counting every field at zero mass. Signed measures overlap with matching signs among three leading fields after full replacement by four reserves.

| Method | Rule | Size | Signed | Fixed 5 | Fixed 10 | Free 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SharedBoost | first | 51.32 | 62.77 | 69.93 | 50.85 | 33.95 |
| CatBoost | first | 56.21 | 58.44 | 70.60 | 49.43 | 30.07 |
| LightGBM | first | 52.64 | 58.16 | 72.06 | 50.90 | 30.49 |
| XGBoost | first | 53.79 | 58.21 | 72.11 | 51.33 | 32.81 |
| common | first | 53.15 | 61.03 | 73.34 | 53.03 | 34.09 |
| selective | first | 53.38 | 62.04 | 73.30 | 53.22 | 33.00 |
| scout | first | 53.50 | 62.04 | 72.96 | 52.84 | 32.67 |
| untethered | first | 50.90 | 63.30 | 71.69 | 53.31 | 34.85 |
| joint | first | 52.82 | 63.08 | 75.57 | 55.54 | 33.24 |
| SharedBoost | cpu | 50.22 | 62.94 | 69.98 | 53.65 | 36.51 |
| CatBoost | cpu | 56.69 | 58.30 | 70.50 | 48.91 | 29.97 |
| LightGBM | cpu | 51.28 | 62.09 | 74.24 | 56.72 | 35.89 |
| XGBoost | cpu | 52.86 | 62.14 | 74.57 | 53.60 | 32.53 |

### Local changes of reference weights

Weights sum to one, each bounded between zero and one quarter. Move up to 5 or 10 percent of total mass to the reserves. Fixed also preserves the original mean reference logit for that model. Free drops this condition. The last three columns give percentages retaining the signed top-three set under every allowed change. No internal order is required. Each selected signed contribution must exceed every outsider's absolute value by more than $10^{-10}$. These linear comparisons can be checked at vertices.

The axis model has smaller Size than every library in both regimes. Fixed 10 falls short against LightGBM in both, and against XGBoost on first. Free 10 exceeds every library in both regimes. The model-specific fixed sets need not coincide. The maximum measured logit reconstruction discrepancy for common is below $4.6\cdot10^{-14}$. XGBoost uses a looser tolerance for its numerical representation.

## Two million-row mechanism tests

Each law uses one million training observations, 100,000 validation rows and 100,000 test rows. Six methods use one initial proposal capped at 64 steps. Columns are independent uniform draws on $[-1,1]$. Responses follow Bernoulli logistic laws. With zero-based indices the two logits are

$$
2x_0+1.5x_1-0.8x_2+1.1\sin(3x_3)+x_4^2-0.35,
$$

$$
(2I-1)(2+0.9\,\mathrm{sign}(x_6)),\qquad I=1\{(x_{11}>0)\oplus(x_{14}>0)\}.
$$

| Method | Law | Log loss | AUC | Brier | Steps | CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SharedBoost | smooth | 0.501128 | 0.837586 | 0.165223 | 64 | 38.14 |
| CatBoost | smooth | 0.495809 | 0.839635 | 0.163781 | 64 | 24.00 |
| LightGBM | smooth | 0.498220 | 0.838741 | 0.164236 | 64 | 13.42 |
| XGBoost | smooth | 0.496368 | 0.839362 | 0.163786 | 64 | 15.34 |
| selective | smooth | 0.496228 | 0.839747 | 0.163628 | 64 | 82.45 |
| scout | smooth | 0.496228 | 0.839747 | 0.163628 | 64 | 88.16 |
| SharedBoost | parity | 0.399710 | 0.896656 | 0.121985 | 64 | 36.59 |
| CatBoost | parity | 0.393863 | 0.896341 | 0.121147 | 64 | 23.28 |
| LightGBM | parity | 0.529951 | 0.893897 | 0.171245 | 64 | 5.33 |
| XGBoost | parity | 0.431850 | 0.896132 | 0.131713 | 64 | 10.50 |
| selective | parity | 0.391172 | 0.897298 | 0.120313 | 64 | 48.02 |
| scout | parity | 0.388291 | 0.897007 | 0.119874 | 64 | 55.12 |

### A targeted mechanism, with a price

Scout recovers columns 11 and 14 in its first parity root using mask 6. The axis and selective policies start on column 2. Scout gives the lowest parity loss. CatBoost gives the lowest smooth loss and takes less CPU time on both. The common policy was outside this registered synthetic comparison.

The 16 columns share one random design across the two laws, including the independent uniform draws used to generate binary responses. No hyperparameters are tuned beyond stopping on the validation rows. CPU times in seconds are for the initial fit.

One seed per law and an identical replay establish repeatability for these inputs. They provide no sample of million-row real-world sources. Neither task contributes a vote.

## A candidate for the next replication

The table below is exploratory. For each of three interaction variants, subtract the library under the first proposal. High 2 is the largest remaining mean after any two source deletions. The final two columns are differences in percentage points. Smaller Size and larger Fixed 10 are preferable.

| Variant | Rival | Mean | Wins | High 2 | Size | Fixed 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| common | CatBoost | -0.004190 | 14 | +0.000924 | -3.058 | +3.598 |
| common | LightGBM | -0.017547 | 18 | -0.001230 | +0.509 | +2.131 |
| common | XGBoost | -0.023012 | 20 | -0.001713 | -0.645 | +1.705 |
| selective | CatBoost | -0.001809 | 14 | +0.002257 | -2.821 | +3.788 |
| selective | LightGBM | -0.015165 | 17 | -0.000217 | +0.745 | +2.320 |
| selective | XGBoost | -0.020631 | 20 | -0.000700 | -0.408 | +1.894 |
| scout | CatBoost | -0.001840 | 14 | +0.002223 | -2.706 | +3.409 |
| scout | LightGBM | -0.015196 | 17 | -0.000250 | +0.861 | +1.941 |
| scout | XGBoost | -0.020662 | 20 | -0.000733 | -0.292 | +1.515 |

### What warrants replication

The strongest mean loss belongs to common. Against CatBoost the mean difference is -0.00419 with 14 wins. Deleting two favorable sources can change the sign. Both other mean advantages survive every pair of deletions. The signed top-three stability criterion improves against all three libraries but the field fraction exceeds LightGBM by 0.509 percentage points. Calling this full interpretability parity would overlook that loss.

Common was a named control. Its promotion to a candidate is an inference from this panel. There is no six-configuration or matched-CPU result for it here. A fresh comparison should freeze this rule, measure whether its extra pass is worthwhile, and include a tuned interaction-forest baseline.

### Limits of the claims

The study covers one small set of ordered configurations and binary finite-input tasks. Native categorical processing, missing-value mechanisms, regression and multiclass targets need separate tests. The strongest statistical evidence concerns XGBoost under specific settings. The broad superiority objective remains unresolved.

## Precedents and reproducibility

### Prior work

The split vocabulary is already present in Interaction Forests. Symmetric thresholds, subset sharing, orthogonal stumps and reference-based attributions have distinct precedents. The narrower questions here concern a shared interaction with a common axis fallback, and joint feasibility when a noisy clock also sets the comparison budget.

[Hornung and Boulesteix. Interaction Forests, split diagrams.](https://www.en.ibe.med.uni-muenchen.de/mitarbeiter/mitarbeiter/hornung/vortraege/hornung_roes2021.pdf#page=4)

[Prokhorenkova et al. CatBoost, tree construction.](https://arxiv.org/pdf/1706.09516#page=6)

[Torralba, Murphy and Freeman. Sharing features across classes.](https://www.cs.ubc.ca/~murphyk/Papers/jointBoostPami07.pdf#page=5)

[Agarwal et al. Hierarchical shrinkage and orthogonal stumps.](https://proceedings.mlr.press/v162/agarwal22b/agarwal22b.pdf#page=4)

[Lundberg, Erion and Lee. Consistent feature attribution for trees.](https://arxiv.org/abs/1802.03888)

[Covert, Lundberg and Lee. Explaining by removing.](https://jmlr.org/papers/v22/20-1316.html)

[Dolan and Moré. Performance profiles.](https://arxiv.org/abs/cs/0102001)

[Tušar, Hansen and Brockhoff. Anytime benchmarking.](https://dis.ijs.si/tea/Publications/Tusar17Anytime.pdf)

[Bischl et al. Hyperparameter optimization.](https://doi.org/10.1002/widm.1484)

### Audit materials

The release contains the implementation, two local decision records, validation curves, test summaries, 15 computed tables and two offline interactive pages. The standard-library verifier checks the archived results and all numerical tables in both reports. Refitting requires separate access to the data. Source cards record provenance and restrictions.

[Study 249. Replication instructions and data preparation.](https://github.com/AdamCage/BoostPaths/blob/v0.80.0/research/shared249/reproduce.md)

[Study 249. Software, ledgers and reports.](https://github.com/AdamCage/BoostPaths/releases/tag/v0.80.0)
