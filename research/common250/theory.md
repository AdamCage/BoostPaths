# TemplateBoost. Exact penalty paths for local edits to a shared Boolean split

## When does a local change pay?

A tree level can share two thresholds without requiring every node to combine them the same way. We charge for changing cells of a shared truth table, derive an exact path over all edit prices, and compare the resulting trees with a more restrictive rule.

### What survived replication

On 25 new sources, a single configuration of the common rule wins 15, 17 and 18 comparisons against CatBoost, LightGBM and XGBoost. Its mean log loss advantage survives deletion of any two sources against each rival. None of the three sign tests passes the prespecified Holm correction. With a common CPU limit XGBoost has lower mean loss. The explanation requirements also fail under that policy.

At price two the new TemplateBoost rule makes 13,059 local changes. Its first configuration beats each library on average, yet trails the unchanged common rule. The lowest mean loss among the fixed configurations comes from a control that excludes XOR. This observation is exploratory.

### Theoretical result

For a fixed level we give a tight worst-case bound on the number of affine pieces of the optimal value. It grows linearly with the number of active parents, independently of the size of the partner grid. An integer label construction attains the bound.

## A Newton split shared across parents

Let $m$ parents be fixed at one level of one tree. Give each training row the negative derivative and curvature of logistic loss with a quadratic penalty toward the initial log odds $f_0$. With current logit $f_i$, training size $n$ and $p_i=\sigma(f_i)$, use

$$
\gamma=0.05/\sqrt{n},\qquad g_i=y_i-p_i-\gamma(f_i-f_0),\qquad h_i=p_i(1-p_i)+\gamma .
$$

Write $G,H$ for parent sums of $g,h$ and use subscript $R$ for a right child. Define a contrast $u=1_R-H_R/H$ within the parent and zero outside it. Then

$$
z=\sum_i g_i u_i=G_R-GH_R/H,\qquad v=\sum_i h_i u_i^2=H_R(1-H_R/H).
$$

The contrasts of a fixed tree are orthogonal with weights $h_i$. Supports are disjoint or nested. On a smaller support every ancestor is constant, and the descendant contrast sums to zero under the same weights. This argument also separates the constant at the root.

### Scoring an internal condition

Before shrinkage, giving each coefficient a ridge $\lambda>0$ yields the following contribution to twice the optimized reduction of the quadratic surrogate.

$$
Q=\max_b\{2zb-(v+\lambda)b^2\}=\frac{z^2}{v+\lambda},\qquad b^*=\frac{z}{v+\lambda}.
$$

Add the root coefficient $G/(H+\lambda)$ and all $b^*u$ along the route, scaled by the learning rate. For an invalid split set the gain to zero and allow stopping. Choose the axis test A with the greatest sum of gains across parents. Its score $S_A$ is the outside option. All candidate pairs on this level must include A. This restriction can miss pure interactions when the best marginal variable is unrelated to the signal.

## Paying for a change of shape

For a second threshold B on a different column, index the four cells by $2A+B$. Up to exchanging children, the nonconstant partitions comprise four corners and three balanced cuts. The latter are XOR, A and B. These seven shapes occur in Interaction Forests. Here the allowable central template $c$ is one of the four corners or XOR. It is shared across the level.

For masks $c,l$ with four bits and ordinary Hamming distance $D$, put $d(c,l)=\min(D,4-D)$. An edit costs $\tau\geq0$. The charge counts changed cells even if some cells have no rows. A parent can stop for zero. Let $Q_{il}$ be its gain for local rule $l$ and pay $F$ once to use the pair. TemplateBoost maximizes

$$
V(\tau)=\max\left\{S_A,\ \max_{B,c}\left[\sum_{i=1}^{m}\max_l\{Q_{il}-\tau d(c,l),0\}-F\right]\right\}.
$$

### Five scores from two maxima

Distinct members of one group, corner or balanced, are distance two apart. Crossing groups costs one. In each parent let $C$ and $J$ be the best corner and balanced gains. The inner value is

$$
\max(Q_{ic},C-2\tau,J-\tau)\quad\mathrm{or}\quad\max(Q_{ic},C-\tau,J-2\tau)
$$

for a corner or XOR template respectively. Including the center in its own group maximum is harmless. Stopping is covered since $Q_{ic}\geq0$. After selecting the winning offer, recover the local rule in each parent and continue growing its children.

Per parent, histograms grouped by A give all four cell totals for each cut of B through cumulative sums. Across a level with $n'$ rows, $p$ columns and at most $b$ bins per column, work at one price is $O(n'p+mpb)$ and histogram storage is $O(pb)$, excluding row indices, the queue and the trees.

## The entire path for one level

Hold the active rows, gradients, curvatures, anchor and candidate grid fixed. Start with one partner cut and one template. In each parent collapse all allowed options into three intercepts, one per edit count. Stopping contributes zero to the first. The upper envelope of the lines with slopes $0,-1,-2$ has at most two positive switches. Ties at a price favor fewer edits.

### Merge events before comparing partners

Sum the local intercepts and edit counts at price zero. Sort the local switches by price. At each event reduce the edit count by the combined drop $d$ and reduce the intercept by $d$ times the switch price. The old and new lines agree there. This yields every positive-length segment for the fixed offer, including its final constant part.

Extending each segment line to all prices is safe. It is the value of a feasible fixed assignment at every price. Taking the maximum over these extensions recreates the envelope. Keep only the largest intercept for each total edit count across all offers, including the outside axis. Process lines in decreasing edit count, removing the last line whenever its intersection with the incoming line is at or before its own start. Such a line cannot be strictly optimal on any remaining interval.

### Cost and precision

With $P$ distinct partner cuts, the sweep uses $O(Pm\log(m+1))$ arithmetic operations and $O(m)$ auxiliary storage given a stream of score matrices, one cut at a time. Bit costs and the construction of the histograms are separate. The audit converts binary64 scores into integers in units of $2^{-1074}$. It processes twice the local prices on this grid and uses rational arithmetic for the global intersections. Exactness here is conditional on the supplied scores. The training kernel compares floating-point gains at a single price.

## A sharp bound on path length

Theorem. Assume the full five-template search, free stopping, seven available local shapes, and a nonnegative opening fee common to the templates of each pair. With an optimal shared axis, one parent gives one affine piece. For $m\geq2$ the largest possible number of maximal positive-length affine pieces on $[0,\infty)$ is

$$
1+\lfloor 4m/3\rfloor-\mathbf{1}\{m\equiv 3\ (\mathrm{mod}\ 6)\}.
$$

The maximum ranges over fixed levels with arbitrary input tables of Newton gains as specified above. The construction uses two binary columns. No assertion is made about reaching a particular level by greedy training from a root.

### Upper bound

The slope is minus the number of edits. As the price increases, the maximizing slope can only increase. With ties resolved toward fewer edits, the first edit count therefore bounds the number of switches. An axis winner at zero needs no edits. Otherwise fix a winning partner and one best free shape in each parent. They are still optimal at zero for any center.

Draw a center with probability $1/6$ on each corner and $1/3$ on XOR. The expected distance is $4/3$ for a corner or axis, $2/3$ for XOR and zero for stopping. Some center thus requires at most $\lfloor4m/3\rfloor$ edits with the same intercept.

For $m$ divisible by three, attaining $4m/3$ requires every template to have exactly this distance sum. There can be no stops or XOR choices. If $a$ parents prefer corners, distance to XOR is $2m-a$, so $a=2m/3$. Equal corner sums force each corner to occur $m/6$ times. When $m$ is three modulo six this is impossible. Finally, with one parent an axis is covered by the outside option and any other shape is already a template, proving the special case.

This counts intervals of the value function. Two different trees can have the same intercept and slope. Selecting either throughout that interval costs the same. A bound on the number of maximizers would require a different argument.

## Attainment by integer label counts

In a block with six parents, put 128 rows in each cell. The number of positives is 64 plus the entry below. Use constant curvature $1/4$ at logit zero with no logit penalty and ridge 6. The last column gives switch prices multiplied by 570 for the first corner template. Cell order is 00, 01, 10, 11.

| Parent | 00 | 01 | 10 | 11 | Switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 63 | -21 | -21 | -21 | none |
| 2 | 5 | 2 | 0 | -7 | 196, 260 |
| 3 | 13 | 21 | -10 | -24 | 14129 |
| 4 | 9 | -18 | 11 | -2 | 156, 4461 |
| 5 | 14 | -5 | 9 | -18 | 4211 |
| 6 | -1 | 3 | -15 | 13 | 435, 3821 |
| Single | 3 | 1 | -2 | -2 | 69 |

Each row sums to zero. A corner has gain equal to its squared entry divided by 30. A balanced rule uses its squared sum divided by 38. Take the first two through six rows or the separate single row. In each block A beats B. For each prefix of size two through six the first corner template beats the axis by over 60 before the fee at every price. For the single row its deficit is below one. The template weakly dominates all other templates. The rational certificate in proof.py checks this at zero and the listed events. Between them every competitor is convex and the candidate is affine. Beyond the final event the candidate is flat and competitors cannot increase.

Write $m=6r+s$. Use $r$ full blocks and a prefix of size $s$ if needed, using Single for residue one. For $b$ blocks put $N=100b$. In block $j=0,\ldots,b-1$ use cell size $128N$, positives $64N+(N-j)z$ for each entry $z$ and common ridge $6N$. Gains and event prices scale by $(N-j)^2/N$. Factors lie in $(0.9801N,N]$, too close for different listed prices to collide. Each repeated price gets distinct factors. The combined margin covers $F=2\log 5$ once. Every event removes exactly one edit, attaining the bound.

For residues zero through five the extra switch counts are respectively 0, 1, 2, 3, 5 and 6. Residue one requires at least one full block. Its margin covers the possible deficit of Single. The illustration uses a freely specified ridge and feasible parent counts. It does not require the primary training settings to produce these tables.

## Separating the research questions

The primary target is the common-pair rule selected after inspecting study 249. This procedure shares a single binary partition across every splitting parent, allowing a parent to stop. TemplateBoost is a separate, prespecified extension with edit price 2. A win for that extension cannot discharge the primary test. The sharp path theorem was developed separately during the study.

### Six one-configuration controls

Shared keeps only the best axis. Corners drops the XOR alternative and parity drops all four corners. Selective, from study 249, retains the anchor as a fallback and charges two per adoption of one common interaction. Template allows all local shapes at a cost of two per changed cell. Free reduces this price to zero while retaining common thresholds. Each pair search uses the same opening cost $F=2\log(5\max(1,p-1))$ with $p$ columns, including the reduced dictionaries. These are heuristic costs.

If the price is large enough, the fixed-level template optimum has no edits. With edits disabled the new implementation reproduced all 66 previous common fits, matching their validation trajectories, trees and held-out logits. This checks equivalence independently of the 25 sources in the new evaluation.

### Data and separation

The 25 binary tasks include instrument readings, traffic, materials, sporting events and commercial records. The first design has 228,481 rows, including 55,832 test observations. Each source supplies three different training and validation assignments and one fixed external sample. Column counts range from 6 to 37. Assignment respects time or groups where appropriate. No full numeric profile is shared across roles after binary32 conversion. Some tasks use designed labels, partial mirrors or repeated objects. A curated panel cannot supply a random sample of prediction problems.

## The confirmatory comparison

For each source and internal split we use six ordered proposals per booster, up to 1,536 rounds, and stop after 50 rounds without a strict validation improvement. The first minimum determines the prefix. There is no final refit on the validation rows. The first common proposal uses depth 8, learning rate 0.05, ridge 6, minimum leaf size 8 and at most 128 bins. The complete ordered grids are in the protocol.

### Two required families

The first configuration and the common CPU cap each give three contrasts with CatBoost, LightGBM and XGBoost. For each contrast we require lower mean test log loss, a strict majority of wins and a two-sided exact sign test at 0.05 after Holm adjustment within its family. Both families must succeed. In addition, the explanation size and signed stability checks must favor or tie the common rule against every library under both policies. These latter requirements are descriptive.

Loss differences are method minus rival, in natural log units per row. We average within test sets, then across three splits, then equally across sources. A source votes once. Ties within $10^{-12}$ are excluded from the sign test. Its null assumes independent fair signs on non-ties. Related subjects and purposeful selection may invalidate that interpretation. The test addresses direction, without testing the mean.

### Secondary comparisons

Separate Holm adjustments apply within each of five other families. These cover equal trial counts, six controls, TemplateBoost against four rivals, a five-method budget and equal trial comparisons against the forest. There is no combined correction across secondary families. The protocol and the later validation decisions were locked locally before the corresponding runs, without independent time stamps. Each of 2,475 training trajectories ran twice. We rebuilt all 1,410 distinct validation incumbents for measurement and again for verification.

## Primary comparisons

The first table gives the mean and median differences for the common rule and counts source wins, ties and losses. Negative differences favor the common rule. The last column adjusts the sign tests within each of the two prespecified families of three.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.002156 | -0.000494 | 15 | 0 | 10 | 0.42436 |
| LightGBM | first | -0.004520 | -0.002302 | 17 | 0 | 8 | 0.21550 |
| XGBoost | first | -0.003380 | -0.005317 | 18 | 0 | 7 | 0.12986 |
| CatBoost | cpu | -0.002511 | -0.001465 | 16 | 0 | 9 | 0.68857 |
| LightGBM | cpu | -0.003632 | -0.000731 | 15 | 0 | 10 | 0.84871 |
| XGBoost | cpu | +0.001513 | -0.000106 | 13 | 0 | 12 | 1.00000 |

### Where the ranking changes

Mean test log loss is shown below. First uses one configuration and CPU uses the four-booster limit. Three and Six give equal numbers of proposals. Five is a common CPU limit including Interaction Forests (IF). Model selection within every available prefix uses validation loss.

| Method | First | CPU | Three | Six | Five |
| --- | ---: | ---: | ---: | ---: | ---: |
| common | 0.461415 | 0.462011 | 0.461840 | 0.461699 | 0.461788 |
| CatBoost | 0.463571 | 0.464522 | 0.464819 | 0.462235 | 0.464287 |
| LightGBM | 0.465935 | 0.465644 | 0.467310 | 0.465644 | 0.465644 |
| XGBoost | 0.464795 | 0.460499 | 0.462960 | 0.460499 | 0.460499 |
| IF | 0.475508 | - | 0.473064 | - | 0.473972 |

The common rule leads all three libraries at one and three proposals. After six, XGBoost leads the common rule by 0.00120 on average. At the primary CPU limit the common rule retains a one-source majority over XGBoost while losing on mean loss. A count of wins cannot convey the magnitude of the changes.

The smallest adjusted probability under the first policy is 0.12986. Under the CPU policy the smallest is 0.68857. Statistical superiority is unconfirmed under either policy. The results also do not establish equivalence.

## Source-level differences

The first configuration only. Common gives absolute log loss. The remaining columns subtract each rival from common. Edit denotes TemplateBoost at price two. Values are rounded after averaging the three splits.

| Source | Common | v Cat | v Light | v XGB | v IF | v Edit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| aflhalf | 0.50771 | +0.00061 | +0.00123 | -0.00210 | +0.00134 | -0.00011 |
| appfee | 0.12593 | -0.00049 | -0.00380 | -0.00107 | -0.03978 | +0.00133 |
| bayclass | 0.02725 | -0.01519 | +0.00102 | +0.00130 | -0.04473 | -0.00005 |
| cartday | 0.55868 | +0.00077 | -0.00090 | -0.00532 | -0.00062 | -0.00108 |
| cartrade | 0.73446 | -0.00259 | +0.00714 | +0.01010 | -0.02443 | +0.00027 |
| consolejp | 0.52246 | +0.00717 | -0.04398 | -0.01974 | +0.01401 | +0.00060 |
| emmy | 0.47585 | -0.00110 | -0.00663 | -0.00829 | +0.00219 | +0.00000 |
| ewf | 0.61116 | +0.00853 | -0.00449 | -0.01026 | +0.00790 | -0.00024 |
| harstairs | 0.28354 | -0.03083 | -0.02210 | -0.02426 | -0.03493 | +0.00235 |
| hklead | 0.43611 | -0.00193 | -0.00230 | -0.00321 | -0.00497 | -0.00007 |
| latencyup | 0.78088 | -0.01679 | -0.01625 | +0.05784 | +0.02769 | -0.02817 |
| melwalk | 0.52445 | -0.00594 | -0.00094 | -0.00388 | -0.09648 | -0.00084 |
| metglass | 0.62829 | +0.02257 | +0.01001 | +0.00522 | +0.05684 | -0.00028 |
| msrs | 0.28489 | +0.00290 | -0.00987 | -0.01014 | -0.05225 | -0.00098 |
| noxrise | 0.62087 | +0.00285 | +0.02216 | +0.01505 | +0.03572 | +0.00552 |
| piractive | 0.06239 | -0.00765 | -0.00074 | +0.00466 | -0.04320 | -0.00015 |
| rfclutter | 0.36197 | -0.00981 | +0.00069 | -0.02403 | -0.07596 | -0.00813 |
| roommove | 0.62874 | +0.02071 | +0.01436 | +0.01658 | +0.02893 | -0.00180 |
| roundct | 0.51960 | +0.00490 | -0.01133 | -0.00870 | -0.00522 | +0.00010 |
| sevens | 0.55851 | +0.00711 | -0.01358 | -0.01188 | -0.01302 | -0.00023 |
| spi9 | 0.28372 | -0.00025 | -0.00355 | -0.00647 | -0.00807 | -0.00070 |
| sungain | 0.35682 | -0.01520 | -0.02405 | -0.02928 | -0.03002 | -0.00285 |
| vaflow | 0.59992 | -0.00014 | -0.00151 | -0.00620 | -0.00095 | +0.00009 |
| vestibule | 0.55212 | -0.00214 | -0.01931 | -0.01635 | -0.01102 | +0.00146 |
| zmetal | 0.48905 | -0.02198 | +0.01572 | -0.00407 | -0.04130 | +0.00018 |

On latencyup, the common rule beats two libraries but trails XGBoost by 0.05784. On harstairs and sungain it improves over all three. Test rows within a source can share a subject, period or measuring instrument. Each source contributes one vote.

## Which differences survive deletion?

The three split columns report mean differences for each internal assignment separately. Raw p and Holm 6 refer to the 25 source averages. Holm 6 combines both primary policies into one family for an additional check.

| Rival | Rule | Split 1 | Split 2 | Split 3 | Raw p | Holm 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.001168 | -0.000753 | -0.004548 | 0.424356 | 1.000000 |
| LightGBM | first | -0.001532 | -0.004278 | -0.007751 | 0.107752 | 0.538761 |
| XGBoost | first | -0.003812 | -0.004917 | -0.001413 | 0.043285 | 0.259712 |
| CatBoost | cpu | -0.001638 | -0.002153 | -0.003742 | 0.229523 | 0.918092 |
| LightGBM | cpu | -0.000373 | +0.000236 | -0.010760 | 0.424356 | 1.000000 |
| XGBoost | cpu | +0.000210 | +0.001498 | +0.002831 | 1.000000 | 1.000000 |

At one proposal the mean difference is favorable in all nine split comparisons. Against XGBoost the nominal two-sided sign probability of 0.0433 would be misleading in isolation. Under the CPU policy all three splits favor XGBoost on mean loss.

### Omitting sources

Low and High are extreme remaining mean differences after dropping one or two sources. No PIR removes piractive, flagged before training for a large change in class balance.

| Rival | Rule | Low 1 | High 1 | Low 2 | High 2 | No PIR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.003186 | -0.000961 | -0.004225 | -0.000048 | -0.001927 |
| LightGBM | first | -0.005632 | -0.002876 | -0.006560 | -0.001955 | -0.004678 |
| XGBoost | first | -0.005931 | -0.002301 | -0.006910 | -0.001347 | -0.003716 |
| CatBoost | cpu | -0.003786 | -0.001672 | -0.004773 | -0.000806 | -0.002468 |
| LightGBM | cpu | -0.004604 | +0.000172 | -0.005462 | +0.000852 | -0.004063 |
| XGBoost | cpu | +0.000529 | +0.002005 | -0.000241 | +0.002500 | +0.001170 |

The one-proposal advantage in mean loss survives all 300 deletions of two sources per rival. The narrowest remaining margin is 0.000048 against CatBoost. Under the CPU cap the LightGBM contrast can reverse with one deletion. The XGBoost contrast needs two. Omitting roommove and latencyup together changes it to -0.000241. These are sensitivity checks, with all sources retained in the original comparison.

## Changing one part of the rule

The first table uses the common rule as the reference method. The controls differ in what is shared or in which masks can compete. The correction covers all six contrasts.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | first | -0.004479 | -0.001030 | 16 | 0 | 9 | 1.00000 |
| TemplateBoost | first | -0.001351 | -0.000107 | 15 | 1 | 9 | 1.00000 |
| free | first | +0.000885 | -0.000280 | 18 | 0 | 7 | 0.25971 |
| corners | first | +0.002000 | +0.000077 | 10 | 1 | 14 | 1.00000 |
| parity | first | -0.001321 | +0.000038 | 12 | 0 | 13 | 1.00000 |
| selective | first | -0.008323 | -0.000414 | 15 | 0 | 10 | 1.00000 |

Allowing common interactions improves mean loss over the axis control by 0.00448. Local edits at price two worsen mean loss by 0.00135 relative to common. Free edits improve the mean while losing on 18 sources. None of the six comparisons clears its adjustment.

### The new estimator on its own

The following contrasts use TemplateBoost at price two as the reference. This comparison was specified separately for one configuration, without a tuned TemplateBoost grid. Its sign tests form one family of four.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | first | -0.000805 | -0.001096 | 14 | 0 | 11 | 0.84871 |
| LightGBM | first | -0.003169 | -0.001598 | 15 | 0 | 10 | 0.84871 |
| XGBoost | first | -0.002029 | -0.004246 | 18 | 0 | 7 | 0.17314 |
| IF | first | -0.012742 | -0.007369 | 16 | 0 | 9 | 0.68857 |

All four mean differences favor TemplateBoost. The smallest adjusted probability is 0.17314. Its 18 wins over XGBoost match the number for the common rule. The two methods can win on different sources and with different margins. The control comparison above is the relevant test of whether allowing local exceptions helped.

## What the trees actually used

Counts sum the retained trees of 75 fits per variant at the first configuration. Nodes are deployed splits. Pairs use both thresholds in the stored Boolean rule. Below counts pair splits with an internal child. Mixed counts levels using both single-variable and pair splits. Changed counts parents that edited a template, and Edits counts changed cells after allowing branch exchange.

| Variant | Nodes | Pairs | XOR | Below | Mixed | Changed | Edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| common | 957975 | 213868 | 117363 | 113150 | 0 | 0 | 0 |
| shared | 867778 | 0 | 0 | 0 | 0 | 0 | 0 |
| template | 921048 | 216371 | 118716 | 114673 | 3871 | 13059 | 14020 |
| free | 918785 | 281674 | 48261 | 148069 | 17530 | 269235 | 418202 |
| corners | 953910 | 163096 | 0 | 91184 | 0 | 0 | 0 |
| parity | 1050814 | 217122 | 217122 | 111629 | 0 | 0 | 0 |
| selective | 887622 | 21721 | 7031 | 17670 | 10514 | 0 | 0 |

### Continuing below an interaction

Of 213,868 pair splits in common, 113,150 lead to another internal decision. A pair is used on 18,602 levels and shared by multiple parents on 16,042 of these. These conditions route observations before the later splits are learned. Restricted local support can make a stored gate behave like an axis cut.

TemplateBoost changes 13,059 parents on 8,146 levels. Of the changed parents, 7,926 switch to a different pair shape, 2,142 use only B and 2,991 return to A. Reducing the price to zero leads to 269,235 changes. At zero, a change count depends on which tied template the implementation chooses.

Node totals give more weight to long ensembles. They show how the method spent its flexibility. They cannot establish that any individual interaction improved held-out predictions.

## The path in fitted levels

For the first tree of every template fit we take the deepest occupied level among depths zero through four. Rebuild all seven gains from cell counts and positive labels. Use the recorded axis score as the outside option. Positive counts levels with a nonzero statistic.

| Quantity | Total | Mean | Min | Max | Positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| parents | 802 | 10.693 | 3 | 16 | 75 |
| pieces | 373 | 4.973 | 1 | 13 | 75 |
| switches | 39 | 0.520 | 0 | 4 | 25 |
| edits0 | 389 | 5.187 | 0 | 17 | 49 |
| edits1 | 100 | 1.333 | 0 | 8 | 36 |
| edits2 | 57 | 0.760 | 0 | 6 | 25 |
| edits4 | 28 | 0.373 | 0 | 6 | 16 |
| limit | 0 | 0.000 | 0 | 0 | 0 |

Switches count changes of the partner column or cut between consecutive pair offers. A final return to the axis is excluded. Edits are cell counts at prices zero, one, two, four and at the final interval.

At price two all 75 audited gains agree with training within tolerance and all edit counts match. The longest observed paths have 13 pieces. On the first rfclutter split the selected partner changes twice. A sweep that holds B fixed could miss these changes.

The audit freezes earlier decisions. Retraining at a different price can alter the parent regions, the anchor and even the number of trees. Consequently these curves cannot select a global training price by themselves.

## Tuning under the same limit

Each proposal uses one thread after warm-up. Separate jobs run concurrently. We charge CPU seconds for fitting, validation and recovering the selected validation logits. Prefix cost is the larger cumulative time of two runs. The limit is the largest price of the first two proposals across the participating methods. Each method takes the longest completed prefix within the limit. The calculation is retrospective.

| Method | Rule | Trials | Full | Sets cap | Spent | Unused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| common | cpu | 5.25 | 53 | 4 | 4.107 | 2.259 |
| CatBoost | cpu | 2.11 | 2 | 71 | 6.337 | 0.029 |
| LightGBM | cpu | 6.00 | 75 | 0 | 1.061 | 5.305 |
| XGBoost | cpu | 5.97 | 74 | 0 | 1.706 | 4.660 |
| common | five | 5.69 | 66 | 1 | 4.657 | 6.954 |
| CatBoost | five | 4.45 | 40 | 21 | 7.808 | 3.803 |
| LightGBM | five | 6.00 | 75 | 0 | 1.061 | 10.550 |
| XGBoost | five | 6.00 | 75 | 0 | 1.708 | 9.902 |
| IF | five | 2.19 | 14 | 53 | 9.856 | 1.755 |

Trials is the average affordable count. Full and Sets cap count grid exhaustion and attainment of the limit by the first two proposals, respectively. CPU and Five refer to different pools. The forest has three proposals. All other methods here have six.

### A descriptive decomposition

Change is CPU loss minus first loss within each booster. Better counts improved sources. Slot columns count final validation choices among 75 assignments for three selected proposal positions.

| Booster | Change | Better | Slot 1 | Slot 4 | Slot 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| common | +0.000597 | 10 | 14 | 10 | 12 |
| CatBoost | +0.000952 | 5 | 47 | 0 | 0 |
| LightGBM | -0.000291 | 16 | 6 | 17 | 28 |
| XGBoost | -0.004297 | 20 | 6 | 34 | 18 |

XGBoost gains 0.00430 on average from search while common loses 0.00060. The fourth proposal wins validation on 34 XGBoost assignments. These post hoc changes can reflect both the proposals and the reliability of validation selection.

## Sensitivity to the clocks

Scale every cumulative time of a given method and split by a single factor in $[1-e,1+e]$. Recompute the cap. The exact feasibility procedure of study 249 enumerates jointly affordable prefix pairs with open or closed entry radii. Independent factors across splits make the following per-rival extrema attainable, potentially with different factors.

| Rival | Rule | Error % | Low | High | Min wins | Max wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | cpu | 5 | -0.002547 | -0.002338 | 15 | 16 |
| CatBoost | cpu | 10 | -0.002624 | -0.002285 | 15 | 17 |
| CatBoost | cpu | 25 | -0.002847 | -0.002196 | 15 | 17 |
| LightGBM | cpu | 5 | -0.003669 | -0.003460 | 15 | 15 |
| LightGBM | cpu | 10 | -0.003745 | -0.003407 | 14 | 15 |
| LightGBM | cpu | 25 | -0.004207 | -0.003348 | 12 | 16 |
| XGBoost | cpu | 5 | +0.001476 | +0.001685 | 13 | 13 |
| XGBoost | cpu | 10 | +0.000954 | +0.001740 | 13 | 14 |
| XGBoost | cpu | 25 | +0.000583 | +0.001853 | 13 | 15 |
| CatBoost | five | 5 | -0.002911 | -0.002376 | 11 | 12 |
| CatBoost | five | 10 | -0.003200 | -0.001790 | 10 | 13 |
| CatBoost | five | 25 | -0.003487 | -0.000835 | 10 | 13 |
| LightGBM | five | 5 | -0.003868 | -0.003856 | 15 | 15 |
| LightGBM | five | 10 | -0.003868 | -0.003856 | 15 | 15 |
| LightGBM | five | 25 | -0.003969 | -0.003856 | 15 | 16 |
| XGBoost | five | 5 | +0.001277 | +0.001289 | 13 | 13 |
| XGBoost | five | 10 | +0.001277 | +0.001289 | 13 | 13 |
| XGBoost | five | 25 | +0.001176 | +0.001289 | 13 | 14 |
| IF | five | 5 | -0.012197 | -0.012185 | 13 | 13 |
| IF | five | 10 | -0.012197 | -0.012185 | 13 | 13 |
| IF | five | 25 | -0.012298 | -0.011726 | 13 | 13 |

Even at 25 percent distortion the CPU mean favors XGBoost. Reversal first becomes possible above 38.46 percent. With the forest in the pool, the win majority against CatBoost can change above 6.76 percent. These ranges are conditional on the chosen error model.

## A fifth competitor and equal searches

We use the probability forest from diversityForest 0.6.0 with its original C++ split engine. It considers interactions in tree growth. The adapter supplies the full list of pairs and calls native prediction. We average probabilities across 128 trees and add half a vote per class before taking log odds. We compare three prespecified proposals and keep the forest length fixed. The first four comparisons share the five-method limit. The last two use equal proposal counts against the forest and form a separate family.

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | five | -0.002499 | +0.000616 | 11 | 0 | 14 | 1.00000 |
| LightGBM | five | -0.003856 | -0.000731 | 15 | 0 | 10 | 1.00000 |
| XGBoost | five | +0.001289 | -0.000106 | 13 | 0 | 12 | 1.00000 |
| IF | five | -0.012185 | -0.001827 | 13 | 0 | 12 | 1.00000 |
| IF | first | -0.014093 | -0.008074 | 17 | 0 | 8 | 0.21550 |
| IF | three | -0.011224 | -0.001890 | 13 | 0 | 12 | 1.00000 |

The forest is slower in this implementation. Adding it increases mean available time for every method. At one proposal the common rule wins 17 sources against the forest. The choice of forest length, smoothing and limited grid restrict generalization to other uses of Interaction Forests.

### Three or six proposals per booster

| Rival | Rule | Mean | Median | W | T | L | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | three | -0.002979 | -0.000668 | 14 | 0 | 11 | 1.00000 |
| LightGBM | three | -0.005470 | -0.002252 | 17 | 0 | 8 | 0.64651 |
| XGBoost | three | -0.001120 | -0.003884 | 16 | 0 | 9 | 0.91809 |
| CatBoost | full | -0.000535 | +0.001049 | 8 | 0 | 17 | 0.64651 |
| LightGBM | full | -0.003944 | -0.000731 | 15 | 0 | 10 | 1.00000 |
| XGBoost | full | +0.001201 | -0.000106 | 13 | 0 | 12 | 1.00000 |

With all six proposals, common wins only eight sources against CatBoost despite a small lead in the mean. Against XGBoost, 13 wins coexist with a mean loss disadvantage.

## First proposals and a reduced dictionary

These means cover all 25 sources. CPU is the measured cost in seconds to fit one configuration and evaluate validation predictions. Tree counts refer to retained ensembles. IF denotes Interaction Forests.

| Method | Log loss | AUC | Brier | Trees | CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| common | 0.461415 | 0.798117 | 0.154277 | 293.5 | 1.569 |
| CatBoost | 0.463571 | 0.799556 | 0.154624 | 186.4 | 3.943 |
| LightGBM | 0.465935 | 0.792402 | 0.155934 | 124.2 | 0.263 |
| XGBoost | 0.464795 | 0.793209 | 0.155276 | 143.3 | 0.506 |
| IF | 0.475508 | 0.793656 | 0.158730 | 128.0 | 6.290 |
| shared | 0.465894 | 0.796606 | 0.155439 | 302.9 | 0.680 |
| TemplateBoost | 0.462766 | 0.797660 | 0.154572 | 289.0 | 1.666 |
| free | 0.460530 | 0.797610 | 0.153862 | 283.3 | 1.649 |
| corners | 0.459415 | 0.798504 | 0.153565 | 303.8 | 1.592 |
| parity | 0.462735 | 0.798655 | 0.154423 | 316.1 | 1.673 |
| selective | 0.469738 | 0.797924 | 0.155665 | 298.8 | 1.547 |

### Exploratory comparison

Corners allows only the four single-cell shapes to challenge the best axis. Its mean loss is lowest here. We examined it after reviewing the controls. The following differences subtract each rival from corners. No latency omits latencyup, which contributes a large share of the advantage over common. High 2 is the largest mean difference after any two deletions.

| Rival | Mean | Wins | No latency | High 2 |
| --- | ---: | ---: | ---: | ---: |
| common | -0.002000 | 14 | -0.000579 | -0.000309 |
| CatBoost | -0.004156 | 16 | -0.002125 | -0.000803 |
| LightGBM | -0.006520 | 18 | -0.004610 | -0.003067 |
| XGBoost | -0.005380 | 18 | -0.006510 | -0.003416 |
| IF | -0.016093 | 18 | -0.016413 | -0.009887 |
| shared | -0.006479 | 16 | -0.003230 | -0.002654 |

The mean advantage over common falls from 0.00200 to 0.00058 without latencyup. The nominal wins over three libraries require a new panel before this variant can be treated as a replication target. No CPU-constrained search was performed for corners.

## Explaining a split with two inputs

Use a reference game on the logit. For query $x$, training reference $r$ and a coalition $S$ of the $p$ original fields, define $v_r(S)=f(x_S,r_{-S})$. Columns belonging to one field switch together. Its Shapley contribution is

$$
\phi_j(r)=\sum_{S\subseteq [p]\setminus\{j\}}\frac{v_r(S\cup\{j\})-v_r(S)}{p\binom{p-1}{|S|}} .
$$

### Exact path expansion

On each tree path enumerate consistent membership assignments to the inputs of its gates. Each field takes one Boolean membership variable, even when reused by other gates. Discard inconsistent continuations. Every completed assignment requires certain fields present and others absent, leaving the rest unrestricted. Weight its indicator by the value at the reached leaf. Summing these terms over paths gives the prediction game.

For a term with $a$ required and $b$ excluded fields, a required field is pivotal when the other required fields precede it and all excluded fields follow it. An excluded field can instead destroy the term. The respective multipliers on the leaf value are

$$
\frac{(a-1)!\,b!}{(a+b)!}\quad(a>0),\qquad -\frac{a!\,(b-1)!}{(a+b)!}\quad(b>0).
$$

All other multipliers vanish. Linearity gives the answer for ensembles and weighted reference rows. Extra gate inputs can increase enumeration cost. This calculation describes an explicit substitution operation. Correlated fields can yield unrealistic hybrid observations.

In each split we share 32 test queries and eight training references across the boosters. The first four receive weight one quarter each. For numerical checks we reconstruct the native logit from the baseline and all field contributions for every query and reference. We also check the reference baseline against its native score.

## The explanation requirements

Size is the percentage of fields needed for 90 percent of absolute attribution mass, counting all fields at zero mass. Signed measures overlap of the top three including signs after full reference replacement. All other columns give percentages of queries retaining the signed set against every allowed transfer of up to 5 or 10 percent of reference mass to four reserve rows. Individual weights are capped at one quarter.

| Method | Rule | Size | Signed | Fixed 5 | Fixed 10 | Free 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| common | first | 53.36 | 65.54 | 71.58 | 52.54 | 36.58 |
| CatBoost | first | 58.34 | 62.32 | 72.58 | 51.83 | 33.50 |
| LightGBM | first | 53.81 | 62.69 | 71.29 | 49.79 | 34.42 |
| XGBoost | first | 54.86 | 61.89 | 70.83 | 50.00 | 33.96 |
| shared | first | 52.50 | 64.22 | 71.42 | 51.92 | 34.00 |
| TemplateBoost | first | 53.40 | 64.74 | 70.17 | 51.54 | 34.67 |
| free | first | 53.42 | 65.06 | 72.75 | 54.62 | 34.17 |
| corners | first | 53.12 | 65.39 | 72.67 | 52.62 | 34.42 |
| parity | first | 53.66 | 63.78 | 71.54 | 51.92 | 34.42 |
| selective | first | 53.36 | 64.88 | 73.04 | 54.04 | 37.75 |
| common | cpu | 53.39 | 65.12 | 69.50 | 52.25 | 34.46 |
| CatBoost | cpu | 58.30 | 62.07 | 72.88 | 52.04 | 33.88 |
| LightGBM | cpu | 52.52 | 63.61 | 71.21 | 51.25 | 34.29 |
| XGBoost | cpu | 53.52 | 65.72 | 74.92 | 55.67 | 38.71 |

Fixed preserves the model's original mean reference logit. Each model therefore faces its own set of allowed changes. Free removes this constraint. The signed set must remain separated in magnitude from all other fields by more than $10^{-10}$. Order within the set is immaterial.

Common meets the first-configuration size and fixed 10 percent stability requirements against every library. Under the CPU policy LightGBM needs fewer fields and XGBoost is more stable. At one proposal TemplateBoost is slightly less stable than CatBoost. The largest reconstruction error among the reported boosters is $1.34\cdot10^{-5}$ or less. Neither concentration nor stability measures human comprehension. No logit attribution is reported for the nonlinear transformation of the forest average.

## Earlier work and replication

### Split models and penalty paths

[Hornung and Boulesteix. Interaction Forests.](https://doi.org/10.5282/UBM%2FEPUB.75269)

[Prokhorenkova et al. CatBoost and symmetric tree growth.](https://arxiv.org/abs/1706.09516)

[Agarwal et al. Hierarchical shrinkage and orthogonal stumps.](https://proceedings.mlr.press/v162/agarwal22b.html)

[Felzenszwalb and Huttenlocher. Distance transforms of sampled functions.](https://cs.brown.edu/people/pfelzens/papers/dt-final.pdf#page=2)

[Haynes, Eckley and Fearnhead. Efficient penalty search for changepoints.](https://arxiv.org/abs/1412.3617)

### Attribution and comparison

[Lundberg, Erion and Lee. Consistent feature attribution for tree ensembles.](https://arxiv.org/abs/1802.03888)

[Covert, Lundberg and Lee. Explaining by removing.](https://jmlr.org/papers/v22/20-1316.html)

[Dolan and Moré. Performance profiles.](https://arxiv.org/abs/cs/0102001)

[Bischl et al. Hyperparameter optimization.](https://doi.org/10.1002/widm.1484)

### Audit materials

The release includes source code, the rational path certificate, both selection records, validation curves, test summaries, 16 computed tables and two offline interactive pages. The standard-library verifier checks the archived decisions, calculated tables and reports. Refitting requires separate access to the data and the pinned forest source. The nearest prior comparisons and the limitations of a priority claim are discussed in the technical note.

[Study 250. Relationship to previous work.](https://github.com/AdamCage/BoostPaths/blob/v0.81.0/research/common250/related.md)

[Study 250. Replication instructions.](https://github.com/AdamCage/BoostPaths/blob/v0.81.0/research/common250/reproduce.md)

[Study 250. Software, ledgers and reports.](https://github.com/AdamCage/BoostPaths/releases/tag/v0.81.0)
