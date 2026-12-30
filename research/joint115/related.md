# PairedPredicateBoost in context

## What remains a scientific question

The closest precedents come from three directions. [Lou et al., KDD 2013, FAST, §4.1 and Fig. 1](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf) already search two thresholds jointly and score the resulting four regions. [Lou and Obukhov, KDD 2017, BDT](https://yinlou.github.io/papers/lou-kdd17.pdf) already boost decision tables and revisit earlier tests. The [InterpretML 0.7.8 interaction kernel](https://raw.githubusercontent.com/interpretml/interpret/v0.7.8/shared/libebm/PartitionMultiDimensionalStraight.cpp) already supports four-cell Newton scoring and extraction of an interaction component. These are substantial overlaps. None of those operations by itself is a defensible novelty claim.

The question for [experiment 115](plan.md) is whether a small, deliberately constructed set of **binary predicates on several input columns** makes a joint search useful when no single admissible test exposes the signal. Three distinct events determine success. The two needed predicates must enter the same candidate set, their joint score must survive screening, and their predictions must survive comparison with simpler alternatives. A fourth question concerns the reproducibility of the resulting feature explanations. The comparisons below concern the [implementation](../../src/boostpaths/joint.py) and [experimental design](run.py). The derivations are diagnostics for this design. No claim of priority for the complete algorithm follows from this targeted review.

## Decision tables, lookahead and interaction screening

For two binary predicates $P,Q$, one update is a function of their two bits with four freely fitted outputs. It can be represented as a depth-two oblivious tree, with the same $Q$ in both children of $P$. Interchanging the predicates and transposing the table leaves the predictor unchanged. A general depth-two tree can instead use $Q_L$ and $Q_R$ independently. That distinction changes the hypothesis class, the search space and the feature budget. With four columns per predicate the shared table uses at most eight columns **in total**. An unrestricted depth-two tree of such predicates can use twelve across the tree and eight per path.

| Precedent | Overlap and boundary |
|---|---|
| [Murthy and Salzberg, IJCAI 1995](https://ijcai.org/proceedings/1995/0133.pdf) | Their one-level lookahead experiments include cases of larger, less accurate trees. Searching a richer neighborhood can worsen test performance even when training partitions improve. |
| [Loh, GUIDE, 2002](https://pages.stat.wisc.edu/~loh/treeprogs/guide/guide02.pdf) | For two numerical variables, GUIDE uses their sample medians, splits the plane into quadrants and tests a residual-sign by quadrant contingency table. This is a direct screening precedent. Its statistic and final tree construction differ from optimizing four Newton leaf values. |
| [Lou et al., GA²M and FAST, 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf) | FAST evaluates pairs on residuals after modeling main effects. One cut on each feature defines a shared two-level tree. Marginal and joint cumulative histograms recover the four quadrant sums for each candidate cut pair. The surrogate ranks interactions before richer terms are fitted. Here a winning four-cell table can itself become a boosting update. |
| [Lou and Obukhov, BDT, 2017](https://yinlou.github.io/papers/lou-kdd17.pdf) and [Prokhorenkova et al., CatBoost, Algorithm 2](https://arxiv.org/pdf/1706.09516) | A two-test table is a special case of BDT. BDT identifies parity as a difficulty for greedy initialization, then backfits one cut at a time with the other cuts fixed. CatBoost's published oblivious tree procedure shares a predicate across a level and builds the levels sequentially. A depth-two CatBoost run controls the architecture only if the feature dictionary is also matched. |
| [Donick and Lera, Scientific Reports 2021](https://arxiv.org/pdf/2009.14572) | Stepwise lookahead forests consider three split nodes together in depth-two blocks and test noisy XOR-like dependencies. This is a close precedent for the motivation and diagnostic task, with separate child tests and a forest objective. |
| [Demirović et al., MurTree, JMLR 2022, §4.3](https://jmlr.org/papers/volume23/20-520/20-520.pdf) and [Kiossou et al., LGDT, 2024](https://pschaus.github.io/assets/publi/ida2024_efficient_lookehead_decision_trees.pdf) | MurTree computes binary feature co-occurrence counts once and scores candidate depth-two trees by subtraction. LGDT adapts that idea for lookahead with reversible sparse bitsets. The weighted cross-moments in 115 generalize the sufficient statistics to a Newton objective over a sampled predicate set. |
| [Van den Bos, Van der Linden and Demirović, ICML 2024](https://proceedings.mlr.press/v235/van-den-bos24a.html) and [Babbar et al., SPLIT, ICML 2025](https://proceedings.mlr.press/v267/babbar25a.html) | The former give specialized depth-two algorithms for regression trees. SPLIT allocates optimization near the root and allows greedy completion closer to the leaves. Both motivate testing how much accuracy the restricted search sacrifices against an exact small-instance solution. |
| [Gao et al., 2026 preprint](https://arxiv.org/pdf/2609.16440) | Candidate root splits are evaluated through downstream CART subtrees or a learned approximation to their benefit. This is an alternative way of spending computation on the downstream value of a split. |

### A particularly close software precedent

The public [InterpretML interaction API](https://interpret.ml/docs/python/api/measure_interactions.html) allows initial scores, minimum leaf counts, a minimum Hessian and regularization. In release 0.7.8 the [two-dimensional dispatch](https://raw.githubusercontent.com/interpretml/interpret/v0.7.8/shared/libebm/CalcInteractionStrength.cpp) calls a [straight-cut search, lines 187–342](https://raw.githubusercontent.com/interpretml/interpret/v0.7.8/shared/libebm/PartitionMultiDimensionalStraight.cpp) on its standard two-dimensional path. It accumulates four gradients, uses either Hessians or cell weights as curvature, and implements two choices. One sums regularized cell gains. The other computes the mixed difference of the four fitted updates, then redistributes it to give zero sample-weighted row and column sums and scores those purified updates. The [Python wrapper, lines 243–272](https://raw.githubusercontent.com/interpretml/interpret/v0.7.8/python/interpret-core/interpret/utils/_measure_interactions.py) initializes default flags. The presence of the purification branch in native code does not establish that it is enabled in a default Python call.

There are two important differences to test. InterpretML's four-cell purification uses the **sample weights** in the redistribution. The contrast in 115 uses the **regularized curvature** of each cell. Also, 115 can refresh the pair at every boosting round, with the winner competing against stumps and the previous selection. [Hu et al., GAMI-Tree](https://arxiv.org/pdf/2207.06950) already combine interaction filtering with iterative boosting and purification. The scientifically useful comparison is between precise choices of objective, selection frequency and restriction on the dictionary.

## Geometry and proposal generation

[Omnivariate decision trees](https://www.cmpe.boun.edu.tr/~ethem/files/papers/yildiz_ecml05.pdf) select among univariate, linear and quadratic node tests. [SPORF](https://jmlr.org/papers/volume21/18-664/18-664.pdf) uses sparse signed projections. [Dhebar and Deb](https://arxiv.org/pdf/2008.00410) optimize nonlinear expressions including power products. [Gabidolla and Carreira-Perpiñán, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Gabidolla_Pushing_the_Envelope_of_Gradient_Boosting_Forests_via_Globally-Optimized_Oblique_CVPR_2022_paper.pdf) apply tree alternating optimization within gradient boosting. Recent alternatives include [Avellaneda's optimal oblique trees, IJCAI 2025](https://ijcai.org/proceedings/2025/0285.pdf) and [sparse oblique rule boosting, Behzadimanesh et al., 2026](https://arxiv.org/pdf/2609.06426). The [110 review](../geometry110/related.md) covers these distinctions in more detail.

In 115 training medians and standard deviations define $z$. The dictionary combines binned axis thresholds, zero cuts on sums and differences, squared radii at 0.75 and 2.25, signed products at $-0.75$ and $0.75$, and sign parities of orders two through four. The oblique directions are fixed. The gradient-adaptive oblique direction of GeometryBoost is absent. Once the bank has been generated, the method is a decision-table booster on binary features. An expanded-matrix baseline can therefore identify how much improvement comes from the dictionary alone. To avoid leakage, generate any label-dependent columns inside the corresponding training partition.

The optional guided search on wide inputs first chooses a strong four-column sign predicate. It then removes those columns, flips the binary labels in one branch, and repeats the search. With signed labels $L=2Y-1$, this is multiplication by the first parity $A$. [Kégl and Busa-Fekete, ICML 2009, §2.3 and Fig. 3](https://icml.cc/Conferences/2009/papers/231.pdf) already use label multiplication to fit one classifier in a product while keeping other factors fixed. [Thanei, Meinshausen and Shah, JMLR 2018, §2](https://jmlr.csail.mit.edu/papers/volume19/16-515/16-515.pdf) use label-weighted binary columns in their interaction search. The 115 procedure makes a single disjoint second search at initialization. The final table is free to fit both main effects and an interaction. Its prediction need not be a product.

## What the two screening scores optimize

Let $X$ be the binary candidate matrix with predicates as rows. For $r$ equal to the negative log-loss gradient $g$, the positive curvature $h$ or a vector of ones, the matrix $X\,\mathrm{diag}(r)\,X^\top$ gives weighted joint positives. Its diagonal gives margins. The remaining three cells follow by subtraction. This is the weighted version of the pair-counting trick above. For $m$ screened predicates and $n$ screened rows, direct dense multiplication has $O(m^2n)$ arithmetic cost and the three square tables require $O(m^2)$ memory. The implementation uses single precision here and reevaluates selected candidates in double precision. Near-tie behavior should be checked against a high-precision reference.

Order the four cells as $00,01,10,11$. Let $G_c=\sum_{i\in c}g_i$, $D_c=\sum_{i\in c}h_i+\lambda_s>0$, $D=\mathrm{diag}(D_c)$ and $s=(1,-1,-1,1)^\top$. Here $g_i=y_i-p_i$, $h_i=\max(10^{-6},p_i(1-p_i))$ and $p_i$ is the current predicted probability. During screening $\lambda_s$ scales the leaf ridge penalty by the fraction of construction rows screened. The quadratic improvement of a table $d$ is

$$
Q(d)=G^\top d-\tfrac12 d^\top Dd,\qquad d_* = D^{-1}G .
$$

The unrestricted score is $J=G^\top D^{-1}G=2Q(d_*)$, the usual [regularized Newton leaf calculation](https://arxiv.org/pdf/1603.02754) before subtracting any parent term. A two-bit table is additive in its two bits exactly when $s^\top d=0$. The best such table in the **same cellwise ridge objective** is

$$
d_{\rm add}=d_*-D^{-1}s\,\frac{s^\top d_*}{s^\top D^{-1}s}.
$$

Indeed $Q(d_*)-Q(d)=\tfrac12(d-d_*)^\top D(d-d_*)$. Minimizing that distance subject to $s^\top d=0$ gives the displayed projection. The contrast score in `_leaders` is therefore

$$
C=\frac{(s^\top D^{-1}G)^2}{s^\top D^{-1}s}
  =2\{Q(d_*)-Q(d_{\rm add})\},\qquad 0\le C\le J .
$$

This is a one-degree-of-freedom comparison for **fixed** predicates in the quadratic objective. The residual $d_*-d_{\rm add}$ has zero $D$-weighted row and column sums. The argument does not imply a likelihood-ratio reference distribution after pair search. It does not extend unchanged to clipped steps, separately penalized additive coefficients or probabilities after the sigmoid. [Lengerich et al., AISTATS 2020](https://proceedings.mlr.press/v108/lengerich20a/lengerich20a.pdf) show why the weighting measure matters in functional ANOVA. [Yang et al., AISTATS 2024](https://proceedings.mlr.press/v238/yang24b.html) instead project a candidate rule against previously selected rules in corrective boosting. The subspace here is local to the two candidate bits.

**A useful negative control.** Take cell Hessian sums $(4,4,4,1)$, gradients $(0,0,4,1)$ and $\lambda_s=1$. The unregularized update $(0,0,1,1)$ is exactly additive. The regularized update $(0,0,0.8,0.5)$ has mixed difference $-0.3$ and $C=0.09/1.1>0$. Unequal shrinkage alone can produce a positive contrast. Further, even an additive function of two composite bits can be highly nonadditive in the original columns. A large value of $C$ cannot certify an interaction among specific raw features.

In `joint` the search ranks pairs by $J$. In `contrast` it ranks them by $C$ but still fits **all four** leaf values. In `greedy` newly nominated pairs must contain the winning single predicate. The previous winner can still be reconsidered. All three keep one axis stump and one composite stump when available, and at most one nominee for each pair class (axis–axis, axis–composite, composite–composite). Consequently even exhaustive comparison inside a round's sampled dictionary does not optimize the final validation objective over that dictionary.

## Consequences specific to the eight-sign experiment

Under the [112 law](../depth112/theory.md), let $A,B$ be products on disjoint four-column subsets of eight independent fair signs and $\Pr(Y=1\mid X)=1/2+uA+vAB$, where $v=0.4-u$. The [115 study](plan.md) is exploratory. The distribution and failure mode were known during development. Its 16 seeds per setting are repetitions of a designed task. At widths 32 and 100 the experiment integrates exactly over the relevant signs but samples only 32 nuisance backgrounds.

The [generator](run.py) balances every training column exactly, so the median is zero and the standard deviation is one. On these inputs both radial predicates are constant because $z_j^2+z_k^2=2$. Both product cuts at $\pm0.75$ reproduce the same two-way parity bit. The positive-sum test amounts to both signs being positive. These redundancies can change sampling frequencies. This study tests the search for composite predicates, with very limited information about continuous geometry.

### Finding the right eight columns differs from finding the right two groups

There are 35 unordered partitions of the eight columns into complementary quadruples. Write $U,V$ for any such parity pair. Then $UV=AB$. The four cells are equiprobable. For the true partition $\{U,V\}=\{A,B\}$, one bit gives the main effect. For every other partition, $A$ is orthogonal to the span of $1,U,V,UV$, by independence and symmetry of the signs. This span contains every function of the two bits, so $E[A\mid U,V]=0$.

At the zero population intercept, with population cell moments and the same ridge for each cell, all $D_c$ are equal. The two scores then satisfy, for a common positive scale $K$,

$$
J(U,V)=K\big(v^2+u^2\,\mathbf 1\{\{U,V\}=\{A,B\}\}\big),
\qquad C(U,V)=Kv^2.
$$

For example, with $n$ times the population moments, $G_c=(n/4)E[Y-1/2\mid c]$, $D_c=n/16+\lambda_s$ and $K=n^2/(4D_c)$. The average of the four squared conditional residual means gives $J/K$. Projecting onto the checkerboard sign vector retains only the $UV$ coefficient. Thus the contrast alone ties all 35 complementary partitions even at $u>0$. At $u=0$ both criteria tie them. Empirical imbalances, finite screening samples, later residuals and ties with other predicates can change the ranking.

For a different complementary partition the best conditional probability is $1/2+vUV$, giving risk $H(1/2+v)$ with binary entropy $H$. This is already **below** the 112 restricted-class floor $H(1/2+u)$ whenever $v>u$, including $u=0.08$. At $u=0.20$ the two values coincide. Even then a separate term on $A$ and a term on $UV$ can jointly represent the Bayes logit, which has the form $\alpha A+\beta AB$ by oddness of the centered logit. The recorded coverage and risk endpoints therefore test access to the eight-way interaction. They do not establish identification of the original partition. [Tan, Klusowski and Balasubramanian](https://arxiv.org/pdf/2411.04394) analyze related obstacles to greedy partitioning in sparse Boolean regression under different assumptions.

### Availability is a separate bottleneck

At width 12 the bank contains all 495 quadruples. The initial screen includes every parity of orders two through four, giving $66+220+495=781$ parity bits and 304,590 unordered parity pairs before feasibility checks and additional candidates. The usual width of 96 is not a hard cap on that round. Guided search is inactive there. The small-width experiment consequently gives unusually favorable coverage.

For wider inputs `blind` draws up to 512 quadruples **once per fit**. Subsequent rounds subsample that bank. Let $N=\binom p4$ and $m=\min(512,N)$. Under uniform sampling without replacement the [inclusion–exclusion calculation for 112](../geometry110/coverage.md) gives

$$
q=\sum_{j=1}^{35}(-1)^{j+1}\binom{35}{j}
     \frac{\binom m{2j}}{\binom N{2j}} .
$$

All eight signs can occur together in a two-test update only if at least one of the 35 pairs exists in the bank. This gives an upper bound on the chance that `blind` beats the floor over its **whole path**. The bound is about 0.706% at $p=32$ and 0.0000596% at $p=100$. Repeated subsampling cannot restore a missing support. Using the independent-list probability $1-(1-q)^{16}$ for this arm would overstate coverage. The guided additions depend on the response and fall outside this calculation.

The population reason for guidance is simple. $E[L\mid X]=2uA+2vAB$. If the first choice recovers $A$, then $E[LA\mid X]=2u+2vB$. Centering removes the constant and exposes $B$ among the unused columns. At $u=0$ every four-sign parity has zero population association with the original label. Guidance has no population preference for the correct first group there. This is a distinction between obtaining candidates and scoring them once present.

## Search optimism and a limited finite-sample bound

The [implementation](../../src/boostpaths/joint.py) uses a construction block of about 70% of sampled rows. The pair screen uses up to 384 construction rows by default. The first guided search can use up to 3,072 construction rows and 100 columns. For each nominee the full construction block supplies clipped Newton leaf values. With the guard enabled and at least eight comparison rows, the other block scores those values by a local quadratic gain with proportionally scaled ridge. Otherwise the construction block is reused. A stump pays $\rho(a-1)$ for arity $a$ and a pair pays $\rho(a+b)$ for arities $a,b$. This counts occurrences, including overlaps. A negative winning score can still produce an update. The leaves are then re-estimated on both blocks, clipped and shrunk.

[Lunde, Kleppe and Skaug](https://arxiv.org/pdf/2008.05926) analyze search optimism in boosting. [Adler and Painsky, CVB, §3](https://arxiv.org/pdf/2109.05468) evaluate variable selection across folds. [Zhang, Zhang and Li, UnbiasedGBM, p. 5](https://arxiv.org/pdf/2305.10696) separate within-feature proposal, between-feature choice and an additional test for stopping. In 115 the arity charge contains no explicit adjustment for dictionary size, and the guard only compares shortlisted candidates. Earlier logits, the intercept and prior winning predicates can already depend on comparison labels. The risk of selecting on a noisy criterion is well established by [Cawley and Talbot](https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf), as is the issue of [adaptive reuse of holdout data](https://arxiv.org/pdf/1506.02629). [Amoukou, Mishra and Veloso, ICML 2026](https://proceedings.mlr.press/v306/i-amoukou26a.html) treat stopping in online trees. Their anytime guarantees require a different procedure.

### First guided predicate

Condition on the design, active columns, screening rows and any candidate sampling independent of the labels. Assume the $n$ responses are conditionally independent Bernoulli variables with means $\pi_i$. For a fixed binary split vector $b$, write $c=\sum_i b_i$, $\bar b=c/n$ and

$$
Z_b(Y)=\frac{\sum_i(b_i-\bar b)Y_i}{\sqrt{c(n-c)}} .
$$

The score in `_four` is $T_b=Z_b(Y)^2$. Candidates with fewer than 10% of rows on either side are discarded. The squared ranges of the independent summands of $Z_b$ sum to $1/n$, since $\sum_i(b_i-\bar b)^2=c(n-c)/n$. Thus [Hoeffding's inequality, Theorem 2](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf) and a union bound over at most $M$ candidates give

$$
\Pr\left\{\max_b |Z_b(Y)-Z_b(\pi)|\ge t\mid X\right\}
 \le 2M\exp(-2nt^2).
$$

Independence **between candidates** is unnecessary. Under the constant-probability null all $Z_b(\pi)=0$, so the probability that any first-stage score reaches $\log(2M/\delta)/(2n)$ is at most $\delta$. For $n=2{,}867$, $M=\binom{100}{4}=3{,}921{,}225$ and $\delta=0.05$ the threshold is approximately **0.003291**. This is an analytic reference for the first scan. The code accepts positive scores without applying that threshold. The null is stronger than absence of a particular interaction. At $u=0$ in 115 the conditional probabilities still depend on eight signs, so the constant-probability null is false.

### Second guided predicate

Simply conditioning on the winning first predicate and applying the same bound as if it were fixed before seeing the labels is invalid. Three alternatives address different questions.

* **Fresh labels.** Choose the first gate on one block. For a disjoint independent block and the resulting fixed sign vector $a$, define $Y_i^{(a)}=(1+a_i(2Y_i-1))/2$ and $\pi_i^{(a)}=(1+a_i(2\pi_i-1))/2$. The same deviation bound applies to the second screen around $Z_b(\pi^{(a)})$. Even constant original probabilities other than one half can become nonconstant after flipping.
* **Simultaneous deviations on reused labels.** Union over every first gate and every possible ordered disjoint continuation, each centered at its own transformed conditional mean. For at most $M$ first gates and $M'$ continuations per gate, $2M(1+M')\exp(-2nt^2)$ bounds the probability of any first- or second-stage deviation reaching $t$. At width 100, $M'=\binom{96}{4}=3{,}321{,}960$ and the 5% bound gives $t\approx0.07688$ on the signed scale. Only under the fair-label null are all transformed means automatically one half.
* **Recovery of a prespecified pair.** For a known target $A,B$, consider the first scan and the hypothetical second scan after the fixed true $A$. A union bound over $M+M'$ candidates suffices for those two lists. Assume both target predicates are available and pass the balance filter. If the target's $|Z_b(\pi)|$ in the first list and $|Z_b(\pi^{(A)})|$ in the second each exceed every respective competitor by more than $2t$, both stages recover the target on the event of deviations below $t$. The second list is then exactly the one the algorithm visits. At width 100 the 5% bound gives $t\approx0.05829$. Whether a realized design satisfies either conditional gap remains to be checked.

These are separate analytical checks, outside the registered endpoints. They do not control the final four-cell competition, future adaptive rounds, or the false discovery rate of reported interactions.

## Stability and interpretation

PairedPredicateBoost inherits [GeometryBoost's reference-based logit explanations](../../src/boostpaths/geometry.py). For a fixed reference and groups of encoded columns, the value of a coalition is the logit on the corresponding hybrid input. Each term mentions at most eight columns. The implementation adds exact leaf games over distinct players, using at most 256 coalitions per leaf. This uses established [baseline Shapley semantics](https://proceedings.mlr.press/v119/sundararajan20b.html), [path decomposition](https://arxiv.org/pdf/2209.15123) and [additivity over small components](https://arxiv.org/pdf/2309.02417). The sum check on eight rows in 115 verifies reconstruction only. Directly enumerating the complete model on small games is a stronger check.

Three sources of instability deserve distinct tests.

1. **Retraining.** [Liang et al., Local MDI+, TMLR 2026, §§5–6](https://openreview.net/pdf/7da305965db624f5450163422ae8a7d8a48ed760.pdf) measure the union of selected features across repeated forest fits and extend their evaluation to boosting. [Caraker, Arnold and Rhoads, 2026 preprint](https://arxiv.org/pdf/2603.22346) investigate early competition among correlated variables in gradient boosting and compare seed averaging using global rank correlations. Global agreement need not imply local top-three agreement. Compare multiple independent refits with an equal-total-tree ensemble of seeds.
2. **Attribution sampling.** [Hwang et al., 2026 preprint](https://arxiv.org/pdf/2601.12654) vary model and explainer seeds separately. [Goldwasser and Hooker, UAI 2025](https://proceedings.mlr.press/v286/goldwasser25a.html) study statistical verification of top ranks under attribution sampling. Fix the model, references and groups while repeating the permutation estimator. Then compare refits with the same paths and the exact implementation. Exact arithmetic removes sampling error only for a fixed game.
3. **Reference, redundancy and ties.** For a single sign product, an even number of flips between reference and input gives zero total change. All flipping players are symmetric, so their Shapley values are all zero. With an odd number they split the change equally. In both cases top-three rankings may conceal the true support. Record the third-to-fourth absolute attribution gap, zero-mass rows and tied cutoff frequencies. Permute the input column order as a diagnostic for deterministic tie-breaking. Use known support and, separately, a specified interaction index such as those implemented in [shapiq, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb3a9313405e2d4175a5a3cfcd49999b-Abstract-Datasets_and_Benchmarks_Track.html).

**A check for small games.** If the two fitted logits differ by at most $\varepsilon$ on every coalition input for a given reference and object, each marginal contribution differs by at most $2\varepsilon$ by the triangle inequality. The same holds for the Shapley average and hence for each absolute attribution. A third-to-fourth gap greater than $4\varepsilon$ in one model guarantees identical top-three membership under ordinary absolute-value ranking. With a threshold for empty ranks the third score must also clear that threshold by more than $2\varepsilon$. The hypothesis concerns all coalition inputs. Agreement of the two logits at the observed object alone is insufficient.

The earlier [GeometryBoostSix audit](../114.md) illustrates the distinction. Its native and permutation rankings largely agreed, yet the three refit-stability comparisons against libraries failed the prespecified noninferiority test. That evidence concerns another estimator on a familiar panel. For 115 and successors, preserve the original groups and reference rows and report score fidelity, refit stability, compactness and masking separately. Use an actual user task for any claim about human understanding.

## Highest-value comparisons for a paper

| Question | Strong control and disconfirming outcome |
|---|---|
| Does joint search matter once the dictionary is fixed? | Hold the predicate bank, sampled rows, current logits, class quotas, ridge, guard and clipping fixed. Compare greedy, one-pass BDT-style backfitting, exhaustive pairs on the small dictionary and the proposed shortlist on an untouched third block. A gain confined to guided bank construction supports a proposal-generation claim. |
| Is a shared second predicate appropriate? | Add an unrestricted depth-two Newton comparator with the same admissible bits. For each root choose the two child predicates independently, using the same joint moments. With a separable leaf objective this still requires only quadratic pair comparisons before any coupled support constraint. Include a law with different relevant variables in the two branches. |
| Does the interaction score isolate a useful effect? | Compare $J$, $C$, sample-weighted purification, an additive two-bit table, and a single product bit. Include imbalanced cells, correlated predicates and purely additive responses. Hold the final fit constant before separately comparing restricted versus unrestricted leaf estimates. |
| Which component recovers wide interactions? | Compare blind, guided, oracle insertion of the first predicate only, oracle insertion of both, and repeated fresh banks at matched CPU. Report availability, nomination, acceptance and risk separately. Measure true group recovery in addition to eight-column coverage for $u>0$. Include pure parity, shifted cutpoints, smooth oblique responses and nuisance dimensions above the 100-column guidance cap. |
| Does the search generalize? | Include constant-label-probability and main-effect-only nulls. Vary bank size, leaf support, guard and penalty separately. Compare against a no-update option judged on a fresh block. Track optimism of the selected update before and after refitting its leaves. |
| Is the method useful on real tables? | On untouched sources compare ordinary and dictionary-expanded CatBoost, LightGBM and XGBoost, an EBM with FAST, the prior GeometryBoost and its matched axis arm. Count preprocessing, guided scans, tuning and explanation time. Give both equal-time and equal-round results. Aggregate over sources, keeping repeated seeds within source. |

The strongest paper would report **where joint search improves the fitted predictor within the same model class**, how often the required predicates are available, and the price in compute and explanation stability. A result restricted to the known eight-sign law would support a mechanistic conclusion about a controlled failure of greedy search. Broad superiority on tabular data requires separate evidence.
