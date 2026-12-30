# When two weak splits make a strong tree

## Proposal coverage and joint Newton search with sparse multivariate predicates

*Working paper. Computational experiments in binary classification. This draft has not been submitted for peer review.*

[Specification](method.md) · [Positioning and references](related.md) · [Proof for proposal coverage](../coverage125/theory.md) · [Proof for nomination](../certify120/theory.md) · [Replication](reproduce.md) · [Interactive experiment](../../results/115/PredicateSearch.html) · [Empirical benchmark](../../results/118/Benchmark.html)

### Abstract

A greedy tree can miss a strong interaction for two distinct reasons. The required split predicates may never occur together in the candidate set, or their individual scores may be too weak to initiate a successful search. We study these mechanisms in a boosted four-cell decision table. Each predicate reads at most four input columns. We use a conditional search over sign products to propose candidate predicates and weighted cross-moments to score pairs jointly. We establish separate finite-sample probability bounds for proposal and nomination in two controlled regimes. With 100 balanced sign columns and a weak four-column main effect, the probability of proposing both generating predicates exceeds 0.949 under the specified law. In 16 experiments with 12 columns and no main effect, a joint search selected the full relevant support 16 times, compared with three for alternating coordinate maximization on the same initial dictionaries. A six-path implementation had the lowest average log loss on 24 previously unused real tables among five fixed procedures. All three multiplicity-adjusted intervals for differences from library ensembles included zero. A subsequent matched ablation slightly favored restricting the new path to axis predicates. Real-data evidence therefore supports further study of selection and regularization, while the strongest positive evidence for the multivariate search comes from controlled interactions.

### 1. Research question

Consider learning a binary response by adding shallow trees to a logit. When the population-optimal first cut has zero standalone gain, greedy growing must break a tie among useful and irrelevant cuts. Revisiting the first split can help only if the resulting path of local improvements reaches the relevant pair. A useful comparison must hold the candidate set and the current residuals fixed. Comparing two entire ensembles can conflate search quality with feature generation, regularization and horizon selection.

Joint four-region searches appear in [FAST](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/kdd13.pdf). [Boosted Decision Tables](https://yinlou.github.io/papers/lou-kdd17.pdf) revisit earlier thresholds after greedy initialization. [Lookahead forests](https://arxiv.org/abs/2009.14572) study XOR-like effects. [MurTree](https://jmlr.org/papers/volume23/20-520/20-520.pdf) computes binary co-occurrences for shallow trees. Label multiplication has precedents in [product classifiers](https://icml.cc/Conferences/2009/papers/231.pdf) and [interaction search](https://jmlr.org/papers/volume19/16-515/16-515.pdf). These precedents rule out a priority claim for looking ahead, scoring four cells or multiplying the response. Our contribution is a specific comparison of how sparse multivariate predicates enter and survive a Newton search, with explicit support restrictions, two probability arguments, and a matched failure analysis. The [literature review](related.md) identifies additional competitors and open questions about priority.

### 2. Procedure

For real-valued predictors and $Y_i\in\{0,1\}$, let $p_i=\sigma(F_i)$, $g_i=Y_i-p_i$ and $h_i=\max(10^{-6},p_i(1-p_i))$. Two binary tests $P,Q$ define an update $\eta T(P,Q)$ with four scalar entries. Both children of $P$ use the same test $Q$. This permits joint scoring. A complementary [node-local learner](../geometry110/method.md) allows distinct children.

The test dictionary contains axis thresholds, two-column sums, differences, squared radii and products, and sign products on two to four columns. At the intercept we either include all available sign tests on a small design or search for a four-sign split, flip the labels in one branch, then search four unused columns. A uniform cap of 100 columns limits the latter procedure. The first screen on 12 binary columns includes all 495 quadruples. The screen on 100 columns uses a shorter list augmented by the two proposals.

Let $D$ contain one binary test per row and one screening observation per column. For $w=1,g,h$, entries of $D\,\mathrm{diag}(w)D^\top$ give counts and moments on the intersection of two positive branches. The other cells follow by subtraction. For each eligible partition, rank its four cells by

$$
J(P,Q)=\sum_{c=1}^4\frac{G_c^2}{H_c+\lambda_s},
$$

where $G_c,H_c$ are cell sums and $\lambda_s$ scales the ridge by the screening fraction. This equals twice the optimum of the penalized quadratic surrogate. Shortlist winners separately for two stump types and three pair types. Reconsider the previously selected structure. Compare candidates with a complexity penalty on rows disjoint from the proposal block within that round, then refit clipped leaf values on both blocks. The intercept and previous rounds can depend on all training labels. The comparison block cannot be treated as an independent test.

For $d$ candidates and $r$ screening rows the moment computation costs $O(rd^2)$ time and $O(rd+d^2)$ memory. The initial directed search can inspect 7,243,185 quadruples at width 100 on up to 3,072 rows represented as packed bits. Equal iteration counts do not equalize compute. The [full specification](method.md) gives clipping, penalties and default settings.

For a fixed reference row, replacing entire original fields defines a cooperative game on logits. A leaf depends only on the union of columns in its two tests. By linearity and the dummy-player property, enumerating at most $2^8$ coalitions per leaf suffices to obtain exact grouped Shapley values for this path. This is a fixed-reference decomposition. The model need not assign the same contributions after retraining or when the reference changes.

### 3. Separating representation, proposals and selection

Let $A$ and $B$ be the products of two disjoint quadruples of independent uniform test signs. We use

$$
\Pr(Y=1\mid X)=\tfrac12+uA+(0.4-u)AB.
$$

**Representation.** If each additive logit term omits at least one of the eight relevant signs, the expectation of the product of that term with $AB$ vanishes. Cross-entropy is then unchanged by replacing the true probability with $1/2+uA$. The minimum risk over this restricted class is binary entropy $H(1/2+u)$. The table indexed by $A,B$ attains the unrestricted Bayes risk with the corresponding four log odds. The [formal argument](../depth112/theory.md) allows the omitted column to vary by term. General deep trees and arbitrary library ensembles need not satisfy this restriction.

**Proposal probability.** In training, each column is an independent permutation of 2,048 signs of either polarity. For $s=2867$ distinct rows, the largest likelihood ratio of a prescribed subcolumn under balancing versus iid signs is $2^s\binom{4096-s}{\lfloor(4096-s)/2\rfloor}/\binom{4096}{2048}$. For a rival containing a nuisance coordinate we pay this factor once and control a centered random-sign sum. For the true first test, replacing one column of $B$ yields two independent binomial counts of class matches conditional on $A$. An auxiliary second contest always uses the true first test. Multiplying signed labels by $A$ leaves a constant plus the $B$ effect in conditional expectation. Simultaneous success in these contests implies success of the adaptive scan. The [proof and rational calculation](../coverage125/theory.md) give lower bounds of 0.96290 and 0.94930 for exact ordered proposals at widths 32 and 100 with $u=0.08$. For width 200 the probability of including all eight columns is only 0.00338. At $u=0$ the lower bound is zero.

**Nomination probability.** At width 12 the initial dictionary is independent of the labels. Conditional on the fixed design and the ordered, distinct, label-independent screening indices, consider independently redrawing labels at $u=0$. Each eligible pair has four nonempty cells. A binomial match count supplies a lower bound for the correct score. We account for the response-dependent intercept by a separate concentration event and bound projections onto competing cell spaces with a Gaussian auxiliary variable, following the technique in [Hsu, Kakade and Zhang](https://arxiv.org/abs/1110.2842). A union bound over rivals gives the [conditional guarantee](../certify120/theory.md). With no rivals the competing mass and its error term are zero. With 384 screening rows the minimum of the 16 separate lower bounds is 0.983073. At 64 and 128 rows the bounds are vacuous. An initial dictionary reconstruction used 48 random multivariate tests where the implementation filled 84 slots. The [amendment](../certify120/amendment.md) documents the corrected analysis, the retained initial archive and the comparison with the actual training call.

Both analyses followed the synthetic experiments. Neither supplies a confidence score for a fitted model on an unknown data distribution. The bounds refer to different regimes and stages and cannot be combined into an end-to-end probability.

### 4. Controlled results

Seven procedures, three signal levels, three widths and 16 seeds yielded 1,008 fits. Each used 16 boosting steps. We permuted the locations of the relevant fields. We summed expected log loss exactly over all 256 relevant sign assignments with all 16 backgrounds at width 12, and with 32 sampled backgrounds per design at widths 32 and 100. The support bound holds for every fixed background. The following selection of regimes includes a failure case. [All 63 cells](../../results/115/means.csv) include controls that remove guidance, use only axis tests, change the nomination criterion or reuse the proposal rows.

| Width | $u$ | Restricted floor | Blind dictionary | Greedy | Joint | Bayes |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0 | 0.69315 | 0.32809 | 0.62669 | 0.32809 | 0.32508 |
| 100 | 0 | 0.69315 | 0.69380 | 0.69373 | 0.69379 | 0.32508 |
| 100 | 0.08 | 0.68029 | 0.69371 | 0.52677 | 0.45242 | 0.44907 |
| 100 | 0.20 | 0.61086 | 0.69385 | 0.51187 | 0.51208 | 0.50912 |

At width 100 with weak signal, guided and greedy procedures offered suitable first pairs in every repetition, yet greedy search nominated a covering pair only 11 times. The random dictionary never offered one. With strong signal the greedy and joint procedures both crossed the floor in all 16 repetitions. With no signal at width 100, both failed on every repetition. Guidance changes the candidate set, and joint selection cannot compensate for absent predicates.

A retrospective [first-step comparison](../126.md) held the dictionary and residuals fixed across alternating coordinate maximization, greedy initialization and joint search. At width 12 with $u=0$ the first pair covered the relevant support in 3, 1 and 16 of 16 designs respectively. The coordinate method reached 27.16% of the optimal score on average. At width 100 with $u=0.08$ the respective counts were 11, 11 and 16. The coordinate control is an analogue of backfitting under our scoring rule. It does not evaluate the complete BDT algorithm.

### 5. Real binary tasks

PairedTableBoost combines one paired-predicate learner with five other paths selected by validation loss. The [development experiments](../117.md) used 26 familiar tasks and six large tables. The final placement in path three followed an [unsuccessful path-four replacement](../116.md). A separate [projection analysis](../six116/projection.md) studies conditional averaging of the other trees.

Before training on the [24 additional tables](../holdout118/sources.md), we fixed local protocols, input and split hashes, the configurations for six paths per method, and the explanation design. The tasks were chosen manually from public sources. The panel has 115,214 rows, with 517 to 8,000 per task. The five primary procedures received the same numerical matrices. Each used up to 768 iterations per path with patience 50 and refitting on the full outer training partition. Categorical vocabularies came from the outer training data alone. An auxiliary CatBoost evaluation retained native categorical fields on 19 tasks.

We averaged three outer splits within each task and assigned equal weight to tasks. For each primary comparator we computed a two-sided paired interval with Bonferroni coverage $1-0.05/3$. A favorable finding required both a negative upper bound and a negative mean after omitting any one task. The three library comparisons formed a single family. [Full results](../118.md) include all 417 fits and the native categorical sensitivity analysis.

| Method | Log loss | Brier | AUC | Mean rank | Mean fit CPU, s |
|---|---:|---:|---:|---:|---:|
| PairedTableBoost | 0.422377 | 0.138228 | 0.786226 | 2.54 | 6.45 |
| CompactBoostSix | 0.422823 | 0.138378 | 0.784568 | 2.88 | 3.63 |
| CatBoost | 0.424038 | 0.138762 | 0.786112 | 3.04 | 4.87 |
| LightGBM | 0.424057 | 0.138639 | 0.784041 | 3.33 | 0.56 |
| XGBoost | 0.424371 | 0.138801 | 0.785147 | 3.21 | 0.98 |

Adjusted log-loss intervals for PairedTableBoost minus each library were [−0.005265, 0.001942], [−0.004502, 0.001141] and [−0.005320, 0.001331], respectively. All leave-one-task-out means remained negative. No primary comparison passed both requirements. The choice of six configurations per library and a common selection procedure limits the comparison. The panel is small, task independence is an assumption and the freeze was local.

A [retrospective ablation](../122.md) held five validation trajectories fixed and changed only the third learner. Axis-only paired tests yielded 0.422181, the old third path yielded 0.422463 and a greedy first test yielded 0.422535. The ordering between joint multivariate and axis-only tests reversed on removal of the solder task. The measured improvement of the full ensemble over library controls cannot be assigned to multivariate predicates alone.

### 6. Explanation and compute trade-offs

The [explanation protocol](../119.md) used two refits on the same outer training data with independent internal splits. Of 24 tasks, 21 had enough fields for a nontrivial top-three comparison. On 672 test observations we used common permutation paths, original-field groups and substitution designs. With a three-percentage-point noninferiority margin, four of nine library checks and all three CompactBoostSix checks passed. Direct grouped contributions reconstructed the logit to within $2.31\times10^{-14}$ on the eligible panel. The maximum difference from full coalition enumeration across 86 eligible spot checks was below $5\times10^{-15}$. Exact additivity is compatible with top-three overlap of just 87.30% between refits.

Averaging four independently selected fits [increased overlap](../123.md) to 93.20%. With [four fits for every method](../124.md), five of nine explanation comparisons passed. On that single outer split, the lowest mean log loss was 0.418447 for LightGBM versus 0.419090 for our averaged model. Additional computation helps several procedures. These diagnostics concern automatic measures and do not assess human understanding.

On six familiar large tables the paired path received negligible mass. A [budgeted variant](../121.md) retained only one or two of the six paths and reduced aggregate training CPU by a factor of 4.01. No paired path survived on those six tasks. Most of the average improvement came from a separately selected local correction on two sources. Its reliance on nearby training examples and retention of training coordinates limit deployment. The result is a separate engineering finding.

### 7. Conclusions and falsifiable next tests

The controlled experiments distinguish access to an interaction from selection given access. Selection matters most when marginal evidence is weak and the right predicates are present. The real-data benchmark shows competitive mean scores and a substantial cost. It leaves broad superiority, explanation noninferiority and the empirical necessity of the multivariate path unresolved.

The next discriminating study would compare axis and multivariate paired tests with identical regularization and a library receiving the same expanded dictionary, under both equal-time and equal-configuration budgets. It should include fresh sources with wider feature sets, missing values and correlated inputs, as well as dedicated null designs. A separate stability study should vary the training sample, match repetition budgets, and relate automated scores to human performance. These would answer different scientific questions. Repeated analysis of the current panel cannot substitute for either study.

[Replication and archive checks](reproduce.md) · [Detailed related work](related.md) · [Source and split limitations](../holdout118/sources.md)
