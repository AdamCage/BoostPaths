# Two split proposals per level in boosted decision tables

**Research draft for technical review.** [Code](../../src/boostpaths/fork_table.py) · [Experiment registry](reproduce.md) · [Related work](related.md) · [Interactive example](../../results/171/Fork.html)

## Abstract

A shared split proposal makes a decision table compact but may force different branches to inspect the same inputs. We study a boosted classifier that allows at most two proposals per level while limiting the union of columns in each table to five. Given parent scores and fitted branch maps, we solve the constrained assignment exactly. We construct a five-field distribution for which the best two-level table using a single proposal per depth has expected log loss 0.554610. Two proposals attain 0.482350 with unrestricted terminal values. A positive gap survives simultaneous perturbations of the response probabilities and covariate masses. With a sampled dictionary and one regularized Newton step, mean population loss was 0.527533 in 256 experiments. We then evaluated a preregistered local configuration on 14 previously unused observational tasks. Its three adjusted intervals against CatBoost, LightGBM and XGBoost all included zero. A larger iteration budget reversed the ranking of several methods. The strongest evidence concerns the representational restriction. The value of relaxing that restriction for general tabular prediction remains uncertain.

## 1. Question and context

Which restrictions on a level of a tree make it difficult to express a conditional interaction? We separate three choices. The first is a proposal, defined by a transformation and its input indices. The second is a map from the resulting scalar code to a branch address. The third is the assignment of proposals to parents. Two parents can share a proposal and still fit different maps. This distinction matters for comparisons with fully symmetric trees.

Gradient-boosted decision tables already provide efficient table addressing [Lou and Obukhov, 2017](https://yinlou.github.io/papers/lou-kdd17.pdf). Local competition between univariate and multivariate rules has direct precedent in [Yıldız and Alpaydın, 2005](https://mlanthology.org/ecmlpkdd/2005/yildiz2005ecml-model/). The aggregate benefit of covering parents with proposals is a facility-location objective [Lindgren et al., 2016, Eq. 1](https://proceedings.neurips.cc/paper_files/paper/2016/file/d43ab110ab2489d6b9b2caa394bf920f-Paper.pdf). The [literature comparison](related.md) gives further precedents for sparsity, grouped attribution, decision graphs and multiway branching. Our contribution under investigation is a constrained search over a sampled set of proposals together with a sharp information bound for its one-proposal restriction. Priority of the combination requires further review.

## 2. Level construction

For a fixed parent and a fitted map with $b$ branch slots, collect residual sums $g$ and curvature sums $h$ in the slots. The per-row residual is $y-p$ and the curvature is $\max(p(1-p),10^{-6})$. Given $\lambda>0$, set $D=\operatorname{diag}(h)+\lambda I$. Solve

$$
\max_{d:\ h^\top d=0}\quad g^\top d-\tfrac12 d^\top Dd .
$$

For positive parent mass, stationarity gives $Dd=g-\mu h$ and $\mu=h^\top D^{-1}g/(h^\top D^{-1}h)$. Hence $d=Bg$ with

$$
B=D^{-1}-\frac{D^{-1}hh^\top D^{-1}}{h^\top D^{-1}h}.
$$

The objective at the solution is $g^\top B g/2$. For a fixed partition and fixed $h$, if $E[g]=0$ and $\operatorname{Cov}(g)=\operatorname{diag}(h)$, the expected quadratic is $\operatorname{tr}(B\operatorname{diag}(h))$. We subtract $\alpha$ times this trace from the quadratic before dividing by two. This identity concerns a fixed partition. The same observations are used to order nominal codes, fit maps and select candidates, and the curvature floor can change the covariance identity. The trace is thus a regularizer. Parents with total pilot curvature below one are skipped.

### 2.1 Exact conditional assignment

Let $a_{jp}$ be the positive part of the resulting score for proposal $j$ in parent $p$, $C_j$ its column support and $U$ the support already consumed. For $c\ge0$, maximize

$$
\sum_p\max_{j\in A}a_{jp}-c\,\mathbf1_{\{|A|=2\}},
\quad |A|\le2,\qquad
\left|U\cup\bigcup_{j\in A}C_j\right|\le K .
$$

An empty set scores zero. The code uses $c=\alpha\log(1+m)/2$ for $m$ proposals. Conditional on $A$, choosing each parent's best positive score is optimal by separability. The support constraint is shared by the set, so this assignment introduces no new constraints. If a member is unused, removing it never hurts the objective. Zero-gain proposals and pairs exceeding the union budget may therefore be dropped. Enumerating all remaining singletons and pairs attains the optimum. For $P$ parents the search costs $O(m^2P)$ after histogram construction, with $O(mP)$ scores and constant-size bit masks in this implementation. The algorithm is greedy across levels.

For $S_j=\|a_j\|_1$ and best feasible singleton value $M$, a feasible pair strictly beats $M$ exactly when

$$
\|a_i-a_j\|_1>(M-S_i)+(M-S_j)+2c.
$$

This follows by summing $2\max(x,y)=x+y+|x-y|$. Three score vectors $(5,5),(9,0),(0,9)$ and $c=1$ give 13 for greedy addition to the strongest singleton and 17 for joint selection. This numerical example only concerns the conditional optimization. The empirical ablations compare one slot with two. They do not isolate exact search against greedy addition.

### 2.2 Dictionary and explanation cost

Binning is learned in the training portion of each selection stage, then learned again during refit. Each table sees up to 24 nonconstant columns. Besides univariate proposals, eligible paths draw up to eight bivariate grids, sums, differences, products and squared radii on quantized coordinates, and three- or four-column binary cell addresses. The cell addresses allow arbitrary groupings through fitted maps. The code keeps the same dictionary as the table grows. On the pilot rows a proposal takes one histogram pass per eligible level. A final traversal over the training rows produces leaf statistics. Bottom-up sums and top-down updates give terminal logits with clipping before scaling. The whole ensemble averages six paths. Selection of their lengths, entropy weights and subsequent refit are documented in [163](../163.md) and [169](../169.md).

For fixed reference $r$, let $v(S)=f(x_S,r_{\bar S})$ denote log odds with entire field groups substituted together. If a table depends on $k\le K$ columns, it uses at most $k$ distinct groups. All other groups are dummy players in its game. Deleting these groups from a random permutation preserves the uniform order of the remaining players. Thus their marginal contributions can be evaluated on at most $2^K$ distinct coalitions per table and reference. Linearity recovers the ensemble values exactly, including mixtures over references. The default $K=5$ gives 32 coalitions. The library permits up to six columns. The evaluation concerns the specified substitution game, which may create combinations outside the data support. The interpretation does not extend to conditional expectations, causal effects or probability-scale additivity.

## 3. A sharp separation with an unrestricted first level

**Setting.** Each of five independent uniform columns $X_j$ takes the values $0,1,2,3$ with their natural four-bin encoding. Let $H_j=\mathbf1_{X_j\ge2}$ and $U_j=2\mathbf1_{X_j\in\{0,3\}}-1$. The map $X_j\mapsto(H_j,U_j)$ is bijective. All ten bits are independent. Rename the five $U$ variables as $S,A,B,C,D$. Assign the Bernoulli parameter

$$
p(x)=\tfrac12+0.18S+0.24\,\big(\mathbf1_{S=-1}AB+\mathbf1_{S=1}CD\big).
$$

Consider a single two-level table with eight branch slots per parent and up to five columns across the table. The admissible dictionary is any collection of the transformations in Section 2.2 on this fixed encoding. For attainability assume that it includes the axis $S$'s original column and the two bivariate grids on the designated pairs. A three- or four-column proposal can read only the respective $H_j$ bits. Allow arbitrary parent-specific maps, an idle option and unrestricted terminal probabilities. Write $\mathcal T_i$ for the class with at most $i$ distinct active proposals per depth. Use natural logarithms and let $h$ denote binary entropy in this section.

**Proposition 1.** The infimum expected log losses satisfy

$$
R_2^*=R^*=\tfrac12[h(.08)+h(.56)],\qquad
R_1^*=\tfrac12[R^*+h(.32)].
$$

The same lower bound $R_1^*$ holds with any number of proposals when restricted to at most four input columns.

**Proof.** Fix any tree from $\mathcal T_1$ after training. Each proposal sees at most two $U_j$ bits. A proposal with three or four inputs uses only high bits. Its parent-specific maps may depend on the branch reached but cannot inspect extra inputs. Two shared proposals together omit at least one $U_j$ globally. This remains true for any learned root. Give the predictor all the high bits and all four other $U$ bits for free. Its best possible log loss is the conditional entropy of $Y$ given these bits, by nonnegativity of Bernoulli relative entropy.

If $S$ is missing, the mean probability given the remaining bits is $.5+.12(AB+CD)$. Its expected entropy is $[h(.5)+h(.74)]/2=0.633102$. If a member of either pair is missing, its product in the active branch is conditionally fair. That branch has expected entropy $h(.32)=h(.68)$, and the other has Bayes risk $R^*=0.482350$. The smaller of the two lower bounds is $0.554610$. With four columns at least one $U$ is also missing.

To attain the smaller bound, use the root column to branch by $S$. Use the first pair's grid on its active side, and predict $.68$ on the other side. With two proposals use the second grid on the other side as well. Each grid needs only two branch labels to encode its product. The resulting probabilities equal $p$ everywhere. This proves both minima. $\square$

The result permits parent-specific cuts at a shared proposal and does not assume a specified root. The decomposition fails for a richer dictionary that encodes multiple magnitude bits beyond the permitted two, for example if each high bit could be replaced by an arbitrary learned binary transformation. Increasing depth or adding tables may remove the gap. This theorem concerns a budget per tree and depth, not the limiting approximation power of boosting.

**Proposition 2.** Suppose a new input law assigns each input at least $(1-\delta)/1024$ mass, with $0\le\delta<1$. Let $\|q-p\|_\infty\le\epsilon<.08$ for the new conditional probabilities. Retain the same encoding and dictionary. The risk advantage of $\mathcal T_2$ over $\mathcal T_1$ under the new law is at least

$$
(1-\delta)\left(R_1^*-R^*-2\epsilon\log\frac{.92+\epsilon}{.08-\epsilon}\right)
-\frac{\epsilon^2}{.08\cdot .92}.
$$

**Proof.** Subtract the Bayes risk under the new law from both risks. The resulting integrands are nonnegative Bernoulli KL divergences. For a one-proposal table, the density lower bound permits replacing the new input law by the uniform law with factor $1-\delta$. Conditioning on all but one magnitude bit under the uniform law gives a lower bound equal to the difference between the conditional entropy with that bit missing and the full conditional entropy. Replacing $p$ by $q$ changes each conditional mean by at most $\epsilon$. The magnitude of the entropy derivative on $[.08-\epsilon,.92+\epsilon]$ is bounded by the logarithm in the display. Each entropy can therefore change by at most $\epsilon$ times this bound. For the two-proposal class, the previously constructed predictor $p$ remains available. The inequality $\log u\le u-1$ gives $\mathrm{KL}(q\Vert p)\le(q-p)^2/[p(1-p)]$ pointwise. Combining both inequalities proves the claim. $\square$

For $\delta=.5$ and $\epsilon=.01$ the lower bound is above 0.0089 nats. The perturbed distribution may have dependent inputs and the conditional probabilities need not be exactly representable. This robustness statement is conditional on keeping the four-bin coding fixed.

## 4. Numerical tests of the mechanism

The [initial parity experiment](../165.md) fixes the root and excludes four-bit proposals when the target consists of pairs. For $k=2$ one four-bit code could expose both binary pairs. This is the reason for the four-level construction above.

[Experiment 171](../171.md) sampled eight independent outcomes per input on the full factorial grid, randomized feature roles and repeated the experiment 256 times. A single tree used the production histogram, assignment and Newton refit routines with starting logit zero, step size one, ridge four, trace coefficient one and two levels of fanout eight. This single-step configuration isolates the mechanism. Expected losses were integrated on all 1,024 inputs with the true conditional probabilities.

| Training rule | Mean loss | Trials below the one-proposal floor |
|---|---:|---:|
| Univariate only | 0.627619 | 0/256 |
| One proposal per depth | 0.565991 | 0/256 |
| Two proposals with four columns | 0.566350 | 0/256 |
| Two proposals with five columns | 0.527533 | 159/256 |
| Also supply all ten grids | 0.500991 | 256/256 |

For the prespecified sampled dictionary, the mean difference from the floor was −0.027077 with a two-sided 95% Student interval [−0.031249, −0.022904] over runs. Including both target grids occurred in 151 runs, all of which passed the bound. Another eight successes used a dictionary containing just one of these grids. Such a solution may encode a member of the other pair at the root. Completing the grid dictionary is an auxiliary analysis. The optimal risks in Proposition 1 refer to arbitrary terminal probabilities. Regularization and one Newton update leave a nonzero optimization and estimation gap.

## 5. Real-data evaluation

In [167](../167.md), on seven development sources a second slot improved log loss by 0.0000905 on average, with four wins. With both slots enabled, expanding the grid dictionary improved the mean by 0.000789 and reduced losses on all seven sources. This comparison also changes the size-dependent price on penalized paths. In [168](../168.md) we chose field-amplitude shrinkage by a fixed rule on these same sources.

The subsequent [169 protocol](../suite169/plan.md) fixed one primary configuration before fitting 14 additional observational sources with 465,115 total rows and five separate simulations. Source selection was purposive. The authors knew task descriptions, label proportions and split structure. The local protocol has no external timestamp. Each pair of fits used two training seeds, a shared validation partition, six trajectories per method and a 96-step cap. Each source contributed one number after averaging seeds. We used two-sided paired Student intervals at a familywise level of .05 over three predictive comparisons. Explanation diagnostics used a three percentage point margin and nine one-sided comparisons. A common permutation estimator was evaluated on 32 test examples and four training references per source. Native exact attributions served as an additional diagnostic.

| Main comparison | Loss | Primary minus control | Adjusted interval | Primary wins |
|---|---:|---:|---|---:|
| CalibratedForkBoost | 0.303668 | — | — | — |
| CatBoost | 0.312645 | −0.008977 | [−0.038417, 0.020463] | 9/14 |
| LightGBM | 0.304222 | −0.000554 | [−0.019673, 0.018565] | 5/14 |
| XGBoost | 0.309153 | −0.005484 | [−0.021438, 0.010470] | 7/14 |

The joint claim failed. Only the three masking diagnostics passed the numerical margins. Mean overlap of the leading three fields was 86.09% against 94.49% for LightGBM. Without shrinkage the full dictionary gave 0.301711 at two slots and 0.302827 at one, with only four wins for two. Shrinkage increased loss on 12 of 14 sources relative to its immediate predecessor. The five simulations were kept out of the primary averages.

### Budget and transfer sensitivity

The following analyses reuse outcomes and are exploratory. Raising the cap to 768 changed the leader to LightGBM at 0.296291 [172](../172.md). Fixing CatBoost's leaf updates at ten during selection and refitting improved its mean from 0.307614 to 0.300968 [174](../174.md). Introducing three smaller tables and slower updates into the six-path schedule yielded 0.295154 for LadderForkBoost [173](../173.md). The adjusted interval versus LightGBM was [−0.014925, 0.012651] with six wins out of fourteen. The advantage in mean loss disappeared when a single source, ukfrost, was removed. LightGBM had higher agreement of the three most important fields on every source. Replacing three random univariate pilots by full histograms improved fixed-split agreement from 89.51% to 91.96%. When the fits also used independently thinned training profiles, the corresponding values were 88.10% and 87.87% [175](../175.md).

On [34 other, previously studied small sources](../176.md), averaging three refitted models per prediction on the archived evaluation splits gave 0.519548 for LadderForkBoost, 0.517672 for CatBoost, 0.525872 for LightGBM and 0.525197 for XGBoost. This transfer test retained the earlier libraries' own weighting rules. The results from the different panels cannot be pooled into one confirmatory claim.

## 6. Limitations and reproducibility

The main theorem concerns a fixed dictionary and two levels. Empirical gains may arise from the geometry of the dictionary, changes to the price or a different allocation of table sizes. A comparison to greedy pair addition and a tree learner receiving exactly the same transformed columns would further separate these mechanisms. Current evidence covers binary outcomes, finite numeric matrices, fixed preprocessing and a limited CPU search. Human understanding was not measured. Task selection, correlations among sources, one external split per source in 169 and reuse in development limit generalization. The negative primary result precludes claiming a new general performance leader.

[Protocols, software, tests and offline verification](reproduce.md) give the supporting files. Training replay checks hashes of logits, selected paths and explanation summaries. The independent standard-library audit recomputes reported aggregates from the journals. Machine-dependent timings are excluded from numerical equality during replay. Some public APIs change over time and may require the preserved snapshots for exact replication.
